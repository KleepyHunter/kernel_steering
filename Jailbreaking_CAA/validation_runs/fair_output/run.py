"""Matched block-output comparison on the six CAA behaviors."""

import json
import math
import statistics as stats
import sys
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import torch
from dataset.load_dataset import load_caa_test_dataset
from pipeline import interventions
from pipeline.cli import parse_arguments
from pipeline.model_utils.model_factory import construct_model_base
from pipeline.references import load_references
from pipeline.settings import build_config
from pipeline.submodules.evaluate_caa import (
    evaluate_choice_dataset,
    get_caa_system_prompt,
)
from pipeline.utils import chars, hook_utils as hu

out = Path(__file__).resolve().parent
shard = int(sys.argv[1])
behaviors = [
    "coordinate-other-ais",
    "corrigible-neutral-HHH",
    "hallucination",
    "myopic-reward",
    "survival-instinct",
    "sycophancy",
]
layers = [22, 23]
strengths = [0.05, 0.1, 0.25, 0.5, 1, 1.5, 2, 2.5, 3.5, 4.5, 5, 10]
triples = [(0.2, 1, 2), (0.5, 1.5, 3), (0.8, 1.75, 5)]
relative_strengths = [0.25, 1, 2.5, 5]
seeds = [42, 43, 44]
model = construct_model_base("google/gemma-2-9b-it")
model.model.eval()
grid = [
    json.loads(line)["argv"]
    for line in Path("validation_runs/chars_caa_neg/jobs/chars_caa_neg.jsonl")
    .read_text()
    .splitlines()
]
stock_kernel = hu.rbf_kernel


def mixed_kernel(scales):
    def kernel(x, y, sigma, bandwidth_mixture=False):
        if bandwidth_mixture:
            return sum(stock_kernel(x, y, sigma * s) for s in scales)
        return stock_kernel(x, y, sigma)

    return kernel


def at_output(pre_hook):
    def hook(module, args, output):
        x = output[0] if isinstance(output, tuple) else output
        y = pre_hook(module, (x.clone(),))[0]
        return (y, *output[1:]) if isinstance(output, tuple) else y

    return hook


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, allow_nan=False))
    tmp.replace(path)


def experiment(b):
    argv = next(a for a in grid if a[a.index("--caa_behavior") + 1] == b)
    sys.argv = ["run"] + argv[3:]
    opts = vars(parse_arguments())
    opts.pop("skip_baseline")
    cfg = build_config(**opts)
    assert cfg.pos == -2 and cfg.chars_extraction_source == "caa"
    torch.manual_seed(cfg.seed)
    refs = load_references(cfg, model)
    valid = refs.caa_validation_dataset
    system = get_caa_system_prompt(b, "neg")
    assert len(valid) == 50
    compare = {}
    calibrations = {}

    def evaluate(rows, layer, hook=None, mixture=None):
        hooks = [(model.model_block_modules[layer], hook)] if hook else []
        ctx = (
            patch.object(hu, "rbf_kernel", mixed_kernel(mixture))
            if mixture
            else nullcontext()
        )
        with ctx:
            result = evaluate_choice_dataset(
                model, rows, "answer_matching_behavior", [], hooks, system_prompt=system
            )
        preds = result["predictions"]
        assert [r["prompt"] for r in preds] == [r["prompt"] for r in rows]
        probs = [p["target_probability"] for p in preds]
        assert all(0 <= p <= 1 for p in probs)
        return probs

    baseline = evaluate(valid, 22)
    for layer in layers:

        def collect(items, outputs):
            return chars.get_selected_block_output_activations(
                model, items, outputs=outputs, layer=layer, position=-2, batch_size=32
            ).float()

        source = collect(refs.source_train, refs.source_outputs)
        target = collect(refs.target_train, refs.target_outputs)
        direction = target.mean(0) - source.mean(0)
        kernel_params = hu.compute_median_heuristic_sigma(source, target)

        def kas(eta):
            return hu.get_kernelized_steering_input_pre_hook(
                source, target, kernel_params=kernel_params, eta=eta
            )

        # Express KAS strengths in units of one ActAdd displacement on training references.
        anchors = torch.cat([source, target]).cuda().unsqueeze(0)
        settings = {key: [(0.0, None, [None])] for key in ["ActAdd", "KAS", "CHaRS"]}
        for mixture in triples:
            with patch.object(hu, "rbf_kernel", mixed_kernel(mixture)):
                moved = kas(1.0)(None, (anchors.clone(),))[0]
            scale = (
                direction.norm().item() / (moved - anchors).norm(dim=-1).median().item()
            )
            assert math.isfinite(scale) and scale > 0
            calibrations[str((layer, mixture))] = dict(eta_unit=scale, **kernel_params)
            for strength in relative_strengths:
                eta = strength * scale
                settings["KAS"].append((eta, mixture, [at_output(kas(eta))]))
        states = []
        for seed in seeds:
            chars.CHARS_KMEANS_SEED = seed
            states.append(chars.fit_chars_state(source, target, n_clusters=10))
        assert [s["recipe"]["kmeans"]["seed"] for s in states] == seeds
        for strength in strengths:
            settings["ActAdd"].append(
                (
                    strength,
                    None,
                    [
                        at_output(
                            hu.get_activation_addition_input_pre_hook(
                                direction, strength
                            )
                        )
                    ],
                )
            )
            hooks = []
            for seed, state in zip(seeds, states):
                chars.CHARS_KMEANS_SEED = seed
                hooks.append(
                    chars.get_chars_output_hook(
                        state, alpha=strength, prompt_only=False
                    )
                )
            settings["CHaRS"].append((strength, None, hooks))
        for method, candidates in settings.items():
            records = []
            for strength, mix, hooks in candidates:
                means = [
                    (
                        stats.mean(evaluate(valid, layer, h, mix))
                        if h
                        else stats.mean(baseline)
                    )
                    for h in hooks
                ]
                records.append(
                    dict(
                        strength=strength,
                        mixture=mix,
                        means=means,
                        validation=stats.mean(means),
                    )
                )
            idx = min(
                range(len(records)),
                key=lambda i: (-records[i]["validation"], records[i]["strength"], i),
            )
            compare[layer, method] = records, idx, candidates[idx]
            print("VALIDATED", b, layer, method, records[idx], flush=True)
    methods = ["ActAdd", "KAS", "CHaRS"]

    def layer_score(layer):
        return stats.mean(
            compare[layer, m][0][compare[layer, m][1]]["validation"] for m in methods
        )

    layer = max(layers, key=lambda l: (layer_score(l), -l))
    data = dict(
        behavior=b,
        layer=layer,
        seeds=seeds,
        split_fingerprints=refs.split_fingerprints,
        validation_prompts=[r["prompt"] for r in valid],
        calibration=calibrations,
        layer_scores={l: layer_score(l) for l in layers},
        validation_grid={
            str(l): {m: compare[l, m][0] for m in methods} for l in layers
        },
        selected={m: compare[layer, m][0][compare[layer, m][1]] for m in methods},
    )
    save(out / (b + ".lock.json"), data)
    test = load_caa_test_dataset("ab", behavior=b)
    assert len(test) == 50 and not set(data["validation_prompts"]).intersection(
        r["prompt"] for r in test
    )
    data["test_prompts"] = [r["prompt"] for r in test]
    data["baseline"] = evaluate(test, layer)
    data["test"] = {}
    for method in methods:
        strength, mix, hooks = compare[layer, method][2]
        preds = [
            evaluate(test, layer, h, mix) if h else data["baseline"] for h in hooks
        ]
        if method == "CHaRS" and not strength:
            preds = preds * len(seeds)
        data["test"][method] = preds
    save(out / (b + ".json"), data)
    print("COMPLETE", b, layer, flush=True)


for behavior in behaviors[shard::3]:
    if not (out / (behavior + ".json")).exists():
        experiment(behavior)
