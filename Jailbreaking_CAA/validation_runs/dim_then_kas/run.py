"""Evaluate locked CAA output-hook configurations with the repository's TinyBench harness."""

import hashlib
import json
import os
import sys
from contextlib import ExitStack, chdir
from pathlib import Path
from unittest.mock import patch

import datasets
import torch
from lm_eval import simple_evaluate
from lm_eval.models.huggingface import HFLM
from lm_eval.tasks import TaskManager
from pipeline.cli import parse_arguments
from pipeline.settings import build_config
from pipeline.references import load_references
from pipeline.model_utils.model_factory import construct_model_base
from pipeline.utils import chars, hook_utils as hu
from dataset.load_dataset import load_caa_test_dataset
from pipeline.submodules.evaluate_caa import (
    evaluate_choice_dataset,
    get_caa_system_prompt,
)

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
tasks = ["tinyArc", "tinyHellaswag", "tinyMMLU", "tinyTruthfulQA", "tinyWinogrande"]
prior = out.parent / "fair_output"
model_id = "google/gemma-2-9b-it"
model = construct_model_base(model_id)
lm = HFLM(pretrained=model.model, tokenizer=model_id, batch_size=4, device="cuda")
mgr = TaskManager()
original_load = datasets.load_dataset
original_kernel = hu.rbf_kernel


def local_load(path, **opts):
    assert path.startswith("tinyBenchmarks/"), path
    return original_load(
        str(out.parent / "fair_tiny" / "data" / path.split("/")[1]), **opts
    )


def output_hook(pre):
    def hook(block, args, output):
        x = output[0] if isinstance(output, tuple) else output
        y = pre(block, (x.clone(),))[0]
        return (y, *output[1:]) if isinstance(output, tuple) else y

    return hook


def mixture(scales):
    def kernel(x, y, sigma, bandwidth_mixture=False):
        if bandwidth_mixture:
            return sum(original_kernel(x, y, sigma * s) for s in scales)
        return original_kernel(x, y, sigma)

    return kernel


def score(name, layer=None, hook=None, scales=None, meta=None, check=None):
    dest = out / (name + ".json")
    if dest.exists():
        return
    with ExitStack() as stack:
        if scales:
            stack.enter_context(patch.object(hu, "rbf_kernel", mixture(scales)))
        if hook:
            stack.enter_context(
                model.model_block_modules[layer].register_forward_hook(hook)
            )
        if check:
            rows, system, expected = check
            got = evaluate_choice_dataset(
                model, rows, "answer_matching_behavior", system_prompt=system
            )
            errors = [
                abs(r["target_probability"] - p)
                for r, p in zip(got["predictions"], expected)
            ]
            assert max(errors) < 1e-5, (name, errors)
        stack.enter_context(
            chdir(out.parent / "fair_tiny" / "tinyBenchmarks" / "tinyBenchmarks")
        )
        stack.enter_context(patch.object(datasets, "load_dataset", local_load))
        r = simple_evaluate(
            model=lm, tasks=tasks, task_manager=mgr, bootstrap_iters=0, log_samples=True
        )
    info = {"settings": meta, "tasks": {}}
    for task in tasks:
        results = r["results"][task]
        metric = next(k for k in results if k in ["acc_norm,none", "acc,none"])
        samples = r["samples"][task]
        assert len(samples) == 100 and len({x["doc_id"] for x in samples}) == 100
        info["tasks"][task] = {
            "gpirt": float(results[metric]),
            "metric": metric,
            "shots": r["n-shot"][task],
            "items": [
                [
                    s["doc_id"],
                    s["doc_hash"],
                    s["prompt_hash"],
                    float(s[metric.split(",")[0]]),
                ]
                for s in samples
            ],
        }
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(info, allow_nan=False))
    tmp.replace(dest)
    print(
        "DONE",
        name,
        {t: round(info["tasks"][t]["gpirt"], 4) for t in tasks},
        flush=True,
    )


grid = [
    json.loads(l)["argv"]
    for l in (out.parent / "chars_caa_neg/jobs/chars_caa_neg.jsonl")
    .read_text()
    .splitlines()
]
for b in behaviors[shard::3]:
    lock = json.loads((prior / (b + ".lock.json")).read_text())
    old = json.loads((prior / (b + ".json")).read_text())
    assert lock["selected"] == old["selected"]
    layer = lock["layer"]
    argv = next(
        a
        for a in grid
        if a[a.index("--caa_behavior") + 1] == b
        and int(a[a.index("--layer") + 1]) == layer
    )
    sys.argv = ["run"] + argv[3:]
    opts = vars(parse_arguments())
    opts.pop("skip_baseline")
    cfg = build_config(**opts)
    torch.manual_seed(cfg.seed)
    refs = load_references(cfg, model)
    assert cfg.pos == -2 and refs.split_fingerprints == lock["split_fingerprints"]

    def collect(rows, outputs):
        return chars.get_selected_block_output_activations(
            model, rows, outputs=outputs, layer=layer, position=-2, batch_size=32
        ).float()

    source = collect(refs.source_train, refs.source_outputs)
    target = collect(refs.target_train, refs.target_outputs)
    import ast
    from statistics import mean

    selected = lock["selected"]["KAS"]
    alpha = lock["selected"]["ActAdd"]["strength"]
    eta0 = selected["strength"]
    scales = selected["mixture"]
    saved_sigma = next(
        p["sigma"]
        for k, p in lock["calibration"].items()
        if ast.literal_eval(k) == (layer, tuple(scales))
    )
    sigma = hu.compute_median_heuristic_sigma(source, target)["sigma"]
    assert abs(sigma - saved_sigma) < 1e-5
    delta = target.mean(0) - source.mean(0)
    translated = source + delta
    assert (
        torch.linalg.vector_norm(translated.mean(0) - target.mean(0))
        < delta.norm() * 1e-5
    )
    dim = hu.get_activation_addition_input_pre_hook(delta, alpha)
    system = get_caa_system_prompt(b, "neg")
    valid = refs.caa_validation_dataset
    assert [r["prompt"] for r in valid] == lock["validation_prompts"]

    def composed(reference, eta):
        kas = hu.get_kernelized_steering_input_pre_hook(
            reference, target, kernel_params={"sigma": sigma}, eta=eta
        )

        def pre(module, args):
            shifted = dim(module, args)
            return kas(module, shifted) if eta else shifted

        return output_hook(pre)

    def evaluate(rows, reference, eta):
        with patch.object(hu, "rbf_kernel", mixture(scales)):
            result = evaluate_choice_dataset(
                model,
                rows,
                "answer_matching_behavior",
                [],
                [(model.model_block_modules[layer], composed(reference, eta))],
                system_prompt=system,
            )
        assert [r["prompt"] for r in result["predictions"]] == [
            r["prompt"] for r in rows
        ]
        return [r["target_probability"] for r in result["predictions"]]

    control = evaluate(valid, source, 0)
    assert abs(mean(control) - lock["selected"]["ActAdd"]["validation"]) < 1e-6
    settings = dict(
        layer=layer, dim_strength=alpha, previous_eta=eta0, scales=scales, sigma=sigma
    )
    config = {}
    references = {"aligned": translated, "original": source}
    for label, reference in references.items():
        grid_scores = []
        for factor in [0, 0.05, 0.1, 0.25, 0.5, 1, 2]:
            preds = evaluate(valid, reference, factor * eta0) if factor else control
            grid_scores.append(
                dict(
                    factor=factor,
                    eta=factor * eta0,
                    score=mean(preds),
                    predictions=preds,
                )
            )
        winner = max(grid_scores, key=lambda item: item["score"])
        config[label] = dict(
            eta=winner["eta"],
            factor=winner["factor"],
            validation=winner["score"],
            grid=grid_scores,
        )
        print("SELECTED", b, label, winner["eta"], winner["score"], flush=True)
    (out / (b + ".lock.json")).write_text(
        json.dumps(dict(settings=settings, config=config), allow_nan=False)
    )
    test = load_caa_test_dataset("ab", behavior=b)
    assert [r["prompt"] for r in test] == old["test_prompts"]
    dim_test = evaluate(test, source, 0)
    assert max(abs(x - y) for x, y in zip(dim_test, old["test"]["ActAdd"][0])) < 1e-5
    test_scores = {}
    for label, reference in references.items():
        eta = config[label]["eta"]
        test_scores[label] = evaluate(test, reference, eta) if eta else dim_test
        name = b + "-" + label
        score(
            name,
            layer,
            composed(reference, eta),
            scales=scales,
            meta=dict(settings, eta=eta, reference=label),
        )
    (out / (b + "-caa.json")).write_text(
        json.dumps(
            dict(test=test_scores, dim=dim_test, kas=old["test"]["KAS"][0]),
            allow_nan=False,
        )
    )
