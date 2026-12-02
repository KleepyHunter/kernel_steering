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
key = sys.argv[2]
base = out.parent
out = out / key
out.mkdir(exist_ok=True)
behaviors = [
    "coordinate-other-ais",
    "corrigible-neutral-HHH",
    "hallucination",
    "myopic-reward",
    "survival-instinct",
    "sycophancy",
]
tasks = ["tinyArc", "tinyHellaswag", "tinyMMLU", "tinyTruthfulQA", "tinyWinogrande"]
prior = base / "fair_output"
model_id = {
    "qwen": "Qwen/Qwen2.5-7B-Instruct",
    "llama": "meta-llama/Llama-3.1-8B-Instruct",
}[key]
model = construct_model_base(model_id)
lm = HFLM(pretrained=model.model, tokenizer=model_id, batch_size=4, device="cuda")
mgr = TaskManager()
original_load = datasets.load_dataset
original_kernel = hu.rbf_kernel


def local_load(path, **opts):
    assert path.startswith("tinyBenchmarks/"), path
    return original_load(str(base / "fair_tiny" / "data" / path.split("/")[1]), **opts)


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
            chdir(base / "fair_tiny" / "tinyBenchmarks" / "tinyBenchmarks")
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


from statistics import mean
from torch.nn import functional as F
from kernels import check, configs, witness

check()
layers = [14, 15] if key == "qwen" else [16, 17]
grid = [
    json.loads(l)["argv"]
    for l in (base / "chars_caa_neg/jobs/chars_caa_neg.jsonl").read_text().splitlines()
]


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False))
    tmp.replace(path)


if shard == 0:
    score("unsteered")
for b in behaviors[shard::3]:
    old = json.loads((prior / (b + ".json")).read_text())
    argv = next(a for a in grid if a[a.index("--caa_behavior") + 1] == b)
    sys.argv = ["run"] + argv[3:]
    opts = vars(parse_arguments())
    opts.pop("skip_baseline")
    opts.update(model_path=model_id, artifact_root=str(out / "fits"))
    cfg = build_config(**opts)
    torch.manual_seed(cfg.seed)
    refs = load_references(cfg, model)
    assert refs.split_fingerprints == old["split_fingerprints"]
    valid = refs.caa_validation_dataset
    assert [r["prompt"] for r in valid] == old["validation_prompts"]
    system = get_caa_system_prompt(b, "neg")

    def predict(rows, layer, hook=None):
        hooks = [(model.model_block_modules[layer], hook)] if hook else []
        result = evaluate_choice_dataset(
            model, rows, "answer_matching_behavior", [], hooks, system_prompt=system
        )
        assert [r["prompt"] for r in result["predictions"]] == [
            r["prompt"] for r in rows
        ]
        return [r["target_probability"] for r in result["predictions"]]

    baseline = predict(valid, layers[0])
    states = {}

    def make(layer, family, p, strength):
        if strength == 0:
            return None
        source, target, au, tu, delta, unit = states[layer]
        if family == "dim":
            return output_hook(
                hu.get_activation_addition_input_pre_hook(delta, strength)
            )
        a, t = (au, tu) if family == "cosine" else (source, target)

        def hook(module, args, output):
            act = output[0] if isinstance(output, tuple) else output
            x = act.reshape(-1, act.shape[-1]).float()
            g = witness(x, t, family, p) - witness(x, a, family, p)
            y = (
                (x + strength * unit * F.normalize(g, dim=1))
                .reshape_as(act)
                .to(act.dtype)
            )
            return (y, *output[1:]) if isinstance(output, tuple) else y

        return hook

    winners = {}
    for layer in layers:

        def collect(rows, outputs):
            return chars.get_selected_block_output_activations(
                model, rows, outputs=outputs, layer=layer, position=-2, batch_size=16
            ).float()

        source = collect(refs.source_train, refs.source_outputs)
        target = collect(refs.target_train, refs.target_outputs)
        delta = target.mean(0) - source.mean(0)
        unit = delta.norm().item()
        assert unit > 0
        states[layer] = (
            source,
            target,
            F.normalize(source),
            F.normalize(target),
            delta,
            unit,
        )
        settings = {"dim": [None], **configs(source, target)}
        winners[layer] = {}
        for family, params in settings.items():
            dest = out / f"{b}-{layer}-{family}.grid.json"
            if not dest.exists():
                records = [dict(parameters=None, strength=0, validation=mean(baseline))]
                strengths = (
                    [0.05, 0.1, 0.25, 0.5, 1, 1.5, 2, 2.5, 3.5, 4.5, 5, 10]
                    if family == "dim"
                    else [0.25, 1, 2.5, 5, 8]
                )
                for p in params:
                    for st in strengths:
                        records.append(
                            dict(
                                parameters=p,
                                strength=st,
                                validation=mean(
                                    predict(valid, layer, make(layer, family, p, st))
                                ),
                            )
                        )
                save(dest, records)
            winners[layer][family] = max(
                json.loads(dest.read_text()),
                key=lambda r: (r["validation"], -r["strength"]),
            )
            print("VALID", b, layer, family, winners[layer][family], flush=True)
    layer = max(
        layers, key=lambda l: mean(w["validation"] for w in winners[l].values())
    )
    save(
        out / f"{b}.lock.json", dict(layer=layer, winners=winners[layer], layers=layers)
    )
    test = load_caa_test_dataset("ab", behavior=b)
    assert [r["prompt"] for r in test] == old["test_prompts"]
    assert not set(old["validation_prompts"]).intersection(old["test_prompts"])
    preds = {"unsteered": predict(test, layer)}
    for family, w in winners[layer].items():
        hook = make(layer, family, w["parameters"], w["strength"])
        preds[family] = predict(test, layer, hook)
        score(b + "-" + family, layer, hook, meta=w)
    save(out / f"{b}-caa.json", preds)
