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
requested_families = set(sys.argv[2:])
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
    from statistics import mean
    from torch.nn import functional as F
    from kernels import configs, witness, check

    check()
    settings = configs(source, target)
    valid = refs.caa_validation_dataset
    assert [r["prompt"] for r in valid] == lock["validation_prompts"]
    system = get_caa_system_prompt(b, "neg")
    unit = (target.mean(0) - source.mean(0)).norm().item()

    def predict(rows, hook):
        hooks = [(model.model_block_modules[layer], hook)] if hook else []
        results = evaluate_choice_dataset(
            model, rows, "answer_matching_behavior", [], hooks, system_prompt=system
        )
        preds = results["predictions"]
        assert [r["prompt"] for r in preds] == [r["prompt"] for r in rows]
        return [r["target_probability"] for r in preds]

    baseline = predict(valid, None)
    for family, options in settings.items():
        if requested_families and family not in requested_families:
            continue
        name = b + "-" + family
        path = out / (name + "-caa.json")
        lp = out / (name + ".lock.json")
        a, t = (
            (F.normalize(source), F.normalize(target))
            if family == "cosine"
            else (source, target)
        )

        def make(p, eta):
            if eta == 0:
                return None

            def hook(module, args, output):
                act = output[0] if isinstance(output, tuple) else output
                x = act.reshape(-1, act.shape[-1]).float()
                g = witness(x, t, family, p) - witness(x, a, family, p)
                y = (x + eta * F.normalize(g, dim=1)).reshape_as(act).to(act.dtype)
                return (y, *output[1:]) if isinstance(output, tuple) else y

            return hook

        if not lp.exists():
            rows = [dict(parameters=None, strength=0, eta=0, validation=mean(baseline))]
            for p in options:
                for strength in [0.25, 1, 2.5, 5, 8]:
                    eta = strength * unit
                    probs = predict(valid, make(p, eta))
                    rows.append(
                        dict(
                            parameters=p,
                            strength=strength,
                            eta=eta,
                            validation=mean(probs),
                        )
                    )
                print("VALID", b, family, p, flush=True)
            winner = max(rows, key=lambda q: (q["validation"], -q["strength"]))
            tmp = lp.with_suffix(".tmp")
            tmp.write_text(
                json.dumps(dict(layer=layer, winner=winner, grid=rows), allow_nan=False)
            )
            tmp.replace(lp)
        winner = json.loads(lp.read_text())["winner"]
        hook = make(winner["parameters"], winner["eta"])
        if not path.exists():
            test = load_caa_test_dataset("ab", behavior=b)
            assert [r["prompt"] for r in test] == old["test_prompts"]
            probs = predict(test, hook)
            path.write_text(
                json.dumps(dict(test=probs, mean=mean(probs)), allow_nan=False)
            )
        score(name, layer, hook, meta=winner)
