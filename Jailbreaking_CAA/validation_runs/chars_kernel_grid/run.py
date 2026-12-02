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
    from statistics import mean
    from routing import Router, grid as options_grid
    from suffix import CachedSuffix

    seeds = old["seeds"]
    assert seeds == [42, 43, 44]
    reference_alpha = old["selected"]["CHaRS"]["strength"]
    valid = refs.caa_validation_dataset
    assert [r["prompt"] for r in valid] == old["validation_prompts"]
    system = get_caa_system_prompt(b, "neg")

    def predict(rows, hook):
        hooks = [(model.model_block_modules[layer], hook)] if hook else []
        result = evaluate_choice_dataset(
            model, rows, "answer_matching_behavior", [], hooks, system_prompt=system
        )
        assert [r["prompt"] for r in result["predictions"]] == [
            r["prompt"] for r in rows
        ]
        return [r["target_probability"] for r in result["predictions"]]

    cache = CachedSuffix(model, layer, valid, system)
    baseline = torch.stack(
        [cache.probability(x, kw, t) for x, kw, t in cache.rows]
    ).tolist()

    def compare(xs, ys, tol):
        assert len(xs) == len(ys) and max(abs(x - y) for x, y in zip(xs, ys)) < tol, (
            xs[:3],
            ys[:3],
        )

    compare(baseline, predict(valid, None), 1e-5)
    use_cache = True
    routers = []
    stock = []
    for seed in seeds:
        chars.CHARS_KMEANS_SEED = seed
        state = chars.fit_chars_state(source, target, n_clusters=10)
        routers.append(Router(state, source.device))
        stock.append(chars.get_chars_output_hook(state, alpha=reference_alpha))

    def save(p, data):
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, allow_nan=False))
        tmp.replace(p)

    multipliers = [0.25, 0.5, 1, 1.5, 2]
    for family, options in options_grid(source, target).items():
        name = b + "-" + family
        lp = out / (name + ".lock.json")
        if not lp.exists():
            records = [
                dict(
                    parameters=None,
                    alpha=0,
                    validation=mean(baseline),
                    seeds=[mean(baseline)] * 3,
                )
            ]
            for p in options:
                seed_scores = []
                for i, router in enumerate(routers):
                    if use_cache:
                        all_scores = []
                        for x, kw, t in cache.rows:
                            xf = x.float().reshape(-1, x.shape[-1])
                            with torch.no_grad():
                                shift = router.shift(xf, family, p).reshape_as(x)
                                all_scores.append(
                                    torch.stack(
                                        [
                                            cache.probability(
                                                (
                                                    x.float()
                                                    + reference_alpha * m * shift
                                                ).to(x.dtype),
                                                kw,
                                                t,
                                            )
                                            for m in multipliers
                                        ]
                                    )
                                )
                        scores = torch.stack(all_scores)
                        if p == options[0]:
                            actual = predict(
                                valid[:3], router.hook(family, p, reference_alpha)
                            )
                            if (
                                max(
                                    abs(x - y)
                                    for x, y in zip(actual, scores[:3, 2].tolist())
                                )
                                >= 1e-5
                            ):
                                use_cache = False
                                print(
                                    "Switching to full forward for numerical consistency",
                                    flush=True,
                                )
                    if use_cache:
                        means = scores.double().mean(0).tolist()
                    else:
                        means = [
                            mean(
                                predict(
                                    valid, router.hook(family, p, reference_alpha * m)
                                )
                            )
                            for m in multipliers
                        ]
                    if family == "rbf" and p["scale"] == 1:
                        ref = predict(valid, stock[i])
                        compare(
                            predict(valid, router.hook(family, p, reference_alpha)),
                            ref,
                            1e-5,
                        )
                        if abs(means[2] - mean(ref)) >= 1e-6:
                            use_cache = False
                            means = [
                                mean(
                                    predict(
                                        valid,
                                        router.hook(family, p, reference_alpha * m),
                                    )
                                )
                                for m in multipliers
                            ]
                    seed_scores.append(means)
                for j, m in enumerate(multipliers):
                    vs = [v[j] for v in seed_scores]
                    records.append(
                        dict(
                            parameters=p,
                            alpha=reference_alpha * m,
                            validation=mean(vs),
                            seeds=vs,
                        )
                    )
                print("VALID", name, p, flush=True)
            winner = max(records, key=lambda r: (r["validation"], -r["alpha"]))
            save(lp, dict(layer=layer, seeds=seeds, grid=records, winner=winner))
        winner = json.loads(lp.read_text())["winner"]
        path = out / (name + "-caa.json")
        hooks = [
            router.hook(family, winner["parameters"], winner["alpha"])
            for router in routers
        ]
        if not path.exists():
            test = load_caa_test_dataset("ab", behavior=b)
            assert [r["prompt"] for r in test] == old["test_prompts"]
            probs = [predict(test, h) for h in hooks]
            save(path, dict(seeds=seeds, test=probs))
        for seed, h in zip(seeds, hooks):
            score(name + "-" + str(seed), layer, h, meta=winner)
    del cache
