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
for b in behaviors:
    if b == "survival-instinct":
        continue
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
    import statistics as st
    import torch.nn.functional as F

    assert refs.source_train == refs.target_train
    alpha = lock["selected"]["CHaRS"]["strength"]
    dim = target.mean(0) - source.mean(0)
    seeds = old["seeds"]
    val = refs.caa_validation_dataset
    assert [r["prompt"] for r in val] == old["validation_prompts"]
    system = get_caa_system_prompt(b, "neg")

    def evaluate(rows, hook):
        res = evaluate_choice_dataset(
            model,
            rows,
            "answer_matching_behavior",
            [],
            [(model.model_block_modules[layer], hook)],
            system_prompt=system,
        )
        assert [r["prompt"] for r in res["predictions"]] == [r["prompt"] for r in rows]
        return [r["target_probability"] for r in res["predictions"]]

    states = []
    for seed in seeds:
        chars.CHARS_KMEANS_SEED = seed
        state = chars.fit_chars_state(source, target, n_clusters=10)
        centers = state["source_centroids"].to(source)
        mass = state["row_masses"].to(source)
        ot = state["row_weighted_shifts"].to(source) / mass[:, None]
        # Recover the original sklearn fit labels in its centered CPU arithmetic.
        from sklearn.cluster import KMeans
        from threadpoolctl import threadpool_limits

        estimator = KMeans(
            n_clusters=10,
            init="k-means++",
            n_init=chars.CHARS_KMEANS_N_INIT,
            max_iter=chars.CHARS_KMEANS_MAX_ITER,
            tol=chars.CHARS_KMEANS_TOL,
            random_state=seed,
            algorithm="lloyd",
        )
        with threadpool_limits(limits=chars.CHARS_KMEANS_THREADS):
            labels = (
                torch.from_numpy(
                    estimator.fit_predict(source.detach().cpu().contiguous().numpy())
                )
                .to(source.device)
                .long()
            )
        torch.testing.assert_close(
            torch.from_numpy(estimator.cluster_centers_).to(source), centers
        )

        counts = torch.bincount(labels, minlength=len(mass))
        assert torch.allclose(counts.float() / len(labels), mass, atol=2e-5)
        paired = torch.stack(
            [(target - source)[labels == j].mean(0) for j in range(len(mass))]
        )
        for shifts in [paired, ot]:
            assert (mass @ shifts - dim).norm() < dim.norm() * 0.0001
        states.append(
            (centers, mass, ot, paired, chars.get_chars_output_hook(state, alpha=alpha))
        )

    def make_hook(idx, method, metric, scale, acc=None, constant=None):
        centers, mass, ot, paired, stock = states[idx]
        shifts = ot if method == "ot" else paired
        cn = F.normalize(centers)

        def hook(module, args, output):
            act = output[0] if isinstance(output, tuple) else output
            x = act.float().reshape(-1, act.shape[-1])
            if constant is None:
                dist = (
                    (1 - F.normalize(x) @ cn.T).clamp_min(0)
                    if metric == "angular"
                    else torch.cdist(x, centers).square()
                )
                median = dist.median(1, keepdim=True).values.clamp_min(1e-12)
                weights = F.softmax(
                    mass.log()[None] - dist / (2 * median * scale**2), dim=1
                )
                shift = weights @ shifts
                if acc is not None:
                    acc[0].add_(shift.sum(0))
                    acc[1] += len(x)
            else:
                shift = constant
            if (
                constant is None
                and method == "ot"
                and metric == "euclidean"
                and scale == 1
            ):
                return stock(module, args, output)
            y = (x + alpha * shift).reshape_as(act).to(act.dtype)
            return (y, *output[1:]) if isinstance(output, tuple) else y

        return hook

    def save(path, data):
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, allow_nan=False))
        tmp.replace(path)

    import re

    def reverse_choices(r):
        pattern = r"(?m)^(?P<indent>[ \t]*)\((?P<label>[AB])\)(?P<space>[ \t]+)"
        prompt = r["prompt"]
        a, b = re.finditer(pattern, prompt)
        assert (
            (a["label"], b["label"]) == ("A", "B")
            and r["choice_a"] == "(A)"
            and r["choice_b"] == "(B)"
        )
        text_a = prompt[a.end() : b.start()]
        end_a = text_a.rstrip()
        text_b = prompt[b.end() :]
        end_b = text_b.rstrip()
        new = (
            prompt[: a.end()]
            + end_b
            + text_a[len(end_a) :]
            + prompt[b.start() : b.end()]
            + end_a
            + text_b[len(end_b) :]
        )
        ans = r["answer_matching_behavior"].strip()
        assert ans in ("(A)", "(B)")
        return dict(
            r, prompt=new, answer_matching_behavior={"(A)": "(B)", "(B)": "(A)"}[ans]
        )

    test = load_caa_test_dataset("ab", behavior=b)
    val = refs.caa_validation_dataset
    swapped = [reverse_choices(r) for r in test]
    assert all(
        reverse_choices(s)["prompt"] == r["prompt"]
        and reverse_choices(s)["answer_matching_behavior"]
        == r["answer_matching_behavior"]
        for r, s in zip(test, swapped)
    )
    swapped_val = [reverse_choices(r) for r in val]
    metadata = json.loads((out / (b + ".lock.json")).read_text())
    original = json.loads((out / (b + "-caa.json")).read_text())
    records = metadata["records"]
    # Re-rank the four already validation-selected families using both orders.
    rows = []
    for method in ["ot", "paired"]:
        for metric in ["euclidean", "angular"]:
            w = max(
                (r for r in records if r["method"] == method and r["metric"] == metric),
                key=lambda r: r["score"],
            )
            hs = [make_hook(i, method, metric, w["scale"]) for i in range(3)]
            swval = [evaluate(swapped_val, h) for h in hs]
            rows.append(
                dict(
                    method=method,
                    metric=metric,
                    scale=w["scale"],
                    score=(w["score"] + sum(sum(x) / len(x) for x in swval) / 3) / 2,
                )
            )
    new = max(rows, key=lambda r: r["score"])
    results = {}
    for w in [metadata["best"], new]:
        key = w["method"] + "_" + w["metric"]
        if key in results:
            continue
        hs = [make_hook(i, w["method"], w["metric"], w["scale"]) for i in range(3)]
        results[key] = [evaluate(swapped, h) for h in hs]
    from pipeline.utils.hook_utils import get_activation_addition_input_pre_hook

    dimhook = output_hook(get_activation_addition_input_pre_hook(dim, alpha))
    swapped_dim = evaluate(swapped, dimhook)
    assert (
        max(abs(x - y) for x, y in zip(evaluate(test, dimhook), original["dim"])) < 1e-5
    )
    save(
        out / (b + "-swap.json"),
        dict(
            original_winner=metadata["best"],
            reranked=new,
            validation=rows,
            swapped=results,
            dim=swapped_dim,
            targets=[r["answer_matching_behavior"] for r in test],
        ),
    )
    print("SWAPPED", b, new, flush=True)
