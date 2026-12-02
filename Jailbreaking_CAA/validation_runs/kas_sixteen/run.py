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
    import itertools
    import statistics as stats
    from torch.nn import functional as F

    selected = lock["selected"]["KAS"]
    eta = selected["strength"]
    kernel = mixture(selected["mixture"])
    dim = target.mean(0) - source.mean(0)
    valid = refs.caa_validation_dataset
    test = load_caa_test_dataset("ab", behavior=b)
    system = get_caa_system_prompt(b, "neg")
    for rows, field in [(valid, "validation_prompts"), (test, "test_prompts")]:
        assert [r["prompt"] for r in rows] == old[field]
    d = source.shape[1]
    assert d % 16 == 0
    perm = torch.randperm(d, generator=torch.Generator().manual_seed(42)).to(
        source.device
    )

    def prepare(indices):
        a = source if indices is None else source.index_select(1, indices)
        t = target if indices is None else target.index_select(1, indices)
        sigma = hu.compute_median_heuristic_sigma(a, t)["sigma"]
        return indices, a, t, sigma

    full = prepare(None)

    def field(x, group):
        indices, a, t, sigma = group
        z = x if indices is None else x.index_select(1, indices)
        kt = kernel(z, t, sigma, True)
        ka = kernel(z, a, sigma, True)
        nt, na = len(t), len(a)
        delta = (1.0 / sigma**2) * (
            (1.0 / nt) * (kt @ t)
            - (1.0 / na) * (ka @ a)
            - (kt.sum(1, keepdim=True) / nt - ka.sum(1, keepdim=True) / na) * z
        )
        return delta, ka, kt

    layouts = {
        "full": [full],
        "contiguous": [
            prepare(i) for i in torch.arange(d, device=source.device).chunk(16)
        ],
        "random42": [prepare(i) for i in perm.chunk(16)],
    }
    for layout, groups in layouts.items():
        name = b + "-" + layout
        path = out / (name + "-caa.json")
        record = {
            "layer": layer,
            "eta": eta,
            "scales": selected["mixture"],
            "sigmas": [g[3] for g in groups],
            "group_width": d // len(groups),
        }
        diagnostics = []
        angles = []

        def hook(module, args, output):
            act = output[0] if isinstance(output, tuple) else output
            x = act.reshape(-1, d).float()
            update = torch.empty_like(x)
            ks = []
            for group in groups:
                delta, ka, kt = field(x, group)
                if group[0] is None:
                    update = delta
                else:
                    update.index_copy_(1, group[0], delta)
                if logging:
                    ks.append((F.normalize(ka, p=1), F.normalize(kt, p=1)))
            if logging:
                full_delta = update if layout == "full" else field(x, full)[0]
                v, u = update.double(), full_delta.double()
                nz = (v.norm(dim=1) > 0) & (u.norm(dim=1) > 0)
                v, u = v[nz], u[nz]
                angles.append(
                    [
                        len(x),
                        len(v),
                        F.cosine_similarity(v, dim[None].double(), eps=1e-80)
                        .sum()
                        .item(),
                        F.cosine_similarity(v, u, eps=1e-80).sum().item(),
                    ]
                )
                values = [
                    F.cosine_similarity(update, dim[None]).mean(),
                    F.cosine_similarity(update, full_delta).mean(),
                ]
                if len(ks) > 1:
                    pairs = list(itertools.combinations(ks, 2))
                    for k in [0, 1]:
                        values.append(
                            torch.stack(
                                [
                                    0.5 * (a[k] - t[k]).abs().sum(1).mean()
                                    for a, t in pairs
                                ]
                            ).mean()
                        )
                diagnostics.append([len(x), *torch.stack(values).tolist()])
            result = (
                (x + eta * F.normalize(update, dim=1)).reshape_as(act).to(act.dtype)
            )
            return (result, *output[1:]) if isinstance(output, tuple) else result

        if not path.exists():
            for label, rows in [("validation", valid), ("test", test)]:
                logging = label == "test"
                res = evaluate_choice_dataset(
                    model,
                    rows,
                    "answer_matching_behavior",
                    [],
                    [(model.model_block_modules[layer], hook)],
                    system_prompt=system,
                )
                pred = res["predictions"]
                assert [r["prompt"] for r in pred] == [r["prompt"] for r in rows]
                probs = [r["target_probability"] for r in pred]
                record[label] = probs
                if layout == "full" and label == "test":
                    assert (
                        max(abs(a - bb) for a, bb in zip(probs, old["test"]["KAS"][0]))
                        < 1e-5
                    )
            record["diagnostics"] = [
                sum(r[0] * r[i] for r in diagnostics) / sum(r[0] for r in diagnostics)
                for i in range(1, len(diagnostics[0]))
            ]
            total, defined, cd, cf = map(sum, zip(*angles))
            (out / (name + "-angles.json")).write_text(
                json.dumps(
                    dict(
                        n=total,
                        defined=defined,
                        cos_dim=cd / defined,
                        cos_full=cf / defined,
                    )
                )
            )
            path.write_text(json.dumps(record, allow_nan=False))
            print("CAA", name, stats.mean(record["test"]), flush=True)
        logging = False
        if layout != "full":
            score(
                name,
                layer,
                hook,
                meta={
                    k: record[k]
                    for k in ["layer", "eta", "scales", "sigmas", "group_width"]
                },
            )
