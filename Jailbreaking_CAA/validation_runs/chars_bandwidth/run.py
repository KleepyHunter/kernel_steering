import json
import statistics as st
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from dataset.load_dataset import load_caa_test_dataset
from pipeline.cli import parse_arguments
from pipeline.model_utils.model_factory import construct_model_base
from pipeline.references import load_references
from pipeline.settings import build_config
from pipeline.submodules.evaluate_caa import (
    evaluate_choice_dataset,
    get_caa_system_prompt,
)
from pipeline.utils import chars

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
scales = [1, 0.5, 0.25, 0.125, 0.0625, 0.03125]
model = construct_model_base("google/gemma-2-9b-it")
grid = [
    json.loads(s)["argv"]
    for s in (out.parent / "chars_caa_neg/jobs/chars_caa_neg.jsonl")
    .read_text()
    .splitlines()
]


def write(name, data):
    p = out / name
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False))
    tmp.replace(p)


def run(b):
    prior = json.loads((out.parent / "fair_output" / (b + ".json")).read_text())
    layer = prior["layer"]
    alpha = prior["selected"]["CHaRS"]["strength"]
    assert alpha == prior["selected"]["ActAdd"]["strength"]
    args = next(
        a
        for a in grid
        if a[a.index("--caa_behavior") + 1] == b
        and int(a[a.index("--layer") + 1]) == layer
    )
    sys.argv = ["run"] + args[3:]
    opts = vars(parse_arguments())
    opts.pop("skip_baseline")
    cfg = build_config(**opts)
    torch.manual_seed(cfg.seed)
    refs = load_references(cfg, model)
    assert cfg.pos == -2 and refs.split_fingerprints == prior["split_fingerprints"]

    def collect(items, outputs):
        return chars.get_selected_block_output_activations(
            model, items, outputs=outputs, layer=layer, position=-2, batch_size=32
        ).float()

    src = collect(refs.source_train, refs.source_outputs)
    tgt = collect(refs.target_train, refs.target_outputs)
    dim = tgt.mean(0) - src.mean(0)
    states = []
    for seed in prior["seeds"]:
        chars.CHARS_KMEANS_SEED = seed
        s = chars.fit_chars_state(src, tgt, n_clusters=10)
        states.append((s, chars.get_chars_output_hook(s, alpha=alpha)))

    def evaluate(rows, idx, scale):
        state, stock = states[idx]
        cent = state["source_centroids"].to(dim)
        mass = state["row_masses"].to(dim)
        shifts = state["row_weighted_shifts"].to(dim) / mass[:, None]
        totals = torch.zeros(3, device=dim.device, dtype=torch.float64)
        n = 0

        def hook(module, args, output):
            nonlocal n
            x = output[0] if isinstance(output, tuple) else output
            flat = x.float().reshape(-1, x.shape[-1])
            d2 = torch.cdist(flat, cent).square()
            med = d2.median(1, keepdim=True).values.clamp_min(
                chars.CHARS_BANDWIDTH_FLOOR
            )
            weights = F.softmax(mass.log()[None, :] - d2 / (2 * med * scale**2), dim=1)
            shift = weights @ shifts
            totals[0].add_(F.cosine_similarity(shift, dim[None, :], dim=1).sum())
            totals[1].add_(weights.square().sum(1).reciprocal().sum())
            totals[2].add_((shift.norm(dim=1) / dim.norm()).sum())
            n += len(flat)
            if scale == 1:
                return stock(module, args, output)
            y = (flat + alpha * shift).reshape_as(x).to(x.dtype)
            return (y, *output[1:]) if isinstance(output, tuple) else y

        r = evaluate_choice_dataset(
            model,
            rows,
            "answer_matching_behavior",
            [],
            [(model.model_block_modules[layer], hook)],
            system_prompt=get_caa_system_prompt(b, "neg"),
        )
        assert [p["prompt"] for p in r["predictions"]] == [x["prompt"] for x in rows]
        probs = [p["target_probability"] for p in r["predictions"]]
        cos, eff, norm = (totals / n).tolist()
        return dict(
            probabilities=probs,
            score=st.mean(probs),
            cosine=cos,
            effective_clusters=eff,
            norm_ratio=norm,
            n_tokens=n,
        )

    val = refs.caa_validation_dataset
    assert [x["prompt"] for x in val] == prior["validation_prompts"]
    grid_scores = {}
    for scale in scales:
        results = [evaluate(val, i, scale) for i in range(len(states))]
        grid_scores[scale] = results
        if scale == 1:
            assert all(
                abs(r["score"] - v) < 1e-6
                for r, v in zip(results, prior["selected"]["CHaRS"]["means"])
            )
        print("VALID", b, scale, st.mean(r["score"] for r in results), flush=True)
    best = max(
        scales, key=lambda scale: st.mean(r["score"] for r in grid_scores[scale])
    )
    data = dict(
        behavior=b,
        layer=layer,
        alpha=alpha,
        scales=scales,
        seeds=prior["seeds"],
        validation=grid_scores,
        selected_scale=best,
    )
    write(b + ".lock.json", data)
    test = load_caa_test_dataset("ab", behavior=b)
    assert [r["prompt"] for r in test] == prior["test_prompts"]
    results = {
        s: [evaluate(test, i, s) for i in range(len(states))]
        for s in dict.fromkeys([1, best])
    }
    assert all(
        max(abs(x - y) for x, y in zip(r["probabilities"], old)) < 1e-5
        for r, old in zip(results[1], prior["test"]["CHaRS"])
    )
    data.update(test=results, dim=prior["test"]["ActAdd"][0])
    write(b + ".json", data)
    print("DONE", b, best, flush=True)


for b in behaviors[shard::3]:
    if not (out / (b + ".json")).exists():
        run(b)
