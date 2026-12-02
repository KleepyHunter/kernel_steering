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
    import numpy as np
    from sklearn.cluster import KMeans
    from threadpoolctl import threadpool_limits
    from scipy.special import logsumexp

    assert refs.source_train == refs.target_train
    # For the same question the pre-answer representation is identical on both sides.
    q = collect(refs.source_train, None)

    def fit(x):
        km = KMeans(
            10, n_init=10, algorithm="lloyd", random_state=42, max_iter=300, tol=1e-4
        )
        with threadpool_limits(limits=1):
            ids = km.fit_predict(x.cpu().numpy())
        return torch.as_tensor(ids, device=x.device).long()

    a, t = fit(src), fit(tgt)

    def centers(x, idx):
        return torch.stack([x[idx == j].mean(0) for j in range(10)])

    A, T = centers(src, a), centers(tgt, t)

    def joint(mask):
        return np.bincount((10 * a + t).cpu().numpy()[mask], minlength=100).reshape(
            10, 10
        ) / sum(mask)

    J = joint(np.ones(len(q), bool))
    p, r = J.sum(1), J.sum(0)

    def cost(x, y):
        c = torch.cdist(x, y).square().double().cpu().numpy()
        return c / np.median(c[c > 0])

    def plan(C):
        logk = -C / 0.05
        u = np.zeros(10)
        v = u.copy()
        for it in range(100000):
            u = np.log(p) - logsumexp(logk + v[None, :], axis=1)
            v = np.log(r) - logsumexp(logk + u[:, None], axis=0)
            if it % 20 == 0:
                m = np.exp(logk + u[:, None] + v[None, :])
                if np.max(abs(m.sum(1) - p)) < 1e-7:
                    break
        assert np.max(abs(m.sum(1) - p)) < 2e-6
        return m

    h = cost(A, T)
    c = cost(centers(q, a), centers(q, t))
    # Fix costs and smoothing before assessing the withheld question identities.
    questions = np.asarray(refs.source_train)
    unique = np.unique(questions)
    rng = np.random.default_rng(42)
    mask = np.isin(
        questions, rng.choice(unique, size=round(len(unique) * 0.2), replace=False)
    )
    train = joint(mask)
    prior_prob = (mask.sum() * train + 10 * np.outer(p, r)) / (mask.sum() + 10)
    # Negative log affinity relative to independence, added to normalized cost.
    anchor_cost = -np.log(prior_prob / np.outer(p, r))
    plans = {
        "standard": plan(h),
        "context": plan(c),
        "anchors": plan(c + 0.25 * anchor_cost),
        "oracle": J,
    }
    test_links = joint(~mask)
    target_by_source = centers(tgt, a)
    paired = target_by_source - A
    mass = torch.tensor(p, device=A.device, dtype=A.dtype)
    bwdata = json.loads((out.parent / "chars_paired" / (b + ".lock.json")).read_text())
    choices = [
        d
        for d in bwdata["records"]
        if d["method"] == "paired" and d["metric"] == "euclidean"
    ]
    scale = max(choices, key=lambda z: z["score"])["scale"]
    shifts = {
        k: torch.tensor(m / p[:, None], device=tgt.device, dtype=tgt.dtype) @ T - A
        for k, m in plans.items()
    }
    shifts["paired"] = paired
    val = refs.caa_validation_dataset
    assert [s["prompt"] for s in val] == prior["validation_prompts"]
    sys_prompt = get_caa_system_prompt(b, "neg")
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
    assert [r["prompt"] for r in test] == prior["test_prompts"]
    swapped = [reverse_choices(r) for r in test] if b != "survival-instinct" else []
    res = {}
    for name, shift in shifts.items():
        assert (mass @ shift - (tgt.mean(0) - src.mean(0))).norm() < 0.001 * (
            tgt.mean(0) - src.mean(0)
        ).norm()

        def hook(module, args, out):
            x = out[0] if isinstance(out, tuple) else out
            flat = x.float().reshape(-1, x.shape[-1])
            d2 = torch.cdist(flat, A).square()
            weights = (
                mass.log()
                - d2
                / (2 * scale**2 * d2.median(1, keepdim=True).values.clamp_min(1e-12))
            ).softmax(1)
            y = (flat + alpha * (weights @ shift)).reshape_as(x).to(x.dtype)
            return (y, *out[1:]) if isinstance(out, tuple) else y

        preds = evaluate_choice_dataset(
            model,
            val,
            "answer_matching_behavior",
            [],
            [(model.model_block_modules[layer], hook)],
            system_prompt=sys_prompt,
        )["predictions"]
        rec = dict(
            validation=np.mean([z["target_probability"] for z in preds]),
            direction_rmse=float(
                (mass[:, None] * (shift - paired).square()).sum().sqrt()
                / (mass[:, None] * paired.square()).sum().sqrt()
            ),
        )
        for label, rows in [("test", test), ("reversed", swapped)]:
            if rows:
                results = evaluate_choice_dataset(
                    model,
                    rows,
                    "answer_matching_behavior",
                    [],
                    [(model.model_block_modules[layer], hook)],
                    system_prompt=sys_prompt,
                )["predictions"]
                assert [z["prompt"] for z in results] == [z["prompt"] for z in rows]
                rec[label] = np.mean([z["target_probability"] for z in results])
        if name in plans:
            conditional = plans[name] / p[:, None]
            rec.update(
                top1=test_links[np.arange(10), conditional.argmax(1)].sum(),
                tv=0.5
                * np.abs(test_links - test_links.sum(1)[:, None] * conditional).sum(),
            )
        res[name] = rec
    write(
        b + ".scores.json",
        dict(
            results=res,
            scale=scale,
            layer=layer,
            n=len(q),
            anchor_questions=int(mask.sum()),
            seed=42,
        ),
    )
    print("DONE", b, res, flush=True)


for b in behaviors:
    if not (out / (b + ".scores.json")).exists():
        run(b)
