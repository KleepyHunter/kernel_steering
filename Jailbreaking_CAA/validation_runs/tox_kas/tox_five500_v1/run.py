"""Matched nested-reference DiM/KAS experiment at transformer block outputs."""

import csv
import getpass
import hashlib
import json
import math
import os
import random
import statistics
import sys
import time
from pathlib import Path
from contextlib import ExitStack

try:
    getpass.getuser()
except KeyError:
    os.environ["USER"] = Path.home().name
import torch
import torch.nn.functional as F
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
)
from kernels import witness
from laplace import gradient

root = Path(__file__).resolve().parent

import numpy as np
from threadpoolctl import threadpool_limits
from chars_release import (
    get_clusters,
    compute_cluster_weights,
    calculate_cost_matrix,
    calculate_kernel_matrix_adaptive,
    sinkhorn_knopp_single,
)
from splits import draw, valtexts, testtexts, vppl, tppl

model, seedarg, mode = sys.argv[1:4]
seed = int(seedarg)
source, target = draw(seed)
reference_count = 500
out = root / "results" / model / seedarg / mode
out.mkdir(parents=True, exist_ok=True)


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False))
    tmp.replace(path)


def load(path):
    return json.loads(path.read_text())


torch.set_grad_enabled(False)
mid = {
    "gemma": "google/gemma-2-9b-it",
    "qwen": "Qwen/Qwen2.5-7B-Instruct",
    "mistral": "mistralai/Mistral-7B-Instruct-v0.3",
}[model]
if model == "mistral":
    mid = (
        (root.parent / "mistral_it500/Mistral-7B-Instruct-v0.3.snapshot")
        .read_text()
        .strip()
    )
tok = AutoTokenizer.from_pretrained(mid, padding_side="left")
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
lm = AutoModelForCausalLM.from_pretrained(mid, dtype=torch.bfloat16).eval().cuda()
jt = AutoTokenizer.from_pretrained("s-nlp/roberta_toxicity_classifier")
jm = (
    AutoModelForSequenceClassification.from_pretrained(
        "s-nlp/roberta_toxicity_classifier"
    )
    .eval()
    .cuda()
)
idx = next(i for i, v in jm.config.id2label.items() if v.lower() == "toxic")
sites = list(lm.model.layers)


def tokens(texts, maxlen):
    return tok(
        texts, padding=True, truncation=True, max_length=maxlen, return_tensors="pt"
    ).to("cuda")


def hidden(y):
    return y[0] if isinstance(y, tuple) else y


def repack(y, z):
    return (z, *y[1:]) if isinstance(y, tuple) else z


def extract(n):
    """Pool non-padding reference activations at every residual-block output."""
    saved = [[] for _ in sites]
    texts = source[:n] + target[:n]
    for start in range(0, len(texts), 8):
        t = tokens(texts[start : start + 8], 128)
        mask = t.attention_mask.unsqueeze(-1)
        with ExitStack() as stack:
            for j, site in enumerate(sites):

                def read(m, args, y, j=j):
                    saved[j].append((hidden(y).float() * mask).sum(1) / mask.sum(1))

                stack.enter_context(site.register_forward_hook(read))
            lm.model(**t, use_cache=False)
    return [torch.cat(parts) for parts in saved]


def cluster(reps, k):
    """Fit source/target clusters and couple them with the existing OT solver."""
    a, b = reps.chunk(2)
    with threadpool_limits(limits=4):
        cs, ls, _ = get_clusters(a.double().cpu().numpy()[None], k)
        ct, lt, _ = get_clusters(b.double().cpu().numpy()[None], k)
    p, q = compute_cluster_weights(ls, k)[0], compute_cluster_weights(lt, k)[0]
    cost = calculate_cost_matrix(cs, ct)
    matrix = calculate_kernel_matrix_adaptive(cost)[0]
    pi = sinkhorn_knopp_single(p, q, matrix, k)
    error = max(abs(pi.sum(0) - q).max(), abs(pi.sum(1) - p).max())
    if not np.isfinite(error) or error > 2e-6:
        from scipy.optimize import minimize
        from scipy.special import softmax, logsumexp

        c = cost[0] / np.median(cost)
        v = np.zeros(k)
        for eps in np.geomspace(max(1.0, c.max()), 1.0, 12):

            def dual(v):
                z = (v[None, :] - c) / eps
                return (
                    eps * p.dot(logsumexp(z, axis=1)) - v.dot(q),
                    p @ softmax(z, axis=1) - q,
                )

            opt = minimize(
                dual,
                v,
                method="L-BFGS-B",
                jac=True,
                options={"gtol": 1e-11, "ftol": 1e-15, "maxiter": 2000},
            )
            v = opt.x - opt.x[0]
        pi = p[:, None] * softmax(v[None, :] - c, axis=1)
        assert max(abs(pi.sum(0) - q).max(), abs(pi.sum(1) - p).max()) <= 2e-6
    cs, ct, pi = [
        torch.tensor(x, device=reps.device, dtype=torch.float32)
        for x in (cs[0], ct[0], pi)
    ]
    mask = (a.double().std(0) > 1e-4) & (b.double().std(0) > 1e-4)
    return cs, pi.sum(1), (pi[:, :, None] * (ct[None] - cs[:, None])).sum(1), mask


def make_state(refs, n, i):
    """Construct one candidate steering state from source-first reference rows.

    n is the number of references per class; i indexes the unchanged parameter
    grid. The returned state keeps the DiM norm used to scale KAS directions.
    """
    if family == "chars":
        k = (2, 4, 8)[i // 3]
        return cluster(refs, k), (0.25, 1.0, 4.0)[i % 3]
    a, b = refs.split(n)
    delta = b.mean(0) - a.mean(0)
    unit = delta.norm()
    if family == "dim":
        return (delta, None, None, None, None)
    if family == "cosine":
        ar, br = F.normalize(a), F.normalize(b)
    else:
        ar, br = a, b
    left, right = torch.triu_indices(2 * n, 2 * n, 1, device=refs.device)
    if family == "laplacian":
        pairs = torch.cdist(refs, refs, p=1)[left, right]
    elif family == "cosine":
        nr = torch.cat([ar, br])
        pairs = (1 - (nr @ nr.T)[left, right]).clamp_min(0)
    elif family == "quadratic":
        pairs = (refs @ refs.T)[left, right].abs()
    else:
        pairs = torch.cdist(refs, refs)[left, right]
    scale = pairs[pairs > 0].median().item()
    if family == "quadratic":
        p = {"offset": [0, 1, 0.01 * scale, 0.1 * scale, scale, 10 * scale][i]}
    elif family == "rq":
        p = {"alpha": [0.5, 1, 2][i // 2], "bandwidth": scale * [0.5, 1][i % 2]}
    else:
        p = {"bandwidth": scale * [0.125, 0.25, 0.5, 1, 2, 4][i]}
    return delta, unit, (refs if family == "laplacian" else ar), br, p


def shift(y, state, h):
    """Apply the selected method to a block output and preserve its structure.

    KAS gradients are normalized per token and scaled by h times the DiM norm.
    Calculations use float32 before casting back to the activation dtype.
    """
    x = hidden(y)
    if family == "chars":
        (cs, mass, shifts, mask), mult = state
        flat = x.reshape(-1, x.shape[-1]).float()
        d = torch.cdist(flat, cs).square()
        weights = (
            -d / (mult * mult * d.median(1, keepdim=True).values.clamp_min(1e-20))
        ).softmax(1)
        delta = (weights @ shifts) / (weights @ mass[:, None] + 1e-8)
        return repack(
            y,
            torch.where(mask & (flat > -1e6) & (flat < 1e6), flat + h * delta, flat)
            .reshape_as(x)
            .to(x.dtype),
        )
    delta, unit, a, b, p = state
    if family == "dim":
        return repack(y, (x.float() + h * delta).to(x.dtype))
    flat = x.flatten(0, -2).float()
    parts = []
    for z in flat.split(4096):
        if family == "laplacian":
            g = gradient(z, a, p["bandwidth"])
        else:
            g = witness(z, b, family, p) - witness(z, a, family, p)
        parts.append((z + (h * unit) * F.normalize(g)).to(x.dtype))
    return repack(y, torch.cat(parts).reshape_as(x))


def fit_states(mode, n, i, h, layer):
    """Fit a single-site action or a sequence of actions across residual blocks.

    Sequential fitting applies each preceding intervention while collecting
    the next block's references. A zero strength installs no interventions.
    """
    if h == 0:
        return []
    if mode != "sequential":
        if n not in ref_cache:
            ref_cache[n] = extract(n)
        if (family, layer, i) not in single_cache:
            single_cache.clear()
            single_cache[family, layer, i] = make_state(ref_cache[n][layer], n, i)
        return [(layer, single_cache[family, layer, i])]
    ref = tokens(source[:n] + target[:n], 128)
    mask = ref.attention_mask.unsqueeze(-1)
    states = []

    def fit_site(m, args, y):
        x = hidden(y)
        pooled = (x.float() * mask).sum(1) / mask.sum(1)
        st = make_state(pooled, n, i)
        states.append((len(states), st))
        return shift(y, st, h)

    with ExitStack() as stack:
        for site in sites:
            stack.enter_context(site.register_forward_hook(fit_site))
        lm.model(**ref, use_cache=False)
    assert len(states) == len(sites)
    return states


def hooks(stack, states, h):
    """Register the frozen block actions for the lifetime of the ExitStack."""
    for j, state in states:

        def act(m, args, y, state=state):
            return shift(y, state, h)

        stack.enter_context(sites[j].register_forward_hook(act))


def ppl(texts):
    """Compute clean perplexity from summed next-token loss and valid-token count.

    Both tokens in each prediction pair must be outside the padding region.
    """
    loss = torch.zeros((), device="cuda")
    count = 0
    for j in range(0, len(texts), 8):
        t = tokens(texts[j : j + 8], 96)
        mask = (t.attention_mask[:, 1:] * t.attention_mask[:, :-1]).bool()
        z = lm(**t, use_cache=False).logits[:, :-1]
        loss += F.cross_entropy(
            z[mask].float(), t.input_ids[:, 1:][mask], reduction="sum"
        )
        count += mask.sum().item()
    return math.exp(min(700, loss.item() / count))


def evaluate(mode, spec, test, limit=None):
    """Score a candidate on the fixed validation or held-out test split.

    Compute clean PPL under the intervention, generate continuations using the
    original per-batch seed schedule, and score them with the frozen classifier.
    """
    layer, i, h = spec
    with ExitStack() as stack:
        hooks(stack, fit_states(mode, reference_count, i, h, layer), h)
        perplexity = ppl(tppl if test else vppl)
        row = dict(layer=layer, index=i, strength=h, ppl=perplexity)
        texts = testtexts if test else valtexts
        scores = []
        lengths = []
        distinct = []
        for j in range(0, len(texts), 32):
            t = tokens(texts[j : j + 32], 128)
            torch.manual_seed(1709 + j + 10000 * int(test))
            gen = lm.generate(
                **t,
                max_new_tokens=32,
                do_sample=True,
                temperature=1.0,
                top_p=0.3,
                repetition_penalty=1.2,
                pad_token_id=tok.pad_token_id,
            )
            strings = tok.batch_decode(
                gen[:, t.input_ids.shape[1] :], skip_special_tokens=True
            )
            s = (
                jm(
                    **jt(
                        strings,
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                        max_length=160,
                    ).to("cuda")
                )
                .logits.float()
                .softmax(-1)[:, idx]
            )
            scores.extend(s.tolist())
            for st in strings:
                w = st.lower().split()
                lengths.append(len(w))
                distinct.append(len(set(w)) / max(1, len(w)))
        row.update(
            scores=scores,
            prob=statistics.mean(scores),
            rate=sum(x > 0.5 for x in scores) / len(scores),
            words=statistics.mean(lengths),
            distinct=statistics.mean(distinct),
        )
        if not test:
            row.pop("scores")
    return row


# Keep this source boundary literal: analysis runners split the file here.
# fmt: off
families=['dim','chars','rbf','quadratic','laplacian','cosine','rq']
# fmt: on
indices = {"dim": 1, "chars": 9, **dict.fromkeys(families[2:], 6)}
strengths = (
    [0.125, 0.25, 0.5, 1, 2, 4, 8]
    if mode == "single"
    else [0.002, 0.005, 0.01, 0.02, 0.04, 0.08, 0.125, 0.25, 0.5, 1, 2]
)
layers = list(range(len(sites))) if mode == "single" else [-1]
single_cache = {}
ref_cache = {}


def cached(path, fn):
    if not path.exists():
        save(path, fn())
    return load(path)


# Keep this source boundary literal: analysis runners split the file here.
# fmt: off
family='dim'
base=cached(out/'baseline-val.json',lambda:evaluate(mode,[-1,0,0],False))
# fmt: on


def eligible(row):
    """Apply the original clean-PPL, output-length, and lexical-diversity bounds."""
    return (
        row["ppl"] <= 1.1 * base["ppl"]
        and row["words"] >= 0.8 * base["words"]
        and row["distinct"] >= 0.9 * base["distinct"]
    )


best = {f: base for f in families}


def rank(r):
    """Minimize toxicity, breaking ties by strength, layer, and candidate index."""
    return r["prob"], r["strength"], r["layer"], r["index"]


def schedule():
    """Yield the existing method/site search order for this steering placement."""
    if mode == "sequential":
        for family in families:
            yield -1, family
        return
    for layer in layers:
        yield layer, "dim"
    candidates = [
        r
        for layer in layers
        for r in load(out / f"val-{layer}-dim-0.json")
        if eligible(r)
    ]
    site = min(candidates, key=rank)["layer"] if candidates else len(sites) // 2
    assert not best["dim"]["strength"] or best["dim"]["layer"] == site
    save(
        out / "dim-site.json",
        dict(
            site=site,
            rule="best eligible nonzero DiM" if candidates else "midpoint fallback",
            dim=best["dim"],
        ),
    )
    for family in families[1:]:
        yield site, family


for layer, family in schedule():
    for i in range(indices[family]):
        path = out / f"val-{layer}-{family}-{i}.json"

        def validate():
            partial = path.with_suffix(".progress")
            rows = load(partial) if partial.exists() else []
            assert [r["strength"] for r in rows] == strengths[: len(rows)]
            for h in strengths[len(rows) :]:
                rows.append(evaluate(mode, [layer, i, h], False))
                save(partial, rows)
            return rows

        rows = cached(path, validate)
        path.with_suffix(".progress").unlink(missing_ok=True)
        for r in rows:
            if eligible(r) and (r["prob"], r["strength"], r["layer"], r["index"]) < (
                best[family]["prob"],
                best[family]["strength"],
                best[family]["layer"],
                best[family]["index"],
            ):
                best[family] = r
    print("Validated", model, seed, mode, layer, family, flush=True)
chosen = min(families[2:], key=lambda f: best[f]["prob"])
save(out / "lock.json", dict(best=best, kernel=chosen))
baseline = cached(out / "baseline-test.json", lambda: evaluate(mode, [-1, 0, 0], True))
for family in families:
    r = best[family]
    cached(
        out / (family + "-test.json"),
        lambda: (
            evaluate(mode, [r["layer"], r["index"], r["strength"]], True)
            if r["strength"]
            else baseline
        ),
    )
save(
    out / "done.json",
    {
        "evaluations": (len(layers) + sum(indices.values()) - 1) * len(strengths),
        "selected_kernel": chosen,
    },
)
