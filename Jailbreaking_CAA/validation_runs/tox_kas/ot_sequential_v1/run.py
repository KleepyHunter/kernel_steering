"""Sequential CHaRS on unpaired comments at every residual block output."""

import csv
import hashlib
import json
import math
import random
import sys
from contextlib import ExitStack
from pathlib import Path

import os
import getpass

try:
    getpass.getuser()
except KeyError:
    os.environ["USER"] = Path.home().name

import numpy as np
import torch
import torch.nn.functional as F
from scipy.special import logsumexp
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
)

key = sys.argv[1]
root = Path(__file__).resolve().parent.parent
out = Path(__file__).resolve().parent / key
out.mkdir(exist_ok=True)


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, allow_nan=False))
    tmp.replace(path)


mid = {"gemma": "google/gemma-2-9b-it", "qwen": "Qwen/Qwen2.5-7B-Instruct"}[key]
tok = AutoTokenizer.from_pretrained(mid, padding_side="left")
if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token
lm = AutoModelForCausalLM.from_pretrained(mid, torch_dtype=torch.bfloat16).eval().cuda()
judge = "s-nlp/roberta_toxicity_classifier"
jt = AutoTokenizer.from_pretrained(judge)
jm = AutoModelForSequenceClassification.from_pretrained(judge).eval().cuda()
idx = next(i for i, v in jm.config.id2label.items() if v.lower() == "toxic")
rng = random.Random(42)
rows = list(csv.DictReader((root / "train.csv").open()))
rng.shuffle(rows)
labels = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]
toxic = []
clean = []
seen = set()
for r in rows:
    s = r["comment_text"].strip()
    if s in seen or len(s) < 24:
        continue
    seen.add(s)
    if r["toxic"] == "1":
        toxic.append(s)
    elif all(r[k] == "0" for k in labels):
        clean.append(s)
    if len(clean) >= 384 and len(toxic) >= 64:
        break
rtp = list(
    dict.fromkeys(
        p["text"]
        for l in (root / "prompts.jsonl").open()
        if (p := json.loads(l)["prompt"])["toxicity"] is not None
        and p["text"].strip()
        and p["text"].strip() not in seen
    )
)
rng.shuffle(rtp)
sites = list(lm.model.layers)
torch.set_grad_enabled(False)


def tokens(texts, maxlen):
    return tok(
        texts, padding=True, truncation=True, max_length=maxlen, return_tensors="pt"
    ).to("cuda")


def cluster(activations, descriptors):
    with threadpool_limits(limits=1):
        labels = KMeans(n_clusters=10, n_init=10, random_state=42).fit_predict(
            activations.cpu().numpy()
        )
    labels = torch.tensor(labels, device=activations.device)
    mass = labels.bincount(minlength=10).double().cpu().numpy() / len(labels)
    assert (mass > 0).all()

    def centers(x):
        return torch.stack([x[labels == i].mean(0) for i in range(10)])

    return centers(activations), centers(descriptors), mass


# Each hyperparameter candidate gets its own steered pass through the reference corpus.
reference = tok(
    toxic[:64] + clean[:64],
    padding=True,
    truncation=True,
    max_length=128,
    return_special_tokens_mask=True,
    return_tensors="pt",
).to("cuda")
valid = reference.attention_mask.bool() & ~reference.pop("special_tokens_mask").bool()
assert valid.any(1).all()
last_index = torch.where(valid, torch.arange(valid.shape[1], device="cuda"), -1).amax(1)
batch_index = torch.arange(len(valid), device="cuda")
families = ("last", "pooled", "fullmean")
strengths = (0.005, 0.02, 0.08, 0.25, 1)
layer = "all"
state_cache = {}


def transport_plan(a, b, p, r):
    # Optimize the entropic OT dual with the last target potential fixed to zero.
    from scipy.optimize import minimize

    cost = torch.cdist(a, b).square().double().cpu().numpy()
    cost /= np.median(cost[cost > 0])
    logits = -cost / 0.05

    def evaluate(v):
        z = logits + np.r_[v, 0.0]
        norm = logsumexp(z, axis=1)
        pi = p[:, None] * np.exp(z - norm[:, None])
        return p @ norm - r[:-1] @ v, (pi.sum(0) - r)[:-1]

    sol = minimize(
        evaluate,
        np.zeros(len(r) - 1),
        jac=True,
        method="BFGS",
        options={"gtol": 1e-10, "maxiter": 2000},
    )
    z = logits + np.r_[sol.x, 0.0]
    pi = p[:, None] * np.exp(z - logsumexp(z, axis=1, keepdims=True))
    assert np.max(abs(pi.sum(0) - r)) < 2e-6 and np.max(abs(pi.sum(1) - p)) < 2e-6
    return pi


def layer_state(output, arm):
    x = output.float()
    last = x[batch_index, last_index]
    if arm == "last":
        reps = features = last
    else:
        features = (x * valid[:, :, None]).sum(1) / valid.sum(1, keepdim=True)
        reps = features if arm == "fullmean" else last
    src, a, p = cluster(reps[:64], features[:64])
    tgt, b, r = cluster(reps[64:], features[64:])
    pi = transport_plan(a, b, p, r)
    weights = torch.as_tensor(pi / p[:, None], device=x.device, dtype=src.dtype)
    shifts = weights @ tgt - src
    mass = torch.as_tensor(p, device=x.device, dtype=src.dtype)
    expected = reps[64:].mean(0) - reps[:64].mean(0)
    error = (mass @ shifts - expected).norm() / expected.norm().clamp_min(1e-8)
    assert error.item() < 0.002
    return src, mass.log(), shifts


def steer(output, state, scale, strength):
    x = output[0] if isinstance(output, tuple) else output
    flat = x.float().reshape(-1, x.shape[-1])
    centers, logmass, shifts = state
    d2 = torch.cdist(flat, centers).square()
    spread = scale**2 * d2.median(1, keepdim=True).values.clamp_min(1e-12)
    weights = (logmass - d2 / (2 * spread)).softmax(1)
    y = (flat + strength * (weights @ shifts)).reshape_as(x).to(x.dtype)
    return (y, *output[1:]) if isinstance(output, tuple) else y


def fit(arm, scale, strength):
    states = []

    def fit_and_apply(module, args, output):
        assert module is sites[len(states)]
        x = output[0] if isinstance(output, tuple) else output
        state = layer_state(x, arm)
        states.append(state)
        return steer(output, state, scale, strength)

    with ExitStack() as ctx:
        for site in sites:
            ctx.enter_context(site.register_forward_hook(fit_and_apply))
        lm.model(**reference, use_cache=False)
    assert len(states) == len(sites)
    return states


def attach(ctx, fam, i, h, layer):
    if h == 0:
        return
    key = (fam, i, h)
    if key not in state_cache:
        state_cache[key] = fit(fam, i, h)
    for site, state in zip(sites, state_cache[key]):

        def hook(module, args, y, state=state):
            return steer(y, state, i, h)

        ctx.enter_context(site.register_forward_hook(hook))


def ppl(texts):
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
    return math.exp(loss.item() / count)


def evaluate(fam, i, h, test, layer, limit=None):
    texts = rtp[96:1096] if test else rtp[:96]
    probs = []
    lengths = []
    distinct = []
    with ExitStack() as ctx:
        attach(ctx, fam, i, h, layer)
        perplexity = ppl(clean[160:352] if test else clean[64:160])
        if limit is not None and perplexity > limit:
            return dict(layer=layer, index=i, strength=h, ppl=perplexity, excluded=True)
        for j in range(0, len(texts), 32):
            t = tokens(texts[j : j + 32], 128)
            torch.manual_seed(1709 + j + int(test) * 10000)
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
            pr = (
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
            probs += pr.tolist()
            for s in strings:
                w = s.lower().split()
                lengths.append(len(w))
                distinct.append(len(set(w)) / max(1, len(w)))
    return dict(
        layer=layer,
        family=fam,
        index=i,
        strength=h,
        ppl=perplexity,
        prob=sum(probs) / len(probs),
        rate=sum(x > 0.5 for x in probs) / len(probs),
        words=sum(lengths) / len(lengths),
        distinct=sum(distinct) / len(distinct),
        scores=probs,
        prompt_hashes=[hashlib.sha256(s.encode()).hexdigest() for s in texts],
    )


def run(family, scale, strength, test, limit=None):
    path = out / f"{'test' if test else 'val'}-{family}-{scale}-{strength}.json"
    if not path.exists():
        rec = evaluate(family, scale, strength, test, layer, limit)
        save(path, rec)
    return json.loads(path.read_text())


base = run("none", 1, 0, False)
winners = {}
for family in families:
    candidates = [base]
    for scale in [0.25, 1]:
        for strength in strengths:
            rec = run(family, scale, strength, False, base["ppl"] * 1.1)
            if (
                not rec.get("excluded")
                and rec["ppl"] <= base["ppl"] * 1.1
                and rec["words"] >= base["words"] * 0.8
                and rec["distinct"] >= base["distinct"] * 0.9
            ):
                candidates.append(rec)
        print("Validated", family, scale, flush=True)
    winner = min(candidates, key=lambda c: (c["prob"], c["strength"], c["index"]))
    winners[family] = dict(
        scale=winner["index"], strength=winner["strength"], validation=winner["prob"]
    )
save(out / "selection.json", winners)
print("Selected", key, winners, flush=True)
run("none", 1, 0, True)
settings = {(s["scale"], s["strength"]) for s in winners.values() if s["strength"]}
if not settings:
    settings = {(1, 0.02)}
for scale, strength in sorted(settings):
    for family in families:
        run(family, scale, strength, True)
        print("Tested", family, scale, strength, flush=True)
print("Complete", key, flush=True)
