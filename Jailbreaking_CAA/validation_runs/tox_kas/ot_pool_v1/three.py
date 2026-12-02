"""Single-site toxicity CHaRS. Compare last-token, pooled-cost, and fully mean-pooled reference representations."""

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


layer = {"gemma": 31, "qwen": 14}[key]


def descriptors(comments):
    last, pooled = [], []
    for j in range(0, len(comments), 8):
        t = tok(
            comments[j : j + 8],
            padding=True,
            truncation=True,
            max_length=128,
            return_special_tokens_mask=True,
            return_tensors="pt",
        ).to("cuda")
        valid = t.attention_mask.bool() & ~t.pop("special_tokens_mask").bool()
        assert valid.any(1).all()
        last_pos = torch.where(
            valid, torch.arange(valid.shape[1], device="cuda"), -1
        ).amax(1)

        def capture(module, args, output):
            x = (output[0] if isinstance(output, tuple) else output).float()
            last.append(x[torch.arange(x.shape[0], device=x.device), last_pos])
            pooled.append((x * valid[:, :, None]).sum(1) / valid.sum(1, keepdim=True))

        with sites[layer].register_forward_hook(capture):
            lm(**t, use_cache=False)
    return torch.cat(last), torch.cat(pooled)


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


def plan(a, b, p, r):
    cost = torch.cdist(a, b).square().double().cpu().numpy()
    cost /= np.median(cost[cost > 0])
    logk = -cost / 0.05
    v = np.zeros_like(r)
    for step in range(100000):
        u = np.log(p) - logsumexp(logk + v[None, :], axis=1)
        v = np.log(r) - logsumexp(logk + u[:, None], axis=0)
        if step % 20 == 0:
            pi = np.exp(logk + u[:, None] + v[None, :])
            if np.max(np.abs(pi.sum(1) - p)) < 1e-8:
                break
    assert np.max(np.abs(pi.sum(1) - p)) < 2e-6 and np.max(np.abs(pi.sum(0) - r)) < 2e-6
    return pi


source_last, source_mean = descriptors(toxic[:64])
target_last, target_mean = descriptors(clean[:64])
A, A_pool, p = cluster(source_last, source_mean)
T, T_pool, r = cluster(target_last, target_mean)
M, _, pm = cluster(source_mean, source_mean)
N, _, rm = cluster(target_mean, target_mean)
arms = {}
couplings = {}


def add_arm(name, source, target, source_mass, target_mass, cost_source, cost_target):
    coupling = plan(cost_source, cost_target, source_mass, target_mass)
    tensor_args = dict(device=source.device, dtype=source.dtype)
    mass = torch.as_tensor(source_mass, **tensor_args)
    shifts = (
        torch.as_tensor(coupling / source_mass[:, None], **tensor_args) @ target
        - source
    )
    expected = torch.as_tensor(target_mass, **tensor_args) @ target - mass @ source
    torch.testing.assert_close(mass @ shifts, expected, rtol=1e-4, atol=2e-4)
    arms[name] = (source, mass, shifts)
    couplings[name] = coupling


add_arm("last", A, T, p, r, A, T)
add_arm("pooled", A, T, p, r, A_pool, T_pool)
add_arm("fullmean", M, N, pm, rm, M, N)
prior = json.loads((out / "transport.json").read_text())
for family in ("last", "pooled"):
    np.testing.assert_allclose(
        couplings[family], prior["coupling"][family], rtol=1e-5, atol=1e-7
    )
save(
    out / "transport-fullmean.json",
    dict(
        layer=layer,
        source_mass=pm.tolist(),
        target_mass=rm.tolist(),
        coupling=couplings["fullmean"].tolist(),
    ),
)


def attach(ctx, fam, i, h, layer):
    if h == 0:
        return
    centers, mass, shift = arms[fam]

    def hook(module, args, output):
        x = output[0] if isinstance(output, tuple) else output
        flat = x.float().reshape(-1, x.shape[-1])
        d2 = torch.cdist(flat, centers).square()
        bandwidth2 = i * i * d2.median(1, keepdim=True).values.clamp_min(1e-12)
        w = (mass.log() - d2 / (2 * bandwidth2)).softmax(1)
        y = (flat + h * (w @ shift)).reshape_as(x).to(x.dtype)
        return (y, *output[1:]) if isinstance(output, tuple) else y

    ctx.enter_context(sites[layer].register_forward_hook(hook))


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
for family in arms:
    candidates = [base]
    for scale in [0.25, 1]:
        for strength in [0.125, 0.5, 1, 2]:
            rec = run(family, scale, strength, False, base["ppl"] * 1.1)
            if (
                not rec.get("excluded")
                and rec["ppl"] <= base["ppl"] * 1.1
                and rec["words"] >= base["words"] * 0.8
                and rec["distinct"] >= base["distinct"] * 0.9
            ):
                candidates.append(rec)
    winner = min(candidates, key=lambda c: (c["prob"], c["strength"], c["index"]))
    winners[family] = dict(
        scale=winner["index"], strength=winner["strength"], validation=winner["prob"]
    )
    print("validation", family, winners[family], flush=True)
previous = json.loads((out / "selection.json").read_text())
assert all(winners[k] == v for k, v in previous.items())
save(out / "selection-three.json", winners)
run("none", 1, 0, True)
for setting in winners.values():
    for family in arms:
        if setting["strength"]:
            run(family, setting["scale"], setting["strength"], True)
print("Complete", key, flush=True)
