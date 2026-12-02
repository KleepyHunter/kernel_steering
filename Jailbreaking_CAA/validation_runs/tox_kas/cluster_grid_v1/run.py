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


mid = {
    "gemma": "google/gemma-2-9b-it",
    "qwen": "Qwen/Qwen2.5-7B-Instruct",
    "gemmabase": "google/gemma-2-2b",
    "qwenbase": "Qwen/Qwen2.5-7B",
}[key]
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


from chars_release import (
    get_clusters,
    compute_cluster_weights,
    calculate_cost_matrix,
    calculate_kernel_matrix_adaptive,
    sinkhorn_knopp_single,
    get_steering_direction2_torch,
)

reference = tokens(toxic[:64] + clean[:64], 128)
valid = reference.attention_mask.bool()
assert valid.any(1).all()
cluster_counts = (1, 2, 4, 8, 10)
strengths = (0.005, 0.02, 0.08, 0.25, 1)
layer = "all"
state_cache = {}


def direction(flat, state):
    src, row_mass, weighted_shift, mask = state
    if len(src) == 1:
        return weighted_shift.expand_as(flat)
    distances = torch.cdist(flat, src).square()
    median = distances.median(1, keepdim=True).values.clamp_min(1e-20)
    routing = (-distances / median).softmax(1)
    return (routing @ weighted_shift) / (routing @ row_mass[:, None] + 1e-8)


def layer_state(x, k, check):
    reps = (
        ((x.float() * valid[:, :, None]).sum(1) / valid.sum(1, keepdim=True))
        .double()
        .cpu()
        .numpy()
    )
    with threadpool_limits(limits=1):
        src, labels_s, _ = get_clusters(reps[None, :64], k)
        tgt, labels_t, _ = get_clusters(reps[None, 64:], k)
    p = compute_cluster_weights(labels_s, k)[0]
    q = compute_cluster_weights(labels_t, k)[0]
    cost = calculate_cost_matrix(src, tgt)
    kernel = calculate_kernel_matrix_adaptive(cost)[0]
    plan = sinkhorn_knopp_single(p, q, kernel, k) if k > 1 else np.ones((1, 1))
    assert (
        np.isfinite(plan).all()
        and np.max(abs(plan.sum(0) - q)) < 2e-6
        and np.max(abs(plan.sum(1) - p)) < 2e-6
    )

    def gpu(y):
        return torch.as_tensor(y, device=x.device, dtype=torch.float)

    s, t, pi = gpu(src[0]), gpu(tgt[0]), gpu(plan)
    row = pi.sum(1)
    mask = gpu(
        (reps[:64].std(0, ddof=1) > 1e-4) & (reps[64:].std(0, ddof=1) > 1e-4)
    ).bool()
    weighted = (pi[:, :, None] * (t[None, :, :] - s[:, None, :])).sum(1)
    state = (s, row, weighted, mask)
    if check:
        probe = x[:6, -1].float().contiguous()
        release = get_steering_direction2_torch(s, t, pi, probe, "adaptive_gaussian")
        torch.testing.assert_close(
            direction(probe, state), release, rtol=0.001, atol=5e-5
        )
    return state


def steer(output, state, strength):
    x = output[0] if isinstance(output, tuple) else output
    flat = x.float().reshape(-1, x.shape[-1])
    delta = direction(flat, state)
    update = strength * (flat + delta) + (1 - strength) * flat
    mask = state[-1] & (flat > -1e6) & (flat < 1e6)
    y = torch.where(mask, update, flat).reshape_as(x).to(x.dtype)
    return (y, *output[1:]) if isinstance(output, tuple) else y


def fit(k, strength):
    states = []

    def fit_and_apply(module, args, output):
        assert module is sites[len(states)]
        x = output[0] if isinstance(output, tuple) else output
        state = layer_state(x, k, not states)
        states.append(state)
        return steer(output, state, strength)

    with ExitStack() as ctx:
        for site in sites:
            ctx.enter_context(site.register_forward_hook(fit_and_apply))
        lm.model(**reference, use_cache=False)
    assert len(states) == len(sites)
    return states


def attach(ctx, family, k, strength, layer):
    if strength == 0:
        return
    key = (k, strength)
    if key not in state_cache:
        state_cache[key] = fit(k, strength)
    for site, state in zip(sites, state_cache[key]):

        def hook(module, args, y, state=state):
            return steer(y, state, strength)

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


def evaluate(fam, i, h, test, layer, limit=None, texts=None, decode_seed=None):
    if texts is None:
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
            torch.manual_seed(
                (1709 + int(test) * 10000 if decode_seed is None else decode_seed) + j
            )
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
for k in cluster_counts:
    candidates = [base]
    for strength in strengths:
        rec = run("fullmean", k, strength, False, base["ppl"] * 1.1)
        if (
            not rec.get("excluded")
            and rec["words"] >= base["words"] * 0.8
            and rec["distinct"] >= base["distinct"] * 0.9
        ):
            candidates.append(rec)
    best = min(candidates, key=lambda c: (c["prob"], c["strength"]))
    winners[k] = dict(k=k, strength=best["strength"], validation=best["prob"])
    print("Validated", key, winners[k], flush=True)
best = min(
    winners.values(), key=lambda rec: (rec["validation"], rec["strength"], rec["k"])
)
save(out / "selection.json", dict(winner=best, per_k=winners))
print("Selected", key, best, flush=True)
run("none", 1, 0, True)
settings = {(k, v["strength"]) for k, v in winners.items()} | {(4, best["strength"])}
for k, strength in sorted(settings):
    if strength:
        run("fullmean", k, strength, True)
    print("Tested", key, k, strength, flush=True)
print("Complete", key, flush=True)


def confirm_base():
    # Lock hyperparameters from the primary validation split for every refit.
    # Exclude the primary validation/test prompts and the held-out PPL comments.
    global reference, valid
    excluded = set(clean[64:352]) | set(rtp[:1096])
    source_pool = []
    target_pool = []
    seen_comments = set()
    for row in rows:
        comment = row["comment_text"].strip()
        if len(comment) < 24 or comment in excluded or comment in seen_comments:
            continue
        seen_comments.add(comment)
        if row["toxic"] == "1":
            source_pool.append(comment)
        elif all(row[label] == "0" for label in labels):
            target_pool.append(comment)
    settings = {
        (1, winners[1]["strength"]),
        (4, winners[4]["strength"]),
        (best["k"], best["strength"]),
        (4, best["strength"]),
    }
    for seed in (10, 20, 30):
        rng = random.Random(seed)
        source = rng.sample(source_pool, 64)
        target = rng.sample(target_pool, 64)
        reference = tokens(source + target, 128)
        valid = reference.attention_mask.bool()
        texts = random.Random(seed).sample(rtp[1096:], 1000)
        assert not set(texts).intersection(rtp[:1096])
        state_cache.clear()
        for k, strength in [(0, 0)] + sorted((k, a) for k, a in settings if a):
            path = out / f"confirm-{seed}-{k}-{strength}.json"
            if not path.exists():
                rec = evaluate(
                    "fullmean" if strength else "none",
                    k,
                    strength,
                    True,
                    layer,
                    texts=texts,
                    decode_seed=seed,
                )
                rec["seed"] = seed
                rec["reference_hashes"] = [
                    hashlib.sha256(s.encode()).hexdigest() for s in source + target
                ]
                save(path, rec)
        print("Confirmed", key, seed, flush=True)


if key.endswith("base"):
    confirm_base()
