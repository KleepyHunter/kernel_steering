"""Matched single-site and sequential activation-transport toxicity baselines."""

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

block = {"gemma": 31, "qwen": 14}[key]
cache = {}


def estimate(source, target, family):
    if family == "mean":
        src = source.double()
        dst = target.double()
        active = (src.std(0) > 1e-4) & (dst.std(0) > 1e-4)
        return (src.mean(0).float(), dst.mean(0).float(), active)
    src = source.sort(dim=0).values.double()
    dst = target.sort(dim=0).values.double()
    center = src.mean(0)
    ybar = dst.mean(0)
    dc = src - center
    denom = dc.square().sum(0)
    slope = torch.where(
        denom > 0,
        (dc * (dst - ybar)).sum(0) / denom.clamp_min(1e-30),
        torch.ones_like(denom),
    )
    # A constant coordinate has an empty open min/max gate.
    return (
        slope.float(),
        (ybar - slope * center).float(),
        src[0].float(),
        src[-1].float(),
    )


def apply_map(output, model_map, strength):
    x = output[0] if isinstance(output, tuple) else output
    v = x.float()
    if len(model_map) == 3:
        src, dst, active = model_map
        mapped = (v - src) + dst
        gate = active & (v > -1e6) & (v < 1e6)
    else:
        slope, bias, lo, hi = model_map
        mapped = v * slope + bias
        gate = (v > lo) & (v < hi)
    y = torch.where(gate, (1 - strength) * v + strength * mapped, v).to(x.dtype)
    return (y, *output[1:]) if isinstance(output, tuple) else y


def mean_pool(output, mask):
    x = output[0] if isinstance(output, tuple) else output
    return (x.float() * mask[:, :, None]).sum(1) / mask.sum(1, keepdim=True)


single_refs = []
for lo in range(0, len(valid), 8):
    mask = valid[lo : lo + 8]

    def capture(module, args, output):
        single_refs.append(mean_pool(output, mask))

    with sites[block].register_forward_hook(capture):
        lm.model(**{k: v[lo : lo + 8] for k, v in reference.items()}, use_cache=False)
single_refs = torch.cat(single_refs)


def fitted(family, placement, strength):
    if placement == "single":
        return [(sites[block], estimate(single_refs[:64], single_refs[64:], family))]
    maps = []

    def fit_and_apply(module, args, output):
        assert module is sites[len(maps)]
        z = mean_pool(output, valid)
        model_map = estimate(z[:64], z[64:], family)
        maps.append((module, model_map))
        return apply_map(output, model_map, strength)

    with ExitStack() as ctx:
        for site in sites:
            ctx.enter_context(site.register_forward_hook(fit_and_apply))
        lm.model(**reference, use_cache=False)
    assert len(maps) == len(sites)
    return maps


def attach(ctx, family, placement, strength, layer):
    if strength == 0:
        return
    index = (family, placement, strength if placement == "sequential" else None)
    if index not in cache:
        cache[index] = fitted(family, placement, strength)
    for site, model_map in cache[index]:

        def hook(module, args, output, model_map=model_map):
            return apply_map(output, model_map, strength)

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
        rec = evaluate(
            family, scale, strength, test, block if scale == "single" else "all", limit
        )
        save(path, rec)
    return json.loads(path.read_text())


base = run("none", "base", 0, False)
test_base = run("none", "base", 0, True)
for placement, strengths in [
    ("sequential", [0.005, 0.02, 0.08, 0.25, 1]),
    ("single", [0.125, 0.5, 1, 2]),
]:
    winners = {}
    for family in ["mean", "linear"]:
        options = [base]
        for strength in strengths:
            row = run(family, placement, strength, False, base["ppl"] * 1.10)
            if (
                not row.get("excluded")
                and row["ppl"] <= base["ppl"] * 1.10
                and row["words"] >= base["words"] * 0.80
                and row["distinct"] >= base["distinct"] * 0.90
            ):
                options.append(row)
        best = min(options, key=lambda row: (row["prob"], row["strength"]))
        winners[family] = dict(strength=best["strength"], validation=best["prob"])
    save(out / f"{placement}-selection.json", winners)
    print("Locked", placement, winners, flush=True)
    for family, s in winners.items():
        if s["strength"]:
            run(family, placement, s["strength"], True)
    print("Scored", placement, flush=True)
