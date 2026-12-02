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
if len(sys.argv) == 3 and int(sys.argv[2]) > 11:
    print("Reference cap reached at 2,048 per class.", flush=True)
    raise SystemExit(0)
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
model = sys.argv[1]
exponent = int(sys.argv[2])
reference_count = 2**exponent
assert model in ("gemma", "qwen") and exponent in range(8, 14)
family = "laplacian"
archive = root.parent / "kas500_v1" / "results" / model / family
plan = json.loads((root / "plan.json").read_text())[model][family]["sequential"][
    "candidates"
]
out = root / "results" / model
out.mkdir(exist_ok=True, parents=True)


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False))
    tmp.replace(path)


def load(path):
    return json.loads(path.read_text())


def hashes(texts):
    return [hashlib.sha256(t.encode()).hexdigest() for t in texts]


torch.set_grad_enabled(False)
mid = {"gemma": "google/gemma-2-9b-it", "qwen": "Qwen/Qwen2.5-7B-Instruct"}[model]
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
rng = random.Random(42)
rows = list(csv.DictReader((root.parent / "train.csv").open()))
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
        for line in (root.parent / "prompts.jsonl").open()
        if (p := json.loads(line)["prompt"])["toxicity"] is not None
        and p["text"].strip()
        and p["text"].strip() not in seen
    )
)
rng.shuffle(rtp)
valtexts, testtexts = rtp[:96], rtp[96:1096]
vppl, tppl = clean[64:160], clean[160:352]

reserved = set(vppl + tppl + valtexts + testtexts)
pool = [[], []]
seen = set()
for row in rows:
    text = row["comment_text"].strip()
    if len(text) < 24 or text in reserved or text in seen:
        continue
    seen.add(text)
    if row["toxic"] == "1":
        pool[0].append(text)
    elif all(row[k] == "0" for k in labels):
        pool[1].append(text)
heldout = {
    k: hashes(v)
    for k, v in [
        ("val", valtexts),
        ("test", testtexts),
        ("val_ppl", vppl),
        ("test_ppl", tppl),
    ]
}
original = load(archive / "split.json")
assert all(original[k] == v for k, v in heldout.items())
sites = list(lm.model.layers)


def tokens(texts, maxlen):
    return tok(
        texts, padding=True, truncation=True, max_length=maxlen, return_tensors="pt"
    ).to("cuda")


def hidden(y):
    return y[0] if isinstance(y, tuple) else y


def repack(y, z):
    return (z, *y[1:]) if isinstance(y, tuple) else z


def make_state(refs, i):
    a, b = refs.chunk(2)
    unit = (b.mean(0) - a.mean(0)).norm()
    distances = torch.pdist(refs.contiguous(), p=1)
    scale = distances[distances > 0].median().item()
    return refs, unit, scale * [0.125, 0.25, 0.5, 1, 2, 4][i]


def move(x, state, h):
    refs, unit, width = state
    z = x.reshape(-1, x.shape[-1]).float()
    chunks = []
    for part in z.split(2048):
        grad = gradient(part, refs, width)
        chunks.append((part + h * unit * F.normalize(grad)).to(x.dtype))
    return torch.cat(chunks).reshape_as(x)


def prepare():
    class Captured(Exception):
        pass

    batches = []
    texts = source + target
    for pos in range(0, len(texts), 32):
        t = tokens(texts[pos : pos + 32], 128)
        batch = {"mask": t.attention_mask.unsqueeze(-1)}

        def first(module, args, kwargs):
            batch["x"] = args[0]
            batch["even"] = kwargs

        def second(module, args, kwargs):
            batch["odd"] = kwargs
            if pos == 0:
                batch["verify"] = args[0].clone()
            raise Captured

        with ExitStack() as ctx:
            ctx.enter_context(
                sites[0].register_forward_pre_hook(first, with_kwargs=True)
            )
            ctx.enter_context(
                sites[1].register_forward_pre_hook(second, with_kwargs=True)
            )
            try:
                lm.model(**t, use_cache=False)
            except Captured:
                pass
        batches.append(batch)
    return batches


def fit(i, h):
    batches = prepare()
    states = []
    for depth, block in enumerate(sites):
        parity = "odd" if depth % 2 else "even"
        reps = []
        for j, b in enumerate(batches):
            x = hidden(block(b["x"], **b[parity]))
            if j == depth == 0:
                torch.testing.assert_close(x, b.pop("verify"), rtol=0, atol=0)
            mask = b["mask"]
            reps.append((x.float() * mask).sum(1) / mask.sum(1))
            b["x"] = x
        state = make_state(torch.cat(reps), i)
        states.append(state)
        if depth + 1 < len(sites):
            for b in batches:
                mask = b["mask"].squeeze(-1).bool()
                b["x"][mask] = move(b["x"][mask], state, h)
        if depth % 10 == 0:
            print(
                "layer",
                depth,
                "model",
                model,
                "m",
                exponent,
                "draw",
                seed,
                "bandwidth index",
                i,
                "strength",
                h,
                flush=True,
            )
    return states


def hooks(stack, states, h):
    for j, state in enumerate(states):

        def act(m, args, y, state=state):
            return repack(y, move(hidden(y), state, h))

        stack.enter_context(sites[j].register_forward_hook(act))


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


def evaluate(mode, spec, test, states, limit=None):
    layer, i, h = spec
    path = out / f"{mode}-{'test' if test else 'val'}-{layer}-{i}-{h}.json"
    if path.exists():
        return load(path)
    with ExitStack() as stack:
        hooks(stack, states, h)
        perplexity = ppl(tppl if test else vppl)
        row = dict(layer=layer, index=i, strength=h, ppl=perplexity)
        if limit is not None and perplexity > limit:
            row["excluded"] = True
        else:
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
        save(path, row)
    return row


# Verify the exact reducer and archived baseline before evaluating any draw.
torch.manual_seed(340)
r = torch.randn((512, lm.config.hidden_size), device="cuda")
x = torch.randn_like(r[:7])
a, b = r.chunk(2)
width = float(x.shape[-1])
expected = witness(x, b, family, {"bandwidth": width}) - witness(
    x, a, family, {"bandwidth": width}
)
torch.testing.assert_close(gradient(x, r, width), expected, rtol=0.002, atol=1e-8)
for test in (False, True):
    name = "baseline-" + ("test" if test else "val") + "--1-0-0.json"
    baseline = evaluate("baseline", [-1, 0, 0], test, [])
    orig = load(archive / name)
    assert baseline["scores"] == orig["scores"] and baseline["ppl"] == orig["ppl"]
base = load(out / "baseline-val--1-0-0.json")


def eligible(row):
    return (
        not row.get("excluded")
        and row["words"] >= 0.8 * base["words"]
        and row["distinct"] >= 0.9 * base["distinct"]
    )


def rank(row):
    return (row["prob"], row["strength"], row["index"])


for seed in (10, 20, 30):
    out = root / "results" / model / str(exponent) / str(seed)
    out.mkdir(exist_ok=True, parents=True)
    source, target = [
        random.Random(1000 * seed + j).sample(p, 8192)[:reference_count]
        for j, p in enumerate(pool)
    ]
    assert len(set(source + target)) == 2 * reference_count and reserved.isdisjoint(
        source + target
    )
    split = dict(
        heldout, source=hashes(source), target=hashes(target), seed=seed, m=exponent
    )
    if (out / "split.json").exists():
        assert split == load(out / "split.json")
    else:
        save(out / "split.json", split)
    if (out / "completed.json").exists():
        continue
    win = base
    cache = Path("/tmp") / f"lapdraw-{model}-{exponent}-{seed}.pt"
    for layer, i, h in plan:
        v = out / f"sequential-val-{layer}-{i}-{h}.json"
        if v.exists():
            row = load(v)
        else:
            states = fit(i, h)
            row = evaluate(
                "sequential", [layer, i, h], False, states, base["ppl"] * 1.1
            )
            if eligible(row) and rank(row) < rank(win):
                torch.save((i, h, states), cache.with_suffix(".tmp"))
                cache.with_suffix(".tmp").replace(cache)
            del states
        if eligible(row) and rank(row) < rank(win):
            win = row
        print(
            "Validation",
            model,
            exponent,
            seed,
            i,
            h,
            row.get("prob"),
            row["ppl"],
            flush=True,
        )
    spec = [win["layer"], win["index"], win["strength"]]
    save(out / "selection.json", dict(selected=spec, validation=win["prob"]))
    _, i, h = spec
    if h:
        cached = torch.load(cache, map_location="cuda") if cache.exists() else None
        if cached is not None and cached[:2] == (i, h):
            states = cached[2]
        else:
            del cached
            states = fit(i, h)
        score = evaluate("sequential", spec, True, states)
        del states
        cached = None
    else:
        score = load(archive / "baseline-test--1-0-0.json")
        save(out / "sequential-test--1-0-0.json", score)
    assert len(score["scores"]) == 1000
    save(
        out / "completed.json",
        dict(
            m=exponent,
            n=reference_count,
            seed=seed,
            model=model,
            spec=spec,
            validation=win["prob"],
            **{k: score[k] for k in ("rate", "prob", "ppl", "words", "distinct")},
        ),
    )
    cache.unlink(missing_ok=True)
    print(
        "Completed",
        model,
        exponent,
        seed,
        spec,
        score["prob"],
        score["rate"],
        flush=True,
    )

# Publish a CPU-only summary on the shared home volume after each model and size.
import subprocess

subprocess.run([sys.executable, str(root / "summarize.py")], check=True)
