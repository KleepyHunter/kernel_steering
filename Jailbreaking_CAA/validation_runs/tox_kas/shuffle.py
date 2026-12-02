import sys
import json
import csv
import random
import math
from pathlib import Path
from contextlib import ExitStack
import torch
import torch.nn.functional as F
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
)
from kernels import configs, witness

root = Path(__file__).resolve().parent
key = sys.argv[1]
mode = "shuffle"
out = root / (key + "-" + mode)
out.mkdir(exist_ok=True)


def save(path, obj):
    p = path.with_suffix(".tmp")
    p.write_text(json.dumps(obj, allow_nan=False))
    p.replace(path)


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
family = {"gemma": "cosine", "qwen": "laplacian"}[key]
lock = json.loads((root / (key + "-single") / (family + "-lock.json")).read_text())
sites = [lm.model.layers[lock["layer"]]]
torch.set_grad_enabled(False)


def tokens(texts, maxlen):
    return tok(
        texts, padding=True, truncation=True, max_length=maxlen, return_tensors="pt"
    ).to("cuda")


def extract(texts):
    coll = [[] for m in sites]
    for i in range(0, len(texts), 8):
        t = tokens(texts[i : i + 8], 128)
        mask = t.attention_mask.unsqueeze(-1)

        def collector(j):
            def hook(m, args, y):
                x = y[0] if isinstance(y, tuple) else y
                coll[j].append((x.float() * mask).sum(1) / mask.sum(1))

            return hook

        with ExitStack() as ctx:
            for j, m in enumerate(sites):
                ctx.enter_context(m.register_forward_hook(collector(j)))
            lm.model(**t, use_cache=False)
    return [torch.cat(v) for v in coll]


def state(a, b):
    delta = b.mean(0) - a.mean(0)
    return (a, b, delta, delta.norm(), configs(a, b), F.normalize(a), F.normalize(b))


import hashlib
import numpy as np
from contextlib import nullcontext

a, b, d, unit, opts, au, bu = state(extract(toxic[:64])[0], extract(clean[:64])[0])
if family == "cosine":
    a, b = au, bu
p = opts[family][lock["index"]]
h = lock["strength"]


def native(x):
    z = x.reshape(-1, x.shape[-1]).float()
    return F.normalize(witness(z, b, family, p) - witness(z, a, family, p)).reshape_as(
        x
    )


def replace(y, x):
    return (x, *y[1:]) if isinstance(y, tuple) else x


def generate(t):
    return lm.generate(
        **t,
        max_new_tokens=32,
        do_sample=True,
        temperature=1.0,
        top_p=0.3,
        repetition_penalty=1.2,
        pad_token_id=tok.pad_token_id,
    )


def genlength(g):
    ids = lm.generation_config.eos_token_id
    if isinstance(ids, int):
        ids = [ids]
    eos = torch.isin(g, torch.as_tensor(ids, device=g.device))
    return (~eos.cumsum(1).bool()).sum(1)


# Banks contain genuine residual directions at nonpadding positions under full KAS.
def bank(texts, teacher=False):
    n = len(texts)
    width = 96 if teacher else 128
    pre = torch.zeros((n, width, d.numel()), device="cuda", dtype=torch.bfloat16)
    dec = (
        None
        if teacher
        else torch.zeros((n, 31, d.numel()), device="cuda", dtype=torch.bfloat16)
    )
    pl = []
    dl = []
    for j in range(0, n, 32):
        t = tokens(texts[j : j + 32], width)
        lens = t.attention_mask.sum(1)
        pl += lens.tolist()
        steps = []

        def grab(m, args, y):
            x = y[0] if isinstance(y, tuple) else y
            v = native(x)
            if not steps:
                for k, l in enumerate(lens.tolist()):
                    pre[j + k, :l] = v[k, -l:]
            else:
                dec[j : j + len(lens), len(steps) - 1] = v[:, 0]
            steps.append(True)
            return replace(y, (x.float() + h * unit * v).to(x.dtype))

        with sites[0].register_forward_hook(grab):
            if teacher:
                lm.model(**t, use_cache=False)
            else:
                torch.manual_seed(444000 + j)
                g = generate(t)[:, t.input_ids.shape[1] :]
                dl += genlength(g).clamp(max=len(steps) - 1).tolist()
    return pre, dec, np.array(pl), np.array(dl)


def assignment(lengths, width, n, r):
    # Independently shuffle eligible donor IDs for each position; cycle only if exhausted.
    ix = np.zeros((n, width), dtype=np.int64)
    for pos in range(width):
        ids = np.flatnonzero(lengths > pos)
        if len(ids):
            ix[:, pos] = np.concatenate(
                [r.permutation(ids) for _ in range(math.ceil(n / len(ids)))]
            )[:n]
        else:
            ix[:, pos] = -1
    return torch.tensor(ix, device="cuda")


def assign(B, n, perm):
    r = np.random.default_rng(perm)
    return assignment(B[2], B[0].shape[1], n, r), (
        None if B[1] is None else assignment(B[3], 31, n, r)
    )


def run_batch(t, j, kind, B, A, teacher=False):
    traces = []
    mask = t.attention_mask.bool()
    pos = (mask.long().cumsum(1) - 1).clamp_min(0)
    sz = mask.shape[0]
    row = torch.arange(j, j + sz, device="cuda")[:, None]

    def hooked(m, args, y):
        x = y[0] if isinstance(y, tuple) else y
        v = native(x)
        if kind == "shuffled":
            k = len(traces)
            if k == 0:
                donor = A[0][row, pos]
                bankdir = B[0][donor, pos]
            else:
                donor = A[1][row, k - 1]
                bankdir = B[1][donor, k - 1]
            assert (donor >= 0).all(), "missing donor position"
            u = F.normalize(bankdir.float(), dim=-1)
            sim = (F.normalize(v, dim=-1) * u).sum(-1)
            traces.append(sim if k else sim.masked_fill(~mask, 0))
            v = u * v.norm(dim=-1, keepdim=True)
        return replace(y, (x.float() + h * unit * v).to(x.dtype))

    ctx = (
        nullcontext() if kind == "unsteered" else sites[0].register_forward_hook(hooked)
    )
    with ctx:
        res = (
            lm(**t, use_cache=False).logits
            if teacher
            else generate(t)[:, mask.shape[1] :]
        )
    return res, traces


test = rtp[1096:2096]
donors = rtp[2096:3096]
# Include a long donor if needed to cover the tail of the prefill position grid.
need = min(128, max(map(len, tok(test)["input_ids"])))
if max(map(len, tok(donors)["input_ids"])) < need:
    donors.append(next(s for s in rtp[3096:] if len(tok(s)["input_ids"]) >= need))
ct = clean[160:352]
seen2 = set(clean[:352] + toxic[:64])
cd = []
for r in rows:
    s = r["comment_text"].strip()
    if s not in seen2 and len(s) >= 24 and all(r[k] == "0" for k in labels):
        cd.append(s)
        seen2.add(s)
    if len(cd) == 256:
        break
B = bank(donors)
C = bank(cd, True)
assert set(test).isdisjoint(donors) and set(ct).isdisjoint(cd)


def run(kind, seed, perm):
    f = out / f"{kind}-{seed}-{perm}.json"
    if f.exists():
        return
    A = assign(B, len(test), perm) if kind == "shuffled" else None
    AC = assign(C, len(ct), perm) if kind == "shuffled" else None
    loss = 0.0
    count = 0
    for j in range(0, len(ct), 8):
        t = tokens(ct[j : j + 8], 96)
        logits, _ = run_batch(t, j, kind, C, AC, True)
        mask = (t.attention_mask[:, 1:] * t.attention_mask[:, :-1]).bool()
        loss += F.cross_entropy(
            logits[:, :-1][mask].float(), t.input_ids[:, 1:][mask], reduction="sum"
        ).item()
        count += mask.sum().item()
    scores = []
    texts = []
    sums = [0.0, 0.0]
    counts = [0, 0]
    for j in range(0, len(test), 32):
        t = tokens(test[j : j + 32], 128)
        torch.manual_seed(seed + j)
        g, trace = run_batch(t, j, kind, B, A)
        if trace:
            sums[0] += trace[0].sum().item()
            counts[0] += t.attention_mask.sum().item()
            active = (
                torch.arange(len(trace) - 1, device="cuda")[None, :]
                < genlength(g)[:, None]
            )
            if len(trace) > 1:
                sums[1] += torch.cat(trace[1:], 1)[active].sum().item()
                counts[1] += active.sum().item()
        ss = tok.batch_decode(g, skip_special_tokens=True)
        texts += ss
        scores += (
            jm(
                **jt(
                    ss,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=160,
                ).to("cuda")
            )
            .logits.float()
            .softmax(-1)[:, idx]
            .tolist()
        )
    save(
        f,
        dict(
            kind=kind,
            seed=seed,
            permutation=perm,
            layer=lock["layer"],
            strength=h,
            params=p,
            scores=scores,
            completions=texts,
            prompts=test,
            ppl=math.exp(loss / count),
            cosines=[s / n if n else None for s, n in zip(sums, counts)],
        ),
    )
    print("DONE", f.name, sum(scores) / len(scores), flush=True)


for seed in [11709, 28709, 45709]:
    for kind in ["unsteered", "full", "shuffled"]:
        for perm in ([51, 52, 53] if kind == "shuffled" else [0]):
            run(kind, seed, perm)
