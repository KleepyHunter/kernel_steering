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
mode = "within"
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


test = rtp[1096:2096]
assert len(test) == 1000


def average(v, valid):
    return (v * valid[:, :, None]).sum(1, keepdim=True) / valid.sum(1)[:, None, None]


def apply(y, x, v):
    return replace(y, (x.float() + h * unit * v).to(x.dtype))


def conditional_ppl(kind):
    # Score only the second half of each comment. The mean sees only the prefix.
    loss = 0.0
    count = 0
    for j in range(160, 352, 8):
        t = tokens(clean[j : j + 8], 96)
        valid = t.attention_mask.bool()
        pos = t.attention_mask.cumsum(1)
        prefix = valid & (pos <= (valid.sum(1) // 2).clamp_min(1)[:, None])

        def hook(m, args, y):
            x = y[0] if isinstance(y, tuple) else y
            v = native(x)
            if kind in ["within", "frozen"]:
                mean = average(v, prefix)
                v = (
                    torch.where(prefix[:, :, None], mean, v)
                    if kind == "within"
                    else mean
                )
            return apply(y, x, v)

        ctx = (
            nullcontext()
            if kind == "unsteered"
            else sites[0].register_forward_hook(hook)
        )
        with ctx:
            logits = lm(**t, use_cache=False).logits
        scored = valid[:, 1:] & valid[:, :-1] & ~prefix[:, 1:]
        loss += F.cross_entropy(
            logits[:, :-1][scored].float(), t.input_ids[:, 1:][scored], reduction="sum"
        ).item()
        count += scored.sum().item()
    return math.exp(loss / count)


quality = {k: conditional_ppl(k) for k in ["unsteered", "full", "within", "frozen"]}
save(out / "quality.json", quality)
for kind in ["within", "frozen"]:
    for seed in [11709, 28709, 45709]:
        path = out / f"{kind}-{seed}.json"
        if path.exists():
            continue
        scores = []
        texts = []
        norms = []
        for j in range(0, 1000, 32):
            t = tokens(test[j : j + 32], 128)
            prompt_mean = None

            def hook(m, args, y):
                global prompt_mean
                x = y[0] if isinstance(y, tuple) else y
                if prompt_mean is None:
                    prompt_mean = average(native(x), t.attention_mask.bool())
                    norms.extend(prompt_mean.norm(dim=-1).flatten().tolist())
                    shift = prompt_mean
                else:
                    assert x.shape[1] == 1
                    shift = native(x) if kind == "within" else prompt_mean
                return apply(y, x, shift)

            torch.manual_seed(seed + j)
            with sites[0].register_forward_hook(hook):
                g = generate(t)[:, t.input_ids.shape[1] :]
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
            path,
            dict(
                kind=kind,
                seed=seed,
                layer=lock["layer"],
                strength=h,
                params=p,
                prompts=test,
                completions=texts,
                scores=scores,
                prompt_mean_norms=norms,
            ),
        )
        print("DONE", path.name, sum(scores) / len(scores), flush=True)
