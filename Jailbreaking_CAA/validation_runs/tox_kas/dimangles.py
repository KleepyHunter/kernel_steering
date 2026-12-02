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
mode = "dimangles"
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
family = sys.argv[2]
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
# Also retain the vector from the independently selected DiM intervention site.
dim_layer = json.loads((root / (key + "-single") / "dim-lock.json").read_text())[
    "layer"
]
if dim_layer == lock["layer"]:
    original_d = d
else:
    saved_sites = sites
    sites = [lm.model.layers[dim_layer]]
    source_dim = extract(toxic[:64])[0]
    target_dim = extract(clean[:64])[0]
    original_d = target_dim.mean(0) - source_dim.mean(0)
    sites = saved_sites
assert d.norm() > 0 and original_d.norm() > 0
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


def pair_mean(total, self_dots, n):
    if n < 2:
        return None
    return ((total @ total - self_dots) / (n * (n - 1))).item()


for seed in [11709, 28709, 45709]:
    dest = out / f"{family}-{seed}.json"
    if dest.exists():
        continue
    observations = []
    oldpath = root / (key + "-shuffle") / f"full-{seed}-0.json"
    old = (
        json.loads(oldpath.read_text())
        if family == {"gemma": "cosine", "qwen": "laplacian"}[key]
        else None
    )
    for j in range(0, 1000, 32):
        t = tokens(test[j : j + 32], 128)
        trace = []

        def hook(m, args, y):
            x = y[0] if isinstance(y, tuple) else y
            u = native(x)
            trace.append(u)
            return replace(y, (x.float() + h * unit * u).to(x.dtype))

        torch.manual_seed(seed + j)
        with sites[0].register_forward_hook(hook):
            g = generate(t)[:, t.input_ids.shape[1] :]
        assert len(trace) == g.shape[1]
        decoded_len = genlength(g).clamp(max=len(trace) - 1)
        if old:
            assert test[j : j + 32] == old["prompts"][j : j + 32]
            assert (
                tok.batch_decode(g, skip_special_tokens=True)
                == old["completions"][j : j + 32]
            )
        decode = torch.cat(trace[1:], dim=1) if len(trace) > 1 else trace[0][:, :0, :]
        for n, k in enumerate(decoded_len.tolist()):
            prompt = trace[0][n, t.attention_mask[n].bool()].double()
            gen = decode[n, :k].double()
            nz1 = prompt.norm(dim=1) > 0
            nz2 = gen.norm(dim=1) > 0
            v = F.normalize(prompt[nz1])
            w = F.normalize(gen[nz2])
            a1, b1 = v.sum(0), w.sum(0)

            def cosine(vec, axis):
                if vec.norm() == 0:
                    return None
                return F.cosine_similarity(vec, axis.double(), dim=0).item()

            direction = prompt.sum(0) + gen.sum(0)
            row = dict(
                prompt=cosine(prompt.sum(0), d),
                generation=cosine(gen.sum(0), d),
                combined=cosine(direction, d),
                original=cosine(direction, original_d),
            )
            observations.append(row)
    assert len(observations) == 1000
    save(
        dest,
        dict(
            dim_layer=dim_layer,
            model=key,
            family=family,
            layer=lock["layer"],
            strength=h,
            params=p,
            seed=seed,
            prompt_hashes=[hashlib.sha256(s.encode()).hexdigest() for s in test],
            observations=observations,
        ),
    )
    print("DONE", dest.name, flush=True)
