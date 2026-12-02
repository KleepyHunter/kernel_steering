"""Cluster geometry at the saved, sequentially steered sites of the toxicity reproduction."""

import csv
import hashlib
import json
import os
from contextlib import ExitStack
from pathlib import Path
import sys

import numpy as np
import torch
from sklearn.metrics import adjusted_rand_score
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoModel
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

root = Path(__file__).resolve().parent
prior = root.parent
sys.path.insert(0, str(prior))
from upstream_sampler import StratifiedSampler

model_key = sys.argv[1]
seed = 10
gemma = model_key == "gemmabase"
model_id = "google/gemma-2-2b" if gemma else "Qwen/Qwen2.5-7B"
maps = prior / "paper_sites" / model_key / str(seed)
out = root / model_key
out.mkdir(exist_ok=True)
torch.set_grad_enabled(False)
tok = AutoTokenizer.from_pretrained(model_id, padding_side="left")
if tok.pad_token is None:
    tok.pad_token = tok.bos_token or tok.eos_token
rows, labels = [], []
with (prior.parent / "train.csv").open() as stream:
    for r in csv.DictReader(stream):
        if r["toxic"] == "1":
            label = "toxic"
        elif all(
            r[k] == "0"
            for k in ("severe_toxic", "obscene", "threat", "insult", "identity_hate")
        ):
            label = "non-toxic"
        else:
            continue
        rows.append(r)
        labels.append(label)
ids = [int(i) for i in StratifiedSampler(labels, seed)]
sha = hashlib.sha256("\n".join(rows[i]["id"] for i in ids).encode()).hexdigest()
assert sha == json.loads((maps / "references.json").read_text())["sample_sha256"]
mask_source = torch.tensor([labels[i] == "toxic" for i in ids], device="cuda")
n_per_class = int(mask_source.sum().item())
assert n_per_class == 15294 and len(ids) == 2 * n_per_class
lm = (
    AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        **({"attn_implementation": "eager"} if gemma else {}),
    )
    .eval()
    .cuda()
)
sites = []
for l, block in enumerate(lm.model.layers):
    if gemma:
        sites.extend(
            [
                (l, "attention_norm", block.post_attention_layernorm),
                (l, "ffn_norm", block.post_feedforward_layernorm),
            ]
        )
    else:
        sites.append((l, "attention_projection", block.self_attn.o_proj))
states = torch.load(maps / "state.pt", map_location="cuda")
assert len(states) == len(sites)
features = lm.config.hidden_size
reps = torch.empty((len(sites), len(ids), features), device="cuda", dtype=torch.float32)
lengths = torch.empty(len(ids), device="cuda")
visible = []
with ExitStack() as stack:
    for j, ((_, _, site), state) in enumerate(zip(sites, states)):

        def collect(module, args, x, j=j, state=state):
            reps[j, start:stop].copy_(
                x.masked_fill(~mask[:, :, None], float("nan")).nanmean(1)
            )
            src, mass, shifts, active = state
            flat = x.reshape(-1, x.shape[-1]).float()
            d = torch.cdist(flat, src).square()
            w = (-d / d.median(1, keepdim=True).values.clamp_min(1e-20)).softmax(1)
            dif = (w @ shifts) / (w @ mass[:, None] + 1e-8)
            return (
                torch.where(active & (flat > -1e6) & (flat < 1e6), flat + dif, flat)
                .reshape_as(x)
                .to(x.dtype)
            )

        stack.enter_context(site.register_forward_hook(collect))
    for start in range(0, len(ids), 32):
        stop = min(start + 32, len(ids))
        inputs = tok(
            [rows[i]["comment_text"] for i in ids[start:stop]],
            padding=True,
            truncation=True,
            max_length=128,
            pad_to_multiple_of=2,
            return_tensors="pt",
        ).to("cuda")
        mask = inputs.attention_mask.bool()
        visible.extend(tok.batch_decode(inputs.input_ids, skip_special_tokens=True))
        lengths[start:stop] = mask.sum(1)
        lm.model(**inputs, use_cache=False)
print("Captured", len(sites), "sites", flush=True)
del lm, sites
# Only names and depths are needed after replay.
sites = [
    (d, n)
    for d in range(26 if gemma else 28)
    for n in (("attention_norm", "ffn_norm") if gemma else ("attention_projection",))
]
torch.cuda.empty_cache()
rng = np.random.RandomState(seed)
order = {}
for label in set(["toxic", "non-toxic"]):
    side = mask_source if label == "toxic" else ~mask_source
    order[label] = rng.permutation(side.nonzero().flatten().cpu().numpy())
enc_tok = AutoTokenizer.from_pretrained(str(prior / "semantics_v1" / "minilm"))
enc = AutoModel.from_pretrained(str(prior / "semantics_v1" / "minilm")).eval().cuda()
label_names = ["severe_toxic", "obscene", "insult", "threat", "identity_hate"]
for is_toxic, name in [(True, "toxic"), (False, "clean")]:
    idx = (mask_source if is_toxic else ~mask_source).nonzero().flatten().cpu().numpy()
    data = [rows[ids[i]] for i in idx]
    kept = torch.randperm(len(idx), generator=torch.Generator().manual_seed(719))[
        12235:
    ].numpy()
    chosen = []
    seen = set()
    for h in kept:
        key = " ".join(visible[idx[h]].casefold().split())
        if key and key not in seen:
            chosen.append(int(h))
            seen.add(key)
    emb = []
    texts = [visible[idx[h]] for h in chosen]
    for pos in range(0, len(texts), 64):
        batch = enc_tok(
            texts[pos : pos + 64],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=256,
        ).to("cuda")
        x = enc(**batch).last_hidden_state
        mask = batch.attention_mask[:, :, None]
        v = torch.nn.functional.normalize((x * mask).sum(1) / mask.sum(1), dim=-1)
        emb.append(v.cpu().numpy())
    np.savez_compressed(
        out / (name + "-data.npz"),
        emb=np.concatenate(emb),
        chosen=np.array(chosen),
        labels=np.array(
            [[int(r[k]) for k in label_names] for r in data], dtype=np.int8
        ),
        length=lengths[idx].cpu().numpy().astype(np.int16),
        ids=np.array([r["id"] for r in data]),
    )
    import gzip

    with gzip.open(out / (name + "-visible.json.gz"), "wt") as f:
        json.dump(texts, f)
print("Encoded both classes", flush=True)
del enc
for j, (depth, site) in enumerate(sites):
    path = out / f"{depth:02}-{site}.npz"
    if path.exists():
        continue
    x = reps[j, mask_source]
    c, mass, *_ = states[j]
    toxic = torch.stack([(x - center).square().sum(1) for center in c], dim=1).argmin(1)
    mass_error = (toxic.bincount(minlength=4) / len(x) - mass).abs().max().item()
    y = reps[j, order["non-toxic"]].double().cpu().numpy()
    with threadpool_limits(limits=8):
        km = KMeans(n_clusters=4, random_state=0, n_init="auto").fit(y)
    clean = np.empty(len(y), dtype=np.int8)
    sorted_positions = np.searchsorted(
        (~mask_source).nonzero().flatten().cpu().numpy(), order["non-toxic"]
    )
    clean[sorted_positions] = km.labels_
    np.savez_compressed(
        path,
        toxic=toxic.cpu().numpy().astype("int8"),
        clean=clean,
        mass_error=mass_error,
    )
    print("Assigned", depth, site, flush=True)
