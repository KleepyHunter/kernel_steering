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
from transformers import AutoModelForCausalLM, AutoTokenizer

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
        lengths[start:stop] = mask.sum(1)
        lm.model(**inputs, use_cache=False)
print("Captured", len(sites), "sites", flush=True)
del lm
torch.cuda.empty_cache()
counts = list(range(1, 11)) + [12, 16]


def d2(x, centers):
    return (
        x.square().sum(1, keepdim=True)
        + centers.square().sum(1)[None]
        - 2 * x @ centers.T
    ).clamp_min_(0)


def fit(x, k, rand):
    if k == 1:
        return x.mean(0, keepdim=True)
    gen = torch.Generator(device="cuda").manual_seed(rand)
    norm = x.square().sum(1)
    centers = x[torch.randint(len(x), (1,), generator=gen, device=x.device)]
    best = torch.full_like(norm, float("inf"))
    for _ in range(1, k):
        last = centers[-1]
        best = torch.minimum(
            best, (norm + last.square().sum() - 2 * (x @ last)).clamp_min(0)
        )
        chosen = torch.multinomial(best, 1, generator=gen)
        centers = torch.cat((centers, x[chosen]))
    prev = None
    for iteration in range(150):
        distances = norm[:, None] + centers.square().sum(1)[None] - 2 * x @ centers.T
        groups = distances.argmin(1)
        if prev is not None and (iteration % 4 == 0) and torch.equal(prev, groups):
            break
        weights = (groups[:, None] == torch.arange(k, device=x.device)).float().T
        size = weights.sum(1, keepdim=True)
        centers = torch.where(size > 0, (weights @ x) / size.clamp_min(1), centers)
        prev = groups
    return centers


def scores(x, c):
    dist = d2(x, c)
    return dist.min(1)


def multistart(x, k):
    options = [fit(x, k, base + k) for base in ([801] if k == 1 else [801, 1801, 2801])]
    return min(options, key=lambda c: scores(x, c).values.mean().item())


def silhouette(pair, groups, k):
    onehot = (groups[:, None] == torch.arange(k, device=groups.device)).float()
    sizes = onehot.sum(0)
    sums = pair @ onehot
    own = onehot.bool()
    a = (sums * onehot).sum(1) / (sizes[groups] - 1).clamp_min(1)
    b = (
        (sums / sizes.clamp_min(1))
        .masked_fill(own | (sizes == 0), float("inf"))
        .amin(1)
    )
    return (
        torch.where(
            (sizes[groups] > 1) & b.isfinite(),
            (b - a) / torch.maximum(a, b).clamp_min(1e-10),
            0.0,
        )
        .mean()
        .item()
    )


def run(side, j):
    sel = mask_source if side == "toxic" else ~mask_source
    x = reps[j, sel]
    perm = torch.randperm(len(x), generator=torch.Generator().manual_seed(719))
    ix = perm[:12235]
    hold = perm[12235:]
    train = x[ix]
    test = x[hold]
    # Euclidean k-means is translation invariant. Centering improves numerical precision.
    avg = train.mean(0)
    train = train - avg
    test = test - avg
    panel = test[:1536]
    pair = torch.cdist(panel, panel)
    pair.fill_diagonal_(0.0)
    result = {}
    for k in counts:
        c = multistart(train, k)
        vals = scores(test, c)
        size = vals.indices.bincount(minlength=k)
        row = {
            "train_sse_per_row": scores(train, c).values.mean().item(),
            "test_sse_per_row": vals.values.mean().item(),
            "test_masses": (size / len(test)).tolist(),
        }
        if k > 1:
            row["silhouette"] = silhouette(pair, vals.indices[: len(panel)], k)
        if k == 4:
            second = [
                scores(test, multistart(sub, 4)).indices.cpu().numpy()
                for sub in (train[::2], train[1::2])
            ]
            row["split_ari"] = adjusted_rand_score(*second)
            lens = lengths[sel][hold]
            mean = lens.mean()
            row["length_variance_explained"] = (
                sum(
                    (size[i] * (lens[vals.indices == i].mean() - mean) ** 2).item()
                    for i in range(k)
                    if size[i]
                )
                / (lens - mean).square().sum().item()
            )
            if side == "toxic":
                centers, mass, shifts, active = states[j]
                g = scores(x - avg, centers - avg).indices
                freq = g.bincount(minlength=4) / len(x)
                row["saved_mass_max_error"] = (freq - mass).abs().max().item()
                actual = scores(test, centers - avg)
                row["saved_silhouette"] = silhouette(
                    pair, actual.indices[: len(panel)], 4
                )
                row["ari_with_saved_map"] = adjusted_rand_score(
                    vals.indices.cpu().numpy(), actual.indices.cpu().numpy()
                )
        result[k] = row
    return result


for j, (depth, name, _) in enumerate(sites):
    dest = out / f"{depth:02}-{name}.json"
    if dest.exists():
        continue
    result = {
        "depth": depth,
        "site": name,
        "sha256": sha,
        "n_class": n_per_class,
        "n_train": 12235,
        "n_holdout": 3059,
    }
    for side in ("toxic", "clean"):
        result[side] = run(side, j)
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, allow_nan=False))
    tmp.replace(dest)
    print("Finished", model_key, depth, name, flush=True)
