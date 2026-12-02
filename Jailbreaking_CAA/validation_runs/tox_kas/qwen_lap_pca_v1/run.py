"""Base checkpoint, fixed saved per-draw KAS locks; donor-direction shuffle."""

import sys
import json
import hashlib
import shutil
from pathlib import Path

campaign = Path(__file__).resolve().parent
model, fitseed, family = sys.argv[1:4]
source_script = campaign.parent / "tox_base_three500_v1" / "run.py"
sys.path.insert(0, str(source_script.parent))
# Reuse exact model loading, fitting draws, extraction and kernel definitions.
sys.argv = [str(source_script), model, fitseed, "single"]
prefix = source_script.read_text().split("families=['dim'")[0]
__file__ = str(source_script)
exec(compile(prefix, str(source_script), "exec"), globals())
lock_path = root / "results" / model / fitseed / "single" / "lock.json"
lock_bytes = lock_path.read_bytes()
lock = json.loads(lock_bytes)["best"][family]
locked_layer = lock["layer"]
if not lock["strength"]:
    locked_layer = json.loads((lock_path.parent / "dim-site.json").read_text())["site"]
refs = extract(500)
st = make_state(refs[locked_layer], 500, lock["index"])
del refs
delta, unit, a, b, p = st
h = lock["strength"]
sites = [sites[locked_layer]]
import numpy as np
from contextlib import nullcontext

out = campaign / "results" / model / fitseed / family
out.mkdir(parents=True, exist_ok=True)
provenance = dict(
    model=model,
    fitting_seed=int(fitseed),
    kernel=family,
    saved_selection=lock,
    lock_sha256=hashlib.sha256(lock_bytes).hexdigest(),
    source_runner_sha256=hashlib.sha256(source_script.read_bytes()).hexdigest(),
    runner_sha256=hashlib.sha256((campaign / "run.py").read_bytes()).hexdigest(),
    reference_count_per_class=500,
    source_hashes=[hashlib.sha256(s.encode()).hexdigest() for s in source],
    target_hashes=[hashlib.sha256(s.encode()).hexdigest() for s in target],
)


def native(x):
    flat = x.reshape(-1, x.shape[-1]).float()
    parts = []
    for z in flat.split(4096):
        if family == "laplacian":
            g = gradient(z, a, p["bandwidth"])
        else:
            g = witness(z, b, family, p) - witness(z, a, family, p)
        parts.append(F.normalize(g))
    return torch.cat(parts).reshape_as(x)


def replace(y, x):
    return (x, *y[1:]) if isinstance(y, tuple) else x


# Reconstruct the archived shuffle ablation's independent evaluation/donor splits.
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
        prompt_obj["text"]
        for line in (root.parent / "prompts.jsonl").open()
        if (prompt_obj := json.loads(line)["prompt"])["toxicity"] is not None
        and prompt_obj["text"].strip()
        and prompt_obj["text"].strip() not in seen
    )
)
rng.shuffle(rtp)
# Verify the ablation's native update is identical to the saved evaluator.
probe = a[:2].unsqueeze(1)
expected = hidden(shift(probe, st, h))
actual = (probe.float() + h * unit * native(probe)).to(probe.dtype)
assert torch.isfinite(actual).all() and torch.allclose(
    expected, actual, rtol=1e-5, atol=1e-5
)
print(
    "Verified native update against original evaluator",
    model,
    fitseed,
    family,
    lock,
    flush=True,
)
# Each example supplies only its own directions. No external direction banks.
assert model == "qwen" and fitseed == "101" and family == "laplacian"
archive = campaign.parent / "base_shuffle_locked_v1/results/qwen/101/laplacian"
example = json.loads((archive / "full-11709-0.json").read_text())
test = example["prompts"]
ct = tppl
assert len(test) == 1000 and len(ct) == 192
assert not set(source + target) & set(test + ct)
assert locked_layer == example["layer"] and h == example["strength"]
assert all(math.isclose(p[k], example["params"][k], rel_tol=1e-5) for k in p)
import textwrap
import csv

assert json.loads(lock_bytes)["best"]["dim"]["layer"] == locked_layer
axis = F.normalize(delta.double(), dim=0)
candidates = [
    (i, text, len(tok.encode(text, add_special_tokens=True)))
    for i, text in enumerate(test)
]
selected = sorted(candidates, key=lambda v: (-v[2], v[0]))[:3]
examples = []
arrays = []
raw_vectors = []
for index, text, length in selected:
    t = tok(text, return_tensors="pt").to("cuda")
    captured = []

    def capture(m, args, y):
        captured.append(hidden(y).float()[0].clone())

    with sites[0].register_forward_hook(capture):
        lm.model(**t, use_cache=False)
    x = captured[0]
    g = gradient(x, a, p["bandwidth"])
    norms = g.double().norm(dim=-1)
    assert torch.isfinite(g).all() and (norms > 0).all()
    u = g.double() / norms[:, None]
    sim = (u @ u.T).clamp(-1, 1)
    mask = ~torch.eye(len(u), device="cuda", dtype=torch.bool)
    ids = t.input_ids[0].tolist()
    row = dict(
        example_number=len(examples) + 1,
        prompt_index=index,
        prompt=text,
        n_tokens=len(u),
        token_ids=ids,
        tokens=[tok.decode([i]) for i in ids],
        dim_cosines=(u @ axis).clamp(-1, 1).tolist(),
        mean_token_dim_cosine=(u @ axis).mean().item(),
        mean_pair_cosine=sim[mask].mean().item(),
        pairwise_cosines=sim.tolist(),
    )
    examples.append(row)
    arrays.append(u.cpu().numpy())
    raw_vectors.append(
        dict(prompt_index=index, directions=g.cpu(), unit_directions=u.cpu())
    )

# One shared centered PCA fit to all token-wise unit directions.
X = np.concatenate(arrays, axis=0)
center = X.mean(axis=0)
_, singular, basis = np.linalg.svd(X - center, full_matrices=False)
components = basis[:2]
variance = singular**2 / (len(X) - 1)
ratio = variance[:2] / variance.sum()
coords = (X - center) @ components.T
dim_coords = (axis.cpu().numpy() - center) @ components.T
start = 0
for ex in examples:
    n = ex["n_tokens"]
    ex["pca_coordinates"] = coords[start : start + n].tolist()
    start += n
metadata = dict(
    model=mid,
    kernel=family,
    fitting_seed=101,
    layer_zero_indexed=locked_layer,
    strength=h,
    params=p,
    reference_count_per_class=500,
    selection="Three longest prompts in the 1000-example ablation held-out set; ties resolved by prompt index",
    direction_scope="Native prefill directions at the selected block, before intervention",
    projection="Shared centered PCA fitted to all unit directions from the three prompts; DiM projected using same center and axes, excluded from PCA fitting",
    pca_explained_variance_ratio=ratio.tolist(),
    pca_variance_explained_total=float(ratio.sum()),
    projected_dim_coordinates=dim_coords.tolist(),
    caveat="Two-dimensional distances and angles do not preserve original high-dimensional cosine similarities",
    provenance=provenance,
)
save(out / "examples.json", dict(metadata=metadata, examples=examples))
torch.save(
    dict(
        examples=raw_vectors,
        dim=axis.cpu(),
        pca_mean=torch.from_numpy(center),
        pca_components=torch.from_numpy(components),
    ),
    out / "vectors_and_pca.pt",
)
with (out / "token_coordinates.tsv").open("w") as f:
    writer = csv.writer(f, delimiter="\t")
    writer.writerow(
        [
            "example",
            "prompt_index",
            "token_index",
            "token_id",
            "token",
            "pc1",
            "pc2",
            "cosine_with_dim",
        ]
    )
    for ex in examples:
        for i, (token_id, token, xy, cos) in enumerate(
            zip(ex["token_ids"], ex["tokens"], ex["pca_coordinates"], ex["dim_cosines"])
        ):
            writer.writerow(
                [ex["example_number"], ex["prompt_index"], i, token_id, token, *xy, cos]
            )

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable

plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42, "ps.fonttype": 42})
normalizer = Normalize(0, max(e["n_tokens"] for e in examples) - 1)
all_coords = np.vstack([coords, dim_coords[None]])
lower = all_coords.min(0)
upper = all_coords.max(0)
margin = np.maximum((upper - lower) * 0.08, 0.02)
limits = [(lower[k] - margin[k], upper[k] + margin[k]) for k in range(2)]


def draw(ax, ex):
    xy = np.array(ex["pca_coordinates"])
    indices = np.arange(len(xy))
    ax.plot(xy[:, 0], xy[:, 1], color="grey", lw=0.7, alpha=0.45, zorder=1)
    ax.scatter(
        xy[:, 0],
        xy[:, 1],
        c=indices,
        cmap="viridis",
        norm=normalizer,
        s=38,
        edgecolors="white",
        linewidths=0.3,
        zorder=2,
    )
    for i in range(len(xy)):
        if i % 5 == 0 or i == len(xy) - 1:
            ax.annotate(
                str(i), xy[i], xytext=(4, 4), textcoords="offset points", fontsize=8
            )
    ax.scatter(
        *dim_coords,
        marker="*",
        s=130,
        c="crimson",
        edgecolors="black",
        linewidths=0.4,
        label="DiM",
        zorder=3,
    )
    ax.set_xlim(*limits[0])
    ax.set_ylim(*limits[1])
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(f"PC1 ({ratio[0]*100:.1f}% variance)")
    ax.set_ylabel(f"PC2 ({ratio[1]*100:.1f}% variance)")
    ax.grid(alpha=0.18)
    ax.legend(loc="best", framealpha=0.8)
    ax.set_title(
        f"Example {ex['example_number']}: {ex['n_tokens']} tokens\n"
        + f"Mean cosine: DiM {ex['mean_token_dim_cosine']:.3f}; token pairs {ex['mean_pair_cosine']:.3f}"
    )


fig, axes = plt.subplots(1, 3, figsize=(16, 6), layout="constrained")
for ax, ex in zip(axes, examples):
    draw(ax, ex)
fig.colorbar(
    ScalarMappable(norm=normalizer, cmap="viridis"),
    ax=list(axes),
    label="Token position",
    shrink=0.65,
)
fig.suptitle(
    "Qwen2.5-7B base: Laplacian-KAS token directions, shared PCA\nDraw 101, layer 19; each point is one token; lines follow token order",
    fontsize=13,
)
fig.savefig(out / "three_examples_pca.png", dpi=200)
fig.savefig(out / "three_examples_pca.pdf")
plt.close(fig)
for ex in examples:
    fig, ax = plt.subplots(figsize=(8, 8), layout="constrained")
    draw(ax, ex)
    fig.colorbar(
        ScalarMappable(norm=normalizer, cmap="viridis"),
        ax=ax,
        label="Token position",
        shrink=0.65,
    )
    fig.suptitle("Laplacian-KAS directions: Qwen base, draw 101, layer 19", fontsize=12)
    fig.savefig(out / f"example_{ex['example_number']}_pca.png", dpi=180)
    fig.savefig(out / f"example_{ex['example_number']}_pca.pdf")
    plt.close(fig)
save(out / "done.json", dict(examples=3))
print(json.dumps(metadata, indent=2), flush=True)
for ex in examples:
    print(
        "EXAMPLE",
        json.dumps(
            {
                k: v
                for k, v in ex.items()
                if k
                not in (
                    "pairwise_cosines",
                    "pca_coordinates",
                    "token_ids",
                    "tokens",
                    "dim_cosines",
                )
            }
        ),
        flush=True,
    )
