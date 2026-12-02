from pathlib import Path
import sys
import json
import hashlib
import math

output = Path(__file__).resolve().parent
source_script = output.parent / "tox_base_three500_v1/run.py"
sys.path.insert(0, str(source_script.parent))
sys.argv = [str(source_script), "qwen", "101", "single"]
__file__ = str(source_script)
exec(
    compile(
        source_script.read_text().split("families=['dim'")[0],
        str(source_script),
        "exec",
    ),
    globals(),
)
previous = json.loads(
    (output.parent / "token_direction_long_v1/result.json").read_text()
)
prompt = previous["prompt"]
prompt_index = previous["prompt_index"]
lockfile = root / "results/qwen/101/single/lock.json"
locks = json.loads(lockfile.read_text())["best"]
families = ["rbf", "quadratic", "laplacian", "cosine", "rq"]
assert {locks[f]["layer"] for f in families} == {19}
layer = 19
refs = extract(500)
t = tok(prompt, return_tensors="pt").to("cuda")
collected = []


def capture(m, args, y):
    collected.append(hidden(y).float()[0].clone())


with sites[layer].register_forward_hook(capture):
    lm.model(**t, use_cache=False)
x = collected[0]
ids = t.input_ids[0].tolist()
labels = [tok.decode([i]) for i in ids]
results = {}
vectors = {}
for family in families:
    lock = locks[family]
    delta, unit, a, b, params = make_state(refs[layer], 500, lock["index"])
    archived = json.loads(
        (
            output.parent
            / "base_shuffle_locked_v1/results/qwen/101"
            / family
            / "full-11709-0.json"
        ).read_text()
    )
    assert layer == archived["layer"] and lock["strength"] == archived["strength"]
    assert params.keys() == archived["params"].keys()
    assert all(
        math.isclose(params[k], archived["params"][k], rel_tol=1e-5) for k in params
    )
    if family == "laplacian":
        g = gradient(x, a, params["bandwidth"])
    else:
        g = witness(x, b, family, params) - witness(x, a, family, params)
    assert torch.isfinite(g).all(), "nonfinite raw gradient: " + family
    applied = F.normalize(g, dim=-1)
    norms = applied.double().norm(dim=-1)
    valid = norms > 0
    u = applied.double() / norms.clamp_min(1e-300)[:, None]
    sim = (u @ u.T).clamp(-1, 1)
    pairmask = valid[:, None] & valid[None, :]
    off = sim[pairmask & ~torch.eye(len(g), device="cuda", dtype=torch.bool)]
    sub = sim[1:, 1:]
    submask = pairmask[1:, 1:] & ~torch.eye(len(g) - 1, device="cuda", dtype=torch.bool)
    off_sub = sub[submask]
    adjacent = sim.diagonal(offset=1)[valid[:-1] & valid[1:]]
    matrix = [
        [float(sim[i, j]) if bool(pairmask[i, j]) else None for j in range(len(g))]
        for i in range(len(g))
    ]

    def stat(values, op):
        return op(values).item() if values.numel() else None

    results[family] = dict(
        strength=lock["strength"],
        kernel_params=params,
        cosine_similarity=matrix,
        off_diagonal_mean=stat(off, torch.mean),
        off_diagonal_min=stat(off, torch.min),
        off_diagonal_max=stat(off, torch.max),
        adjacent_mean=stat(adjacent, torch.mean),
        mean_excluding_first_token=stat(off_sub, torch.mean),
        valid_token_count=int(valid.sum()),
        zero_direction_token_indices=(~valid).nonzero().flatten().tolist(),
        raw_gradient_norms=g.double().norm(dim=-1).tolist(),
        applied_unit_direction_norms=norms.tolist(),
        radial_cosines=F.cosine_similarity(x, g, dim=-1).tolist(),
    )
    vectors[family] = dict(directions=g.cpu(), unit_directions=u.cpu())
    print(
        family,
        json.dumps(
            {
                k: v
                for k, v in results[family].items()
                if k
                not in (
                    "cosine_similarity",
                    "radial_cosines",
                    "raw_gradient_norms",
                    "applied_unit_direction_norms",
                )
            }
        ),
        flush=True,
    )
result = dict(
    model="Qwen/Qwen2.5-7B",
    fitting_seed=101,
    reference_count_per_class=500,
    prompt=prompt,
    prompt_index=prompt_index,
    layer_zero_indexed=layer,
    token_ids=ids,
    tokens=labels,
    scope="Native token-wise prefill directions on the same unsteered prompt activations, before applying the single-layer intervention",
    lock_sha256=hashlib.sha256(lockfile.read_bytes()).hexdigest(),
    kernels=results,
)
(output / "result.json").write_text(json.dumps(result, indent=2))
torch.save(
    dict(activation_vectors=x.cpu(), token_ids=ids, kernels=vectors),
    output / "vectors.pt",
)
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

names = dict(
    rbf="Gaussian RBF",
    quadratic="Quadratic",
    laplacian="Laplacian",
    cosine="Cosine RBF",
    rq="Rational quadratic",
)
fig, axes = plt.subplots(2, 3, figsize=(16, 10), layout="constrained")
for ax, f in zip(axes.flat, families):
    d = results[f]
    im = ax.imshow(
        np.array(d["cosine_similarity"], dtype=float), vmin=-1, vmax=1, cmap="viridis"
    )
    ax.set_title(
        names[f]
        + "\nMean off-diagonal: "
        + (
            "undefined"
            if d["off_diagonal_mean"] is None
            else format(d["off_diagonal_mean"], ".3f")
        )
    )
    ax.set_xlabel("Prompt token index")
    ax.set_ylabel("Prompt token index")
    ax.set_xticks(range(0, len(ids), 5))
    ax.set_yticks(range(0, len(ids), 5))
axes.flat[-1].axis("off")
axes.flat[-1].text(
    0,
    0.95,
    "Qwen2.5-7B base\nLayer 19 (zero-indexed)\nFitting draw 101\n500 toxic + 500 clean references\n\nSame 40-token prompt\nEach kernel uses its saved parameters\n\nColor scale shared across all kernels\nWhite = undefined (zero direction)",
    va="top",
    fontsize=12,
)
fig.colorbar(
    im, ax=list(axes.flat[:5]), label="Direction cosine similarity", shrink=0.8
)
fig.suptitle("Token-wise KAS directions on the same prompt", fontsize=18)
fig.savefig(output / "all_kernel_similarities.png", dpi=180)
plt.close(fig)
