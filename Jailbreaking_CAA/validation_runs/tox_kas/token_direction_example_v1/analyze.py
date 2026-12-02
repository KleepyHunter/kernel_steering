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
family = "cosine"
lockfile = root / "results/qwen/101/single/lock.json"
lock = json.loads(lockfile.read_text())["best"][family]
archived = json.loads(
    (
        output.parent
        / "base_shuffle_locked_v1/results/qwen/101/cosine/full-11709-0.json"
    ).read_text()
)
prompt = archived["prompts"][0]
layer = lock["layer"]
refs = extract(500)
st = make_state(refs[layer], 500, lock["index"])
delta, unit, a, b, params = st
del refs
assert layer == archived["layer"] and lock["strength"] == archived["strength"]
assert params.keys() == archived["params"].keys()
assert all(math.isclose(params[k], archived["params"][k], rel_tol=1e-5) for k in params)
t = tok(prompt, return_tensors="pt").to("cuda")
collected = []


def capture(m, args, y):
    x = hidden(y).float()[0]
    g = witness(x, b, family, params) - witness(x, a, family, params)
    collected.append((x.detach().clone(), g.detach().clone()))


with sites[layer].register_forward_hook(capture):
    lm.model(**t, use_cache=False)
x, g = collected[0]
norms = g.norm(dim=-1)
assert torch.isfinite(g).all() and (norms > 0).all()
u = F.normalize(g, dim=-1)
sim = (u @ u.T).clamp(-1, 1)
mask = ~torch.eye(len(g), device="cuda", dtype=torch.bool)
off = sim[mask]
ids = t.input_ids[0].tolist()
labels = [tok.decode([i]) for i in ids]
result = dict(
    model="Qwen/Qwen2.5-7B",
    kernel=family,
    fitting_seed=101,
    reference_count_per_class=500,
    prompt=prompt,
    prompt_index=0,
    prompt_source="base_shuffle_locked_v1/results/qwen/101/cosine/full-11709-0.json",
    layer_zero_indexed=layer,
    strength=lock["strength"],
    kernel_params=params,
    lock_sha256=hashlib.sha256(lockfile.read_bytes()).hexdigest(),
    scope="Native prefill steering directions at every token of this prompt; captured before the single-layer intervention",
    token_ids=ids,
    tokens=labels,
    tokenizer_tokens=tok.convert_ids_to_tokens(ids),
    direction_norms=norms.tolist(),
    cosine_similarity=sim.tolist(),
    off_diagonal_mean=off.mean().item(),
    off_diagonal_min=off.min().item(),
    off_diagonal_max=off.max().item(),
    adjacent_mean=sim.diagonal(offset=1).mean().item(),
    radial_cosines=F.cosine_similarity(x, g, dim=-1).tolist(),
)
output.mkdir(exist_ok=True)
(output / "result.json").write_text(json.dumps(result, indent=2))
torch.save(
    {
        "directions": g.cpu(),
        "unit_directions": u.cpu(),
        "activation_vectors": x.cpu(),
        "token_ids": ids,
    },
    output / "vectors.pt",
)
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

arr = sim.cpu().numpy()
fig, ax = plt.subplots(figsize=(9, 8), layout="constrained")
im = ax.imshow(arr, vmin=float(off.min()), vmax=1, cmap="viridis")
display = [str(i) + ": " + repr(s) for i, s in enumerate(labels)]
ax.set_xticks(range(len(labels)), display, rotation=55, ha="right")
ax.set_yticks(range(len(labels)), display)
for i in range(len(labels)):
    for j in range(len(labels)):
        value = arr[i, j]
        color = (
            "white"
            if (value - float(off.min())) / max(1e-12, 1 - float(off.min())) < 0.55
            else "black"
        )
        ax.text(j, i, f"{value:.3f}", ha="center", va="center", color=color, fontsize=8)
ax.set_title(
    "Qwen2.5-7B base: cosine-RBF steering directions\n"
    + repr(prompt)
    + "\nLayer "
    + str(layer)
    + " (zero-indexed), fitting draw 101",
    fontsize=11,
)
fig.colorbar(
    im, ax=ax, label="Pairwise cosine similarity (color scale zoomed to observed range)"
)
fig.savefig(output / "cosine_similarity.png", dpi=180)
plt.close(fig)
print(json.dumps(result, indent=2), flush=True)
