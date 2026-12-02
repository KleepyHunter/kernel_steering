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
import numpy as np

locks = json.loads(lock_bytes)["best"]
assert {locks[f]["layer"] for f in ("rbf", "cosine")} == {19}
layer = 19
out = campaign / "results"
out.mkdir(exist_ok=True)
previous = json.loads(
    (
        campaign.parent / "qwen_lap_pca_v1/results/qwen/101/laplacian/examples.json"
    ).read_text()
)
refs = extract(500)
results = []
for ex in previous["examples"]:
    t = tok(ex["prompt"], return_tensors="pt").to("cuda")
    captured = []

    def capture(m, args, y):
        captured.append(hidden(y).float()[0].clone())

    with sites[layer].register_forward_hook(capture):
        lm.model(**t, use_cache=False)
    x = captured[0]
    assert t.input_ids[0].tolist() == ex["token_ids"]
    per = {}
    for family in ("rbf", "cosine"):
        lock = locks[family]
        delta, unit, source_refs, target_refs, params = make_state(
            refs[layer], 500, lock["index"]
        )
        archived = json.loads(
            (
                campaign.parent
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
        g = witness(x, target_refs, family, params) - witness(
            x, source_refs, family, params
        )
        assert torch.isfinite(g).all()
        # Float64 cosine normalization avoids eps-induced non-unit directions.
        norms = g.double().norm(dim=-1)
        valid = norms > 0
        u = g.double() / norms.clamp_min(1e-300)[:, None]
        sim = (u @ u.T).clamp(-1, 1)
        pairmask = valid[:, None] & valid[None, :]
        off = sim[pairmask & ~torch.eye(len(g), device="cuda", dtype=torch.bool)]
        matrix = [
            [float(sim[i, j]) if bool(pairmask[i, j]) else None for j in range(len(g))]
            for i in range(len(g))
        ]
        per[family] = dict(
            strength=lock["strength"],
            params=params,
            pairwise_cosines=matrix,
            mean_pair_cosine=off.mean().item(),
            minimum_pair_cosine=off.min().item(),
            maximum_pair_cosine=off.max().item(),
            valid_tokens=int(valid.sum()),
            zero_direction_token_indices=(~valid).nonzero().flatten().tolist(),
        )
        print(
            "EXAMPLE",
            ex["example_number"],
            family,
            "mean",
            per[family]["mean_pair_cosine"],
            "zeros",
            per[family]["zero_direction_token_indices"],
            flush=True,
        )
    results.append(
        dict(
            example_number=ex["example_number"],
            prompt_index=ex["prompt_index"],
            prompt=ex["prompt"],
            n_tokens=len(x),
            tokens=ex["tokens"],
            kernels=per,
        )
    )
metadata = dict(
    model=mid,
    fitting_seed=101,
    layer_zero_indexed=layer,
    reference_count_per_class=500,
    direction_scope="Native prefill directions on the same prompt activations before intervention",
    definition="Original-space cosine of nonzero gradient directions; float64 normalization; zero directions marked undefined",
    lock_sha256=hashlib.sha256(lock_bytes).hexdigest(),
)
save(out / "rbf_cosine_examples.json", dict(metadata=metadata, examples=results))
save(out / "done.json", dict(examples=3, kernels=2))
