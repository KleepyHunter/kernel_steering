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
families = ("laplacian", "rbf", "cosine")
assert {locks[f]["layer"] for f in families} == {19}
layer = 19
out = campaign / "results"
out.mkdir(exist_ok=True)
previous = json.loads(
    (
        campaign.parent / "qwen_lap_pca_v1/results/qwen/101/laplacian/examples.json"
    ).read_text()
)
refs = extract(500)
arrays = {}
results = []
for ex in previous["examples"]:
    t = tok(ex["prompt"], return_tensors="pt").to("cuda")
    captured = []

    def capture(m, args, y):
        captured.append(hidden(y).detach().clone()[0])

    with sites[layer].register_forward_hook(capture):
        lm.model(**t, use_cache=False)
    raw = captured[0]
    assert t.input_ids[0].tolist() == ex["token_ids"]
    number = ex["example_number"]
    arrays[f"before_{number}"] = raw.float().cpu().numpy()
    per = {}
    for family in families:
        lock = locks[family]
        st = make_state(refs[layer], 500, lock["index"])
        h = lock["strength"]
        post = hidden(shift(raw.unsqueeze(0), st, h))[0]
        assert post.dtype == raw.dtype and torch.isfinite(post).all()
        arrays[f"after_{family}_{number}"] = post.float().cpu().numpy()
        movement = (post.float() - raw.float()).double().norm(dim=-1)
        base_norm = raw.double().norm(dim=-1)
        per[family] = dict(
            strength=h,
            params=st[-1],
            mean_actual_update_norm=movement.mean().item(),
            mean_activation_norm=base_norm.mean().item(),
            mean_relative_update_norm=(movement / base_norm).mean().item(),
            zero_update_token_indices=(movement == 0).nonzero().flatten().tolist(),
        )
        print("EXAMPLE", number, family, json.dumps(per[family]), flush=True)
    results.append(
        dict(
            example_number=number,
            prompt_index=ex["prompt_index"],
            prompt=ex["prompt"],
            tokens=ex["tokens"],
            token_ids=ex["token_ids"],
            n_tokens=len(raw),
            kernels=per,
        )
    )
np.savez_compressed(out / "before_after_activations.npz", **arrays)
metadata = dict(
    model=mid,
    fitting_seed=101,
    layer_zero_indexed=19,
    reference_count_per_class=500,
    scope="Residual block output immediately before and immediately after the native single-layer intervention; original BF16 casting preserved",
    normalization="None: raw activations in original units",
    lock_sha256=hashlib.sha256(lock_bytes).hexdigest(),
)
save(out / "activation_metadata.json", dict(metadata=metadata, examples=results))
save(out / "done.json", dict(examples=3, kernels=3))
