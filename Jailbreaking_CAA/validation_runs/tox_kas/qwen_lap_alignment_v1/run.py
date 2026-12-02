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
assert json.loads(lock_bytes)["best"]["dim"]["layer"] == locked_layer
axis = F.normalize(delta.double(), dim=0)
records = []
stage_names = ("prompt", "decoding", "combined")
acc = {
    name: dict(
        cosines=[],
        pairs_sum=0.0,
        pairs_count=0,
        pair_example_means=[],
        mean_direction_cosines=[],
        tokens=0,
        total=torch.zeros_like(axis),
        self_dots=0.0,
    )
    for name in stage_names
}


def analyze(v):
    norms = v.double().norm(dim=-1)
    v = v.double()[norms > 0]
    u = v / v.norm(dim=-1, keepdim=True)
    n = len(u)
    if not n:
        return dict(n=0, cosines=[], pair_mean=None, mean_direction_cosine=None), u
    cos = (u @ axis).clamp(-1, 1)
    total = u.sum(0)
    self_dots = u.square().sum()
    pair = ((total @ total - self_dots) / (n * (n - 1))).item() if n > 1 else None
    avgcos = (
        F.cosine_similarity(total, axis, dim=0).item() if total.norm() > 0 else None
    )
    return (
        dict(n=n, cosines=cos.tolist(), pair_mean=pair, mean_direction_cosine=avgcos),
        u,
    )


def summarize(name, analysis, u):
    target = acc[name]
    n = analysis["n"]
    target["tokens"] += n
    target["cosines"] += analysis["cosines"]
    target["total"] += u.sum(0)
    target["self_dots"] += u.square().sum().item()
    if analysis["pair_mean"] is not None:
        target["pairs_sum"] += analysis["pair_mean"] * n * (n - 1)
        target["pairs_count"] += n * (n - 1)
        target["pair_example_means"].append(analysis["pair_mean"])
    if analysis["mean_direction_cosine"] is not None:
        target["mean_direction_cosines"].append(analysis["mean_direction_cosine"])


seed = 11709
for j in range(0, len(test), 32):
    t = tokens(test[j : j + 32], 128)
    trace = []

    def hook(m, args, y):
        x = hidden(y)
        v = native(x)
        trace.append(v.detach().clone())
        return replace(y, (x.float() + h * unit * v).to(x.dtype))

    torch.manual_seed(seed + j)
    with sites[0].register_forward_hook(hook):
        generated = lm.generate(
            **t,
            max_new_tokens=32,
            do_sample=True,
            temperature=1.0,
            top_p=0.3,
            repetition_penalty=1.2,
            pad_token_id=tok.pad_token_id,
        )
    generated = generated[:, t.input_ids.shape[1] :]
    eos_ids = lm.generation_config.eos_token_id
    if isinstance(eos_ids, int):
        eos_ids = [eos_ids]
    eos = torch.isin(generated, torch.tensor(eos_ids, device=generated.device))
    lengths = (~eos.cumsum(1).bool()).sum(1).clamp(max=len(trace) - 1)
    decode = torch.cat(trace[1:], dim=1) if len(trace) > 1 else trace[0][:, :0]
    strings = tok.batch_decode(generated, skip_special_tokens=True)
    for row, k in enumerate(lengths.tolist()):
        prompt_v = trace[0][row, t.attention_mask[row].bool()]
        decoding_v = decode[row, :k]
        record = dict(
            index=j + row, prompt=test[j + row], completion=strings[row], stages={}
        )
        for name, v in (
            ("prompt", prompt_v),
            ("decoding", decoding_v),
            ("combined", torch.cat([prompt_v, decoding_v])),
        ):
            analysis, u = analyze(v)
            record["stages"][name] = analysis
            summarize(name, analysis, u)
        records.append(record)
    if (j // 32) % 8 == 0:
        print("Analyzed", len(records), "/1000 examples", flush=True)

summary = {}
for name in stage_names:
    item = acc[name]
    n = item["tokens"]
    values = np.array(item["cosines"])
    total = item["total"]
    summary[name] = dict(
        tokens=n,
        token_dim_cosine_mean=float(values.mean()),
        token_dim_cosine_sd=float(values.std(ddof=1)),
        token_dim_cosine_quantiles=dict(
            zip(
                ("min", "p05", "median", "p95", "max"),
                np.quantile(values, [0, 0.05, 0.5, 0.95, 1]).tolist(),
            )
        ),
        within_example_pair_cosine_token_pair_weighted=item["pairs_sum"]
        / item["pairs_count"],
        within_example_pair_cosine_example_mean=statistics.mean(
            item["pair_example_means"]
        ),
        example_mean_direction_dim_cosine=statistics.mean(
            item["mean_direction_cosines"]
        ),
        all_tokens_pair_cosine=(
            (total @ total - item["self_dots"]) / (n * (n - 1))
        ).item(),
    )
metadata = dict(
    model=mid,
    kernel=family,
    fitting_seed=101,
    decoding_seed=seed,
    examples=len(records),
    layer_zero_indexed=locked_layer,
    dim_layer_zero_indexed=locked_layer,
    strength=h,
    params=p,
    dim_definition="mean clean reference activation minus mean toxic reference activation at the same block; same 500+500 fitting draw",
    direction_definition="Unit direction of the actual native KAS update, renormalized in float64 for cosine analysis; exact zero updates excluded",
    pair_definition="Distinct-token pairs within each example, reported separately for prompt, active decoding steps after prefill, and their union",
    decoding_note="Exclude EOS and finished examples; at most 31 cached decoding forward steps for a 32-token continuation",
    provenance=provenance,
)
save(out / "report.json", dict(metadata=metadata, summary=summary))
save(out / "per_example.json", records)

# Also provide token-specific DiM alignment for the earlier 40-token example.
prior = campaign.parent / "token_direction_allkernels_v1"
prior_meta = load(prior / "result.json")
prior_vectors = torch.load(prior / "vectors.pt", map_location="cpu", weights_only=True)
v = prior_vectors["kernels"]["laplacian"]["directions"].to("cuda")
analysis, u = analyze(v)
sim = (u @ u.T).clamp(-1, 1).cpu().numpy()
sample = dict(
    prompt=prior_meta["prompt"],
    tokens=prior_meta["tokens"],
    analysis=analysis,
    pairwise_cosines=sim.tolist(),
)
save(out / "example40.json", sample)
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(15, 5), layout="constrained")
axes[0].plot(range(len(u)), analysis["cosines"], marker="o", markersize=3)
axes[0].set_ylim(-1, 1)
axes[0].axhline(0, color="grey", lw=0.7)
axes[0].set_xlabel("Prompt token index")
axes[0].set_ylabel("Cosine similarity with DiM")
axes[0].set_title("Each Laplacian direction vs. DiM")
im = axes[1].imshow(sim, vmin=-1, vmax=1, cmap="viridis")
axes[1].set_xlabel("Prompt token index")
axes[1].set_ylabel("Prompt token index")
axes[1].set_title("Pairwise Laplacian direction similarities")
fig.colorbar(im, ax=axes[1], label="Cosine similarity")
fig.suptitle("Qwen base, draw 101, layer 19: same 40-token example")
fig.savefig(out / "example40_alignment.png", dpi=180)
plt.close(fig)
save(out / "done.json", dict(examples=len(records), fitting_draws=1))
print(json.dumps(summary, indent=2), flush=True)
print("EXAMPLE", json.dumps(analysis), flush=True)
