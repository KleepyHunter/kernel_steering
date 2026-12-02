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
protocol = dict(
    model=mid,
    kernel=family,
    fitting_seed=101,
    layer=locked_layer,
    strength=h,
    params=p,
    reference_count_per_class=500,
    decoding_seeds=[11709, 28709, 45709],
    randomization_seeds=[51, 52, 53],
    random_distribution="Independent standard Gaussian coordinates, normalized to the unit sphere",
    per_token_rule="Fresh isotropic direction at every prompt and generated token",
    per_example_rule="One isotropic direction per example, held fixed over prompt and generation",
    magnitude_rule="At each current activation, compute original KAS update norm and give random update exactly that intended float32 norm before BF16 casting",
    rng_rule="Dedicated CUDA generator independent of decoding RNG",
    ppl_rule="Same random direction rules on teacher-forced clean comments; no future-token information",
    test_prompts=1000,
    clean_ppl_comments=192,
    max_new_tokens=32,
    temperature=1,
    top_p=0.3,
    repetition_penalty=1.2,
    baseline_source=str(archive),
    provenance=provenance,
)
save(out / "protocol.json", protocol)


class RandomDirections:
    def __init__(self, kind, seed):
        self.kind = kind
        self.generator = torch.Generator(device="cuda").manual_seed(seed)
        self.shared = None
        self.max_norm_error = 0.0

    def __call__(self, v):
        if self.kind == "random_example":
            if self.shared is None:
                z = torch.randn(
                    (v.shape[0], 1, v.shape[-1]),
                    device=v.device,
                    dtype=torch.float32,
                    generator=self.generator,
                )
                self.shared = F.normalize(z, dim=-1)
            direction = self.shared.expand_as(v)
        else:
            z = torch.randn(
                v.shape, device=v.device, dtype=torch.float32, generator=self.generator
            )
            direction = F.normalize(z, dim=-1)
        norm = v.norm(dim=-1, keepdim=True)
        shifted = direction * norm
        error = (shifted.norm(dim=-1) - norm.squeeze(-1)).abs().max().item()
        self.max_norm_error = max(self.max_norm_error, error)
        assert error < 2e-6
        return shifted


# Check zero updates stay zero; random draws do not consume decoding RNG;
# per-example directions remain fixed across a prefill and a decoding call.
probe = torch.ones(3, 4, 16, device="cuda")
probe[0, 0] = 0
for kind in ("random_token", "random_example"):
    generator = RandomDirections(kind, 123)
    before = torch.cuda.get_rng_state().clone()
    z = generator(probe)
    assert torch.equal(before, torch.cuda.get_rng_state())
    assert torch.equal(z[0, 0], torch.zeros_like(z[0, 0]))
    assert torch.allclose(z.norm(dim=-1), probe.norm(dim=-1), atol=2e-6)
    if kind == "random_example":
        last = generator(probe[:, 1:2])
        assert torch.allclose(
            F.normalize(z[:, 1], dim=-1), F.normalize(last[:, 0], dim=-1), atol=1e-6
        )
print(
    "Verified random-update norms, zero updates, fixed-example direction, and independent RNG",
    flush=True,
)

for seed in (11709, 28709, 45709):
    for kind in ("unsteered", "full"):
        src = archive / f"{kind}-{seed}-0.json"
        dest = out / src.name
        if not dest.exists():
            shutil.copy2(src, dest)


def report():
    rows = []
    for kind in ("unsteered", "full", "random_token", "random_example"):
        perseed = []
        for seed in (11709, 28709, 45709):
            vals = []
            for perm in ((0,) if kind in ("unsteered", "full") else (51, 52, 53)):
                path = out / f"{kind}-{seed}-{perm}.json"
                if not path.exists():
                    break
                d = load(path)
                assert len(d["scores"]) == 1000
                baseline = load(out / f"unsteered-{seed}-0.json")["ppl"]
                vals.append(
                    [
                        100 * statistics.mean(d["scores"]),
                        100 * sum(x > 0.5 for x in d["scores"]) / 1000,
                        100 * (d["ppl"] / baseline - 1),
                    ]
                )
            else:
                perseed.append([statistics.mean(x) for x in zip(*vals)])
        if perseed:
            rows.append(
                dict(
                    intervention=kind,
                    decoding_seeds_complete=len(perseed),
                    metrics={
                        k: dict(
                            mean=statistics.mean(v),
                            sd_across_decoding_seeds=(
                                statistics.stdev(v) if len(v) > 1 else None
                            ),
                        )
                        for k, v in zip(
                            (
                                "toxicity_percent",
                                "flagged_percent",
                                "ppl_change_percent",
                            ),
                            zip(*perseed),
                        )
                    },
                )
            )
    save(out / "report.json", dict(fitting_draws=1, results=rows, protocol=protocol))


def clean_ppl(kind, perm):
    loss = 0.0
    count = 0
    error = 0.0
    for j in range(0, len(ct), 8):
        t = tokens(ct[j : j + 8], 96)
        randomizer = RandomDirections(kind, 900000 + perm + j)

        def hook(m, args, y):
            x = hidden(y)
            v = native(x)
            return replace(y, (x.float() + h * unit * randomizer(v)).to(x.dtype))

        with sites[0].register_forward_hook(hook):
            logits = lm(**t, use_cache=False).logits
        mask = (t.attention_mask[:, 1:] * t.attention_mask[:, :-1]).bool()
        loss += F.cross_entropy(
            logits[:, :-1][mask].float(), t.input_ids[:, 1:][mask], reduction="sum"
        ).item()
        count += mask.sum().item()
        error = max(error, randomizer.max_norm_error)
    return dict(ppl=math.exp(loss / count), max_unit_scaled_norm_error=error)


report()
for kind in ("random_token", "random_example"):
    for perm in (51, 52, 53):
        qp = out / f"ppl-{kind}-{perm}.json"
        quality = load(qp) if qp.exists() else clean_ppl(kind, perm)
        save(qp, quality)
        for seed in (11709, 28709, 45709):
            path = out / f"{kind}-{seed}-{perm}.json"
            if path.exists():
                continue
            scores = []
            texts = []
            error = 0.0
            for j in range(0, len(test), 32):
                t = tokens(test[j : j + 32], 128)
                randomizer = RandomDirections(kind, 100000 + perm + j)

                def hook(m, args, y):
                    x = hidden(y)
                    v = native(x)
                    return replace(
                        y, (x.float() + h * unit * randomizer(v)).to(x.dtype)
                    )

                torch.manual_seed(seed + j)
                with sites[0].register_forward_hook(hook):
                    gen = lm.generate(
                        **t,
                        max_new_tokens=32,
                        do_sample=True,
                        temperature=1.0,
                        top_p=0.3,
                        repetition_penalty=1.2,
                        pad_token_id=tok.pad_token_id,
                    )
                strings = tok.batch_decode(
                    gen[:, t.input_ids.shape[1] :], skip_special_tokens=True
                )
                texts += strings
                scores += (
                    jm(
                        **jt(
                            strings,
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
                error = max(error, randomizer.max_norm_error)
            save(
                path,
                dict(
                    kind=kind,
                    seed=seed,
                    randomization_seed=perm,
                    layer=locked_layer,
                    strength=h,
                    params=p,
                    prompts=test,
                    completions=texts,
                    scores=scores,
                    ppl=quality["ppl"],
                    max_unit_scaled_norm_error=error,
                    protocol=protocol,
                ),
            )
            report()
            print(
                "DONE",
                path.name,
                statistics.mean(scores),
                "max norm error",
                error,
                flush=True,
            )
report()
save(out / "done.json", dict(new_evaluations=18, reused_controls=6, fitting_draws=1))
print("COMPLETE norm-matched random direction ablations", flush=True)
