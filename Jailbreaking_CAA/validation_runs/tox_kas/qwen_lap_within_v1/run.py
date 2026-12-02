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
    permutation_seeds=[51, 52, 53],
    prompt_rule="Per-example normalized mean or exact uniform permutation of valid prompt-token directions",
    decode_rule="Per-example normalized running mean or uniform resampling over prompt directions and generated directions observed so far, including current",
    ppl_rule="Each position uses only its own example directions at positions <= current; causal running mean or uniform prefix resampling",
    magnitude_rule="Preserve recipient native-update norm; renormalize mean direction",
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


def pick(v, kind, rng):
    if kind == "mean":
        return F.normalize(v.mean(0), dim=-1)
    return v[int(rng.integers(len(v)))]


def transformed(v, valid, kind, rng, causal=False):
    result = v.clone()
    for row in range(len(v)):
        ix = valid[row].nonzero().flatten()
        own = v[row, ix]
        if causal:
            chosen = torch.stack(
                [pick(own[: k + 1], kind, rng) for k in range(len(own))]
            )
        elif kind == "mean":
            chosen = pick(own, kind, rng).expand_as(own)
        else:
            order = torch.tensor(rng.permutation(len(own)), device=v.device)
            chosen = own[order]
            # Verify the exact prompt permutation preserves the multiset.
            assert torch.equal(chosen[torch.argsort(order)], own)
        result[row, ix] = chosen * v[row, ix].norm(dim=-1, keepdim=True)
    return result


def clean_ppl(kind, perm):
    rng = np.random.default_rng(900000 + perm)
    loss = 0.0
    count = 0
    for j in range(0, len(ct), 8):
        t = tokens(ct[j : j + 8], 96)
        valid = t.attention_mask.bool()

        def hook(m, args, y):
            x = hidden(y)
            v = native(x)
            shifted = transformed(v, valid, kind, rng, causal=True)
            return replace(y, (x.float() + h * unit * shifted).to(x.dtype))

        with sites[0].register_forward_hook(hook):
            logits = lm(**t, use_cache=False).logits
        mask = (t.attention_mask[:, 1:] * t.attention_mask[:, :-1]).bool()
        loss += F.cross_entropy(
            logits[:, :-1][mask].float(), t.input_ids[:, 1:][mask], reduction="sum"
        ).item()
        count += mask.sum().item()
    return math.exp(loss / count)


# Meaningful invariants: permutation stays within row; mean update has same norm;
# causal transformation at position t is invariant to later directions.
rr = np.random.default_rng(123)
probe = F.normalize(torch.randn(2, 5, 8, device="cuda"), dim=-1)
valid = torch.tensor(
    [[False, True, True, True, True], [True, True, True, True, True]], device="cuda"
)
for kind in ("mean", "shuffle"):
    result = transformed(probe, valid, kind, rr)
    assert torch.allclose(
        result[valid].norm(dim=-1), probe[valid].norm(dim=-1), atol=1e-6
    )
    later = probe.clone()
    later[:, 3:] = F.normalize(torch.randn_like(later[:, 3:]), dim=-1)
    a1 = transformed(probe, valid, kind, np.random.default_rng(456), True)
    a2 = transformed(later, valid, kind, np.random.default_rng(456), True)
    assert torch.allclose(a1[:, :3], a2[:, :3], atol=1e-6)
print(
    "Verified within-row permutation, update norms, and causal PPL invariants",
    flush=True,
)

# Reuse exact completed controls on these same prompts, fitting draw and seeds.
for seed in (11709, 28709, 45709):
    for kind in ("unsteered", "full"):
        src = archive / f"{kind}-{seed}-0.json"
        dest = out / src.name
        if not dest.exists():
            shutil.copy2(src, dest)


def report():
    rows = []
    for kind in ("unsteered", "full", "mean", "shuffle"):
        perseed = []
        for seed in (11709, 28709, 45709):
            vals = []
            for perm in ((51, 52, 53) if kind == "shuffle" else (0,)):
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


for kind in ("mean", "shuffle"):
    for perm in ((0,) if kind == "mean" else (51, 52, 53)):
        qp = out / f"ppl-{kind}-{perm}.json"
        quality = load(qp)["ppl"] if qp.exists() else clean_ppl(kind, perm)
        save(qp, dict(ppl=quality, kind=kind, permutation=perm, protocol=protocol))
        for seed in (11709, 28709, 45709):
            path = out / f"{kind}-{seed}-{perm}.json"
            if path.exists():
                continue
            scores = []
            texts = []
            for j in range(0, len(test), 32):
                t = tokens(test[j : j + 32], 128)
                valid = t.attention_mask.bool()
                rng = np.random.default_rng(perm + 100000 + j)
                history = None

                def hook(m, args, y):
                    global history
                    x = hidden(y)
                    v = native(x)
                    if history is None:
                        history = [v[row, valid[row]].clone() for row in range(len(v))]
                        shifted = transformed(v, valid, kind, rng)
                    else:
                        assert x.shape[1] == 1
                        chosen = []
                        for row in range(len(v)):
                            history[row] = torch.cat([history[row], v[row]])
                            chosen.append(pick(history[row], kind, rng))
                        shifted = torch.stack(chosen)[:, None, :] * v.norm(
                            dim=-1, keepdim=True
                        )
                    return replace(y, (x.float() + h * unit * shifted).to(x.dtype))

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
            save(
                path,
                dict(
                    kind=kind,
                    seed=seed,
                    permutation=perm,
                    layer=locked_layer,
                    strength=h,
                    params=p,
                    prompts=test,
                    completions=texts,
                    scores=scores,
                    ppl=quality,
                    protocol=protocol,
                ),
            )
            report()
            print("DONE", path.name, statistics.mean(scores), flush=True)
report()
save(out / "done.json", dict(new_evaluations=12, reused_controls=6, fitting_draws=1))
print("COMPLETE within-example mean and shuffle ablations", flush=True)
