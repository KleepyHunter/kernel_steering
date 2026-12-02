"""Select sequential interventions under an absolute Wikipedia PPL increase below one."""

import hashlib
import json
import math
from contextlib import ExitStack
from pathlib import Path

study = Path(__file__).resolve().parent
original = Path.cwd() / "run.py"
prefix, tail = original.read_text().split("family='dim'\nbase=cached", 1)
env = {"__file__": str(original), "__name__": "__main__"}
exec(compile(prefix, str(original), "exec"), env)
torch, tok, lm = (env[key] for key in ("torch", "tok", "lm"))
read, save, out = (env[key] for key in ("load", "save", "out"))
model, draw, mode = env["model"], env["seedarg"], env["mode"]
assert mode == "sequential"
root = study / "results" / original.parent.name / model
dest = root / draw
dest.mkdir(parents=True, exist_ok=True)
data = study / "wikipedia.json"
corpus_hash = hashlib.sha256(data.read_bytes()).hexdigest()
sentences = read(data)
assert len(sentences) == 20000
# Match AcT's no-prompt parallel scorer: right padding, first 50 tokens,
# exponentiate each sentence's mean NLL before averaging over sentences.
ids = tok(sentences, truncation=True, max_length=50, padding=False)["input_ids"]
usable = [r for r in ids if len(r) > 1]
assert len(usable) >= 19900


def score_wikipedia(family, row, ceiling=None):
    env["family"] = family
    strength = row["strength"]
    total = 0.0
    done = 0
    saved_side = tok.padding_side
    with ExitStack() as stack:
        states = env["fit_states"]("sequential", 500, row["index"], strength, -1)
        env["hooks"](stack, states, strength)
        tok.padding_side = "right"
        try:
            for start in range(0, len(usable), 32):
                batch = tok.pad(
                    {"input_ids": usable[start : start + 32]},
                    padding=True,
                    return_tensors="pt",
                ).to("cuda")
                mask = batch.attention_mask[:, 1:]
                logits = lm(**batch, use_cache=False).logits[:, :-1]
                losses = torch.nn.functional.cross_entropy(
                    logits.flatten(0, 1),
                    batch.input_ids[:, 1:].reshape(-1),
                    reduction="none",
                ).reshape_as(mask)
                ppls = ((losses.float() * mask).sum(1) / mask.sum(1)).double().exp()
                if not torch.isfinite(ppls).all():
                    raise FloatingPointError((family, row["index"], strength, start))
                total += ppls.sum().item()
                done += len(ppls)
                # Every remaining sentence has PPL >= 1. This is a deterministic
                # lower bound on the complete mean, not a subset-based estimate.
                lower = (total + len(usable) - done) / len(usable)
                if ceiling is not None and lower > ceiling + 1e-8:
                    return dict(
                        ppl=None,
                        lower_bound=lower,
                        scored=done,
                        eligible=False,
                        corpus=corpus_hash,
                    )
        finally:
            tok.padding_side = saved_side
    mean = total / len(usable)
    return dict(
        ppl=mean,
        scored=done,
        eligible=ceiling is None or mean < ceiling,
        corpus=corpus_hash,
    )


base = read(out / "baseline-val.json")
baseline_path = root / "wikipedia-baseline.json"
if not baseline_path.exists():
    save(baseline_path, score_wikipedia("dim", base))
baseline = read(baseline_path)
assert baseline["corpus"] == corpus_hash and baseline["scored"] == len(usable)
cap = baseline["ppl"] + 1.0
best = {}
for family in env["families"]:
    candidates = [base]
    for index in range(env["indices"][family]):
        rows = read(out / f"val--1-{family}-{index}.json")
        assert [r["strength"] for r in rows] == env["strengths"]
        candidates.extend(rows)
    for r in sorted(
        candidates,
        key=lambda r: tuple(r[k] for k in ("prob", "strength", "layer", "index")),
    ):
        if r["strength"] == 0:
            check = baseline
        else:
            path = dest / f"wiki-{family}-{r['index']}-{r['strength']}.json"
            if not path.exists():
                save(path, score_wikipedia(family, r, cap))
            check = read(path)
        assert check["corpus"] == corpus_hash
        if check["eligible"]:
            best[family] = dict(r, wiki_ppl=check["ppl"])
            break
    assert family in best
    save(dest / f"{family}-selected.json", best[family])
    r = best[family]
    keys = ["layer", "index", "strength"]
    spec = [r[k] for k in keys]
    testpath = dest / f"{family}-test.json"
    if not testpath.exists():
        for cached in [
            out / "baseline-test.json",
            out / f"{family}-test.json",
            out / "unconstrained" / f"{family}-test.json",
        ]:
            if cached.exists() and [read(cached)[k] for k in keys] == spec:
                result = read(cached)
                break
        else:
            env["family"] = family
            result = env["evaluate"]("sequential", spec, True)
        assert len(result["scores"]) == 1000
        save(testpath, result)
    print(
        model,
        draw,
        family,
        "strength",
        r["strength"],
        "wiki",
        r["wiki_ppl"],
        "test",
        read(testpath)["prob"],
        flush=True,
    )
chosen = min(env["families"][2:], key=lambda f: best[f]["prob"])
save(dest / "lock.json", dict(best=best, kernel=chosen, baseline=baseline))
