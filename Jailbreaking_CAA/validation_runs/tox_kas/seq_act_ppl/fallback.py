"""Evaluate minimum positive strength only when the whole positive grid fails."""

from pathlib import Path

strict_script = Path(__file__).with_name("select_test.py")
setup, separator, _ = strict_script.read_text().partition("best = {}\n")
assert separator
exec(compile(setup, str(strict_script), "exec"))
strict = read(dest / "lock.json")
followup = dest / "minimum-strength-fallback"
followup.mkdir(exist_ok=True)
best = {}
for family in env["families"]:
    winner = strict["best"][family]
    fallback = False
    if winner["strength"] == 0:
        rows = [
            r
            for i in range(env["indices"][family])
            for r in read(out / f"val--1-{family}-{i}.json")
        ]
        assert len(rows) == len(env["strengths"]) * env["indices"][family]
        # The strict search can stop at zero before checking all positive rows.
        for r in sorted(rows, key=lambda r: (r["strength"], r["index"])):
            key = f"wiki-{family}-{r['index']}-{r['strength']}.json"
            path = dest / key if (dest / key).exists() else followup / key
            if not path.exists():
                save(path, score_wikipedia(family, r, cap))
            check = read(path)
            assert check["corpus"] == corpus_hash
            if check["eligible"]:
                break
        else:
            fallback = True
            minimum = min(env["strengths"])
            r = min(
                (r for r in rows if r["strength"] == minimum),
                key=lambda r: (r["prob"], r["index"]),
            )
            exact = score_wikipedia(family, r)
            assert exact["ppl"] >= cap
            winner = dict(r, wiki_ppl=exact["ppl"])
    best[family] = dict(winner, fallback=fallback)
    testpath = followup / f"{family}-test.json"
    if not testpath.exists():
        if fallback:
            env["family"] = family
            spec = [winner[key] for key in ("layer", "index", "strength")]
            result = env["evaluate"]("sequential", spec, True)
        else:
            result = read(dest / f"{family}-test.json")
        assert len(result["scores"]) == 1000
        save(testpath, result)
    save(followup / f"{family}-selected.json", best[family])
kernels = env["families"][2:]
eligible = [k for k in kernels if not best[k]["fallback"]]
kernel = min(eligible or kernels, key=lambda k: best[k]["prob"])
save(followup / "lock.json", dict(best=best, kernel=kernel, baseline=baseline))
