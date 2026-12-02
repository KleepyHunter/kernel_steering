"""Measure Wikipedia PPL at the archived sequential validation winners."""

from pathlib import Path

source = Path(__file__).with_name("select_test.py")
setup, split, _ = source.read_text().partition("cap = baseline['ppl'] + 1.")
assert split
exec(compile(setup, str(source), "exec"))
reported = study / "reported" / original.parent.name / model / draw
reported.mkdir(parents=True, exist_ok=True)
locked = read(out / "lock.json")
for family, row in locked["best"].items():
    path = reported / f"{family}.json"
    if path.exists():
        continue
    old = read(out / f"{family}-test.json")
    for key in ("layer", "index", "strength"):
        assert old[key] == row[key]
    cache = dest / f"wiki-{family}-{row['index']}-{row['strength']}.json"
    result = baseline if row["strength"] == 0 else read(cache) if cache.exists() else {}
    if (
        result.get("ppl") is None
        or result.get("corpus") != corpus_hash
        or result.get("scored") != len(usable)
    ):
        result = score_wikipedia(family, row)
    save(
        path,
        dict(
            wiki=result["ppl"],
            baseline=baseline["ppl"],
            delta=result["ppl"] - baseline["ppl"],
            strength=row["strength"],
            index=row["index"],
            test_toxicity=old["prob"],
            selected_kernel=locked["kernel"],
            scored=result["scored"],
            corpus=corpus_hash,
        ),
    )
    print(model, draw, family, read(path), flush=True)
from runpy import run_path

summary = run_path(str(study / "summarize_reported.py"))
summary["summarize"](study / "reported", original.parent.name, model)
