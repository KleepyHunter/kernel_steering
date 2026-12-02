"""Matched-strength primary-test control at the other arm's validation-selected strength."""

import sys
from pathlib import Path

size, model, cluster = sys.argv[1:4]
assert size in ("500", "full")
root = Path(__file__).resolve().parent
if size == "500":
    filename = root / "run.py"
    text = filename.read_text().split("grid=(.002", 1)[0]
    sys.argv = [str(filename), model, cluster]
    peer = root / "results" / model / str(5 - int(cluster))
else:
    filename = root / "full.py"
    text = filename.read_text().split("grid=(.002", 1)[0]
    sys.argv = [str(filename), model, cluster, "42", "cross"]
    peer = root / "full" / model / str(5 - int(cluster)) / "42"
exec(compile(text, str(filename), "exec"), globals())
h = load(peer / "selection.json")["strength"]
own = load(out / "selection.json")["strength"]
if own != h:
    candidate = (
        load(out / f"val-{h}.json") if h else load(archive / "baseline-val--1-0-0.json")
    )
    b = load(archive / "baseline-val--1-0-0.json")
    ok = (
        candidate["ppl"] <= 1.1 * b["ppl"]
        and candidate.get("words", 0) >= 0.8 * b["words"]
        and candidate.get("distinct", 0) >= 0.9 * b["distinct"]
    )
    if ok:
        evaluate(h, True)
    print("Cross setting", model, cluster_count, h, "eligible", ok, flush=True)
