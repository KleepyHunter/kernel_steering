"""Confirm K=4 at Qwen K=1's already selected strength alongside the tuned comparison."""

from pathlib import Path
import sys

root = Path(__file__).resolve().parent
model, k, seed = sys.argv[1:4]
assert model == "qwen" and k == "4" and int(seed) in (10, 20, 30, 40, 50, 60)
runner = root / "full.py"
sys.argv = [str(runner), model, k, seed, "matched"]
exec(
    compile(runner.read_text().split("grid=(.002", 1)[0], str(runner), "exec"),
    globals(),
)
h = load(out.parent.parent / "1" / "42" / "selection.json")["strength"]
c = load(out.parent / "42" / f"val-{h}.json")
b = load(archive / "baseline-val--1-0-0.json")
assert (
    c["ppl"] <= 1.1 * b["ppl"]
    and c["words"] >= 0.8 * b["words"]
    and c["distinct"] >= 0.9 * b["distinct"]
)
assert load(out / "split-matched.json") == load(out / "split-confirm.json")
evaluate(h, True)
print("Matched Qwen", seed, h, flush=True)
