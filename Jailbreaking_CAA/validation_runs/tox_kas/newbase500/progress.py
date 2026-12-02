import json
from pathlib import Path

for model in ["qwen", "gemma"]:
    d = Path("results") / model
    statuses = []
    for m in ["dim", "rbf", "cosine", "quadratic", "rq", "laplacian"]:
        f = d / m
        c = f / "completed.json"
        if c.exists():
            r = json.loads(c.read_text())
            statuses.append(f"{m}={100*r['prob']:.2f}%")
        elif f.exists():
            statuses.append(f"{m} val={len(list(f.glob('sequential-val*')))}")
    baseline = d / "dim" / "baseline-test--1-0-0.json"
    if baseline.exists():
        statuses.insert(
            0, f"unsteered={100*json.loads(baseline.read_text())['prob']:.2f}%"
        )
    print(model, ", ".join(statuses))
