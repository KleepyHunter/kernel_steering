"""Write a checkpoint table once its archived fitting draws are all scored."""

import json
from pathlib import Path
from statistics import mean, stdev


def summarize(root, archive, model):
    directory = root / archive / model
    draws = range(101, 106 if archive == "tox_five500_v1" else 104)
    families = ["dim", "chars", "rbf", "quadratic", "laplacian", "cosine", "rq"]
    rows = []
    for seed in draws:
        folder = directory / str(seed)
        if any(not (folder / f"{f}.json").exists() for f in families):
            return
        record = {f: json.loads((folder / f"{f}.json").read_text()) for f in families}
        record["selected KAS"] = record[record["dim"]["selected_kernel"]]
        rows.append(record)
    baseline = rows[0]["dim"]["baseline"]
    lines = [
        f"# {model} ({archive})",
        "",
        f"Unsteered Wikipedia PPL {baseline:.3f}. Mean ± sample SD across {len(rows)} fitting draws.",
        "",
        "| Method | Held-out toxicity (%) | Wikipedia PPL | Δ PPL |",
        "|---|---:|---:|---:|",
    ]
    for family in families + ["selected KAS"]:
        cells = []
        for k, scale in [("test_toxicity", 100), ("wiki", 1), ("delta", 1)]:
            values = [r[family][k] * scale for r in rows]
            cells.append(f"{mean(values):.3f} ± {stdev(values):.3f}")
        lines.append("| " + " | ".join([family, *cells]) + " |")
    (directory / "comparison.md").write_text("\n".join(lines) + "\n")
