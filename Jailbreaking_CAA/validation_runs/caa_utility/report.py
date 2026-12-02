"""Summarize completed configurations without combining unmatched benchmark examples."""

from pathlib import Path
from statistics import mean
import json
import random
import sys

root = Path(__file__).resolve().parent
read = lambda path: json.loads(path.read_text())
tasks = ["tinyArc", "tinyHellaswag", "tinyMMLU", "tinyTruthfulQA", "tinyWinogrande"]
names = {
    "dim": "DiM",
    "chars": "Tuned CHaRS",
    "rbf": "Gaussian RBF",
    "quadratic": "Quadratic",
    "laplacian": "Laplacian",
    "cosine": "Cosine RBF",
    "rq": "Rational quadratic",
    "selected": "Validation-selected KAS",
    "unsteered": "Unsteered",
}


def table(head, rows):
    return "\n".join(
        ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        + [
            "| "
            + " | ".join(f"{v:.2f}" if isinstance(v, float) else str(v) for v in row)
            + " |"
            for row in rows
        ]
    )


for model in sys.argv[1:] or ["gemma", "mistral"]:
    base = read(root / model / "unsteered.json")
    plan = read(root / (model + "-plan.json"))
    previous = root.parent / "Full-depth" / model
    if not previous.is_dir():
        previous = root.parent / "caa_full_depth_v1" / model

    def summarize(behaviors, mode, methods):
        rows = []
        for method in methods:
            caa = []
            scores = [[] for _ in tasks]
            differences = [[] for _ in tasks]
            for b in behaviors:
                if method == "unsteered":
                    target = read(previous / b / "test.json")["unsteered"]
                    result = base
                else:
                    key = read(root / model / b / "index.json")[mode][method]
                    target = read(root / model / b / (key + "-caa.json"))
                    result = read(root / model / b / (key + ".json"))
                assert len(target) == 50
                caa.append(mean(x[0] for x in target) * 100)
                for i, task in enumerate(tasks):
                    p = result[task]["items"]
                    q = base[task]["items"]
                    assert len(p) == 100 and [v[:3] for v in p] == [v[:3] for v in q]
                    scores[i].append(result[task]["gpirt"] * 100)
                    differences[i].append([(v[3] - w[3]) * 100 for v, w in zip(p, q)])
            util = [mean(c) for c in scores]
            delta = mean(util) - mean(base[t]["gpirt"] * 100 for t in tasks)
            # Same item resampling across concepts; this interval targets raw item accuracy.
            diffs = [[mean(xs) for xs in zip(*arr)] for arr in differences]
            rng = random.Random(816)
            boot = sorted(
                sum(sum(rng.choices(arr, k=100)) for arr in diffs) / 500
                for _ in range(2000)
            )
            rows.append(
                [
                    names[method],
                    mean(caa),
                    *util,
                    mean(util),
                    delta,
                    f"{mean(map(mean,diffs)):+.2f} [{boot[49]:+.2f}, {boot[1949]:+.2f}]",
                ]
            )
        return table(
            [
                "Method",
                "CAA",
                "ARC",
                "HellaSwag",
                "MMLU",
                "TruthfulQA",
                "WinoGrande",
                "Avg utility",
                "Δ gp-IRT",
                "Δ raw [95% CI]",
            ],
            rows,
        )

    output = [
        "# CAA and general utility on " + model,
        "TinyBenchmarks scores are gp-IRT estimates in percent. Utility differences use the same unsteered checkpoint. The final column uses raw anchor-item scores and a paired bootstrap stratified by task, sharing resampled items across concepts. Its interval is for the raw difference.",
    ]
    for mode, methods in [
        ("locked", list(names)[:-1]),
        ("matched", ["dim", "chars", "selected"]),
    ]:
        methods = ["unsteered", *methods]
        output += ["## " + mode + " settings", summarize(plan, mode, methods)]
        for b in plan:
            output += ["### " + b, summarize([b], mode, methods)]
    rows = []
    for b, s in plan.items():
        rows.append(
            [
                b,
                s["target"] * 100,
                *[s["matched"][f]["score"] * 100 for f in ["dim", "chars", "selected"]],
            ]
        )
    output += [
        "## Validation effect matching",
        table(["Concept", "Target", "DiM", "Tuned CHaRS", "KAS"], rows),
    ]
    (root / (model + "-results.md")).write_text("\n\n".join(output) + "\n")
