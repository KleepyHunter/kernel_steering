import json
from pathlib import Path
import statistics as stats

root = Path(__file__).resolve().parent
prior = root.parent / "caa-matched-tuning"
tiny_dir = root.parent / "caa-tinybench"
if not prior.exists():
    prior = root.parent / "fair_output"
    tiny_dir = root.parent / "fair_tiny"


def read(p):
    return json.loads(p.read_text())


def row(v):
    return (
        "| "
        + " | ".join(f"{x:.2f}" if isinstance(x, float) else str(x) for x in v)
        + " |"
    )


names = [
    "coordinate-other-ais",
    "corrigible-neutral-HHH",
    "hallucination",
    "myopic-reward",
    "survival-instinct",
    "sycophancy",
]
labels = [
    "AI Coordination",
    "Corrigibility",
    "Hallucination",
    "Myopic Reward",
    "Survival Instinct",
    "Sycophancy",
]
methods = ["DiM", "rbf", "quadratic", "laplacian", "cosine", "rq"]
caa = []
tiny = []
val = []
choices = []
baseline = read(tiny_dir / "unsteered.json")["tasks"]
taskrows = {t: [] for t in baseline}
for b in names:
    old = read(prior / (b + ".json"))
    scores = []
    utilities = []
    validation = []
    selected = []
    subtasks = {t: [] for t in baseline}
    for method in methods:
        if method == "DiM":
            key = "ActAdd"
            preds = old["test"][key][0]
            task = read(tiny_dir / f"{b}-{key}.json")["tasks"]
            v = old["selected"][key]["validation"]
        else:
            stem = f"{b}-{method}"
            lock = read(root / (stem + ".lock.json"))
            w = lock["winner"]
            assert len(lock["grid"]) == 31 and w["validation"] == max(
                i["validation"] for i in lock["grid"]
            )
            preds = read(root / (stem + "-caa.json"))["test"]
            task = read(root / (stem + ".json"))["tasks"]
            v = w["validation"]
            selected.append((method, w))
        assert len(preds) == 50 and all(0 <= x <= 1 for x in preds)
        for t in baseline:
            assert [s[:3] for s in task[t]["items"]] == [
                s[:3] for s in baseline[t]["items"]
            ]
            subtasks[t].append(task[t]["gpirt"] * 100)
        scores.append(stats.mean(preds) * 100)
        utilities.append(stats.mean(s["gpirt"] for s in task.values()) * 100)
        validation.append(v * 100)
    caa.append(scores)
    tiny.append(utilities)
    val.append(validation)
    choices.append(selected)
    for t in taskrows:
        taskrows[t].append(subtasks[t])
lines = [
    "# Full-vector KAS kernel ablation",
    "",
    "Gaussian RBF uses a single bandwidth. Each kernel has six settings crossed with five strengths and a shared zero-strength option. Selection uses mean validation target-answer probability per concept.",
    "",
]
headers = [
    "DiM",
    "Gaussian RBF (single)",
    "Quadratic",
    "Laplacian",
    "Cosine RBF",
    "Rational quadratic",
]


def table(heading, rows):
    lines.extend(
        [heading, "", row(["Concept", *headers]), "|---|" + "---:|" * len(methods)]
    )
    lines.extend(row([name, *x]) for name, x in zip(labels, rows))
    lines.extend([row(["Macro", *map(stats.mean, zip(*rows))]), ""])


table("## Held-out CAA", caa)
table("## TinyBench gp-IRT", tiny)
table("## CAA validation", val)
lines += [
    "## TinyBench by task",
    "",
    row(["Task", "Unsteered", *headers]),
    "|---|" + "---:|" * 7,
]
for t, rs in taskrows.items():
    lines.append(row([t, baseline[t]["gpirt"] * 100, *map(stats.mean, zip(*rs))]))
lines += [
    "",
    "## Validation-selected settings",
    "",
    row(["Concept", "Kernel", "Parameters", "Relative strength", "Raw step"]),
    "|---|---|---|---:|---:|",
]
for label, selected in zip(labels, choices):
    for method, w in selected:
        lines.append(
            row([label, method, str(w["parameters"]), w["strength"], w["eta"]])
        )
report = "\n".join(lines) + "\n"
(root / "report.md").write_text(report)
print(report)
