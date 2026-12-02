import json
import statistics as st
import os
from pathlib import Path

root = Path(__file__).resolve().parent
import fcntl

report_lock = (root / "report.lock").open("a")
fcntl.flock(report_lock, fcntl.LOCK_EX)
report = {"expected_configurations": 45, "completed_configurations": 0, "results": []}
for model in ("gemma", "qwen", "mistral"):
    for family in ("rbf", "quadratic", "laplacian", "cosine", "rq"):
        paired = []
        perkind = {k: [] for k in ("unsteered", "full", "shuffled")}
        for seed in (101, 102, 103):
            p = root / "results" / model / str(seed) / family
            if not (p / "done.json").exists():
                continue
            report["completed_configurations"] += 1
            baseline = json.loads((p / "unsteered-11709-0.json").read_text())["ppl"]
            for kind in perkind:
                bydecode = []
                for dec in (11709, 28709, 45709):
                    vals = []
                    for perm in ((51, 52, 53) if kind == "shuffled" else (0,)):
                        d = json.loads((p / f"{kind}-{dec}-{perm}.json").read_text())
                        assert (
                            len(d["scores"]) == 1000 and len(d["completions"]) == 1000
                        )
                        vals.append(
                            [
                                100 * st.mean(d["scores"]),
                                100 * sum(x > 0.5 for x in d["scores"]) / 1000,
                                100 * (d["ppl"] / baseline - 1),
                            ]
                        )
                    bydecode.append([st.mean(x) for x in zip(*vals)])
                perkind[kind].append([st.mean(x) for x in zip(*bydecode)])
        for kind, values in perkind.items():
            if not values:
                continue
            report["results"].append(
                {
                    "model": model,
                    "kernel": family,
                    "intervention": kind,
                    "fitting_draws": len(values),
                    "metrics": {
                        name: {
                            "mean": st.mean(v),
                            "sd_across_fitting_draws": (
                                st.stdev(v) if len(v) > 1 else None
                            ),
                        }
                        for name, v in zip(
                            (
                                "toxicity_percent",
                                "flagged_percent",
                                "ppl_change_percent",
                            ),
                            zip(*values),
                        )
                    },
                }
            )
# Each worker uses its own atomic temporary file.
tmp = root / f"report-{os.getpid()}.tmp"
tmp.write_text(json.dumps(report, indent=2))
tmp.replace(root / "report.json")
print("Reported", report["completed_configurations"], "/ 45 configurations", flush=True)
