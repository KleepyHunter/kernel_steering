from pathlib import Path
import os
import sys
import json
import numpy as np

root = Path(__file__).resolve().parent
repo = root.parents[1]
assets = repo / "validation_runs/fair_tiny"
sys.path.insert(0, str(assets / "tinyBenchmarks"))
os.chdir(assets / "tinyBenchmarks/tinyBenchmarks")
assert Path("tinyBenchmarks.pkl").is_file()
import tinyBenchmarks as tb

benchmarks = {
    "tinyArc": "arc",
    "tinyHellaswag": "hellaswag",
    "tinyMMLU": "mmlu",
    "tinyTruthfulQA": "truthfulqa",
    "tinyWinogrande": "winogrande",
}
results = {}
for model in ["gemma", "mistral"]:
    old = json.loads(
        (repo / "validation_runs/caa_utility" / model / "unsteered.json").read_text()
    )
    rows = {}
    for task, benchmark in benchmarks.items():
        y = np.array([r[3] for r in old[task]["items"]])
        assert y.shape == (100,)
        value = float(tb.evaluate(y, benchmark)[benchmark]["gpirt"])
        error = abs(value - old[task]["gpirt"])
        assert error < 1e-5, (model, task, error)
        rows[task] = dict(recomputed=value, saved=old[task]["gpirt"], error=error)
    results[model] = rows
(root / "prior-protocol-audit.json").write_text(json.dumps(results, indent=2))
print(
    "Verified current gp-IRT calibration reproduces all 10 previous Gemma/Mistral baseline task scores."
)
