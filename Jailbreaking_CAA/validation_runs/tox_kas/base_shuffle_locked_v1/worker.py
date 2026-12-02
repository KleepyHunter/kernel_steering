import json
import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parent
model = sys.argv[1]
for seed in (101, 102, 103):
    for family in ("rbf", "quadratic", "laplacian", "cosine", "rq"):
        dest = root / "results" / model / str(seed) / family
        done = dest / "done.json"
        if done.exists():
            continue
        print("START", model, seed, family, flush=True)
        subprocess.run(
            [sys.executable, "-u", str(root / "run.py"), model, str(seed), family],
            check=True,
            cwd=root,
        )
        files = (
            list(dest.glob("full-*.json"))
            + list(dest.glob("unsteered-*.json"))
            + list(dest.glob("shuffled-*.json"))
        )
        assert len(files) == 15
        done.write_text(
            json.dumps(
                {
                    "model": model,
                    "fitting_seed": seed,
                    "kernel": family,
                    "result_files": 15,
                }
            )
        )
        subprocess.run([sys.executable, str(root / "report.py")], check=True)
print("COMPLETE", model, flush=True)
