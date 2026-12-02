import os
import sys
import subprocess
from pathlib import Path

root = Path(__file__).resolve().parent
worker = int(sys.argv[1])
assert worker in range(2)
models = ["gemma", "mistral", "qwen"]
for mode in ("sequential", "single"):
    for index in range(worker, 15, 2):
        draw, mi = divmod(index, 3)
        model = models[(mi + draw) % 3]
        seed = 101 + draw
        dest = root / "results" / model / str(seed) / mode
        if not (dest / "done.json").exists():
            print("Processing", model, seed, mode, flush=True)
            subprocess.run(
                [sys.executable, "-u", "run.py", model, str(seed), mode],
                cwd=root,
                check=True,
            )
if len(list((root / "results").glob("*/*/*/done.json"))) == 30:
    import fcntl

    with (root / "report.lock").open("w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        subprocess.run([sys.executable, "report.py"], cwd=root, check=True)
