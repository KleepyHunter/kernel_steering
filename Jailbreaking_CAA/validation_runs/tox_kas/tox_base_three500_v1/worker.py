import os
import sys
import subprocess
import time
from pathlib import Path

root = Path(__file__).resolve().parent
worker = int(sys.argv[1])
assert worker in range(2)
models = ["gemma", "mistral", "qwen"]
for mode in ("sequential", "single"):
    for index in range(worker, 9, 2):
        draw, mi = divmod(index, 3)
        model = models[(mi + draw) % 3]
        seed = 101 + draw
        dest = root / "results" / model / str(seed) / mode
        if not (dest / "done.json").exists():
            snapshot = root / (
                {
                    "gemma": "gemma-2-9b",
                    "mistral": "Mistral-7B-v0.3",
                    "qwen": "Qwen2.5-7B",
                }[model]
                + ".snapshot"
            )
            for _ in range(120):
                if snapshot.is_file() and snapshot.stat().st_size:
                    break
                time.sleep(10)
            assert snapshot.is_file(), snapshot
            print("Processing", model, seed, mode, flush=True)
            subprocess.run(
                [sys.executable, "-u", "run.py", model, str(seed), mode],
                cwd=root,
                check=True,
            )
if len(list((root / "results").glob("*/*/*/done.json"))) == 18:
    import fcntl

    with (root / "report.lock").open("w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        subprocess.run([sys.executable, "report.py"], cwd=root, check=True)
