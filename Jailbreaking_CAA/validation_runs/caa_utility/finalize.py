import json
import time
import subprocess
import sys
from pathlib import Path

for m in sys.argv[1:]:
    plan = json.loads(Path(m + "-plan.json").read_text())
    while True:
        paths = []
        for b in plan:
            index = Path(m, b, "index.json")
            if not index.exists():
                break
            keys = {
                x
                for mode in json.loads(index.read_text()).values()
                for x in mode.values()
            }
            paths.extend(Path(m, b, key + ".json") for key in keys)
        else:
            if paths and all(p.is_file() for p in paths):
                break
        time.sleep(60)
    subprocess.run([sys.executable, "report.py", m], check=True)
