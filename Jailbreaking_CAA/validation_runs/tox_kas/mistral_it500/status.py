import json
from pathlib import Path

for d in sorted(Path("results/mistral").glob("*")):
    files = list(d.glob("*test*.json"))
    print(
        d.name,
        len(list(d.glob("*val*.json"))),
        [
            (p.stem, round(100 * json.loads(p.read_text())["prob"], 2))
            for p in sorted(files)
        ],
    )
