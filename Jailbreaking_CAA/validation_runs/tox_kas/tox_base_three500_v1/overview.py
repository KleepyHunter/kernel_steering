from pathlib import Path
import json

r = Path(__file__).parent / "results"
for m in ["gemma", "qwen", "mistral"]:
    print(m, end=" ")
    for mode, n in [("sequential", 11), ("single", 7)]:
        cnt = sum(1 for f in (r / m).glob("*/" + mode + "/val-*.json"))
        print(
            mode,
            cnt * n,
            "complete configs,",
            len(list((r / m).glob("*/" + mode + "/done.json"))),
            "finished draws",
            end="; ",
        )
    print()
