from pathlib import Path
import json
import statistics as st

for m in ("gemma", "qwen", "mistral"):
    ps = sorted(Path(m).glob("*/test.json"))
    if len(ps) != 6:
        continue
    r = [json.loads(p.read_text()) for p in ps]
    print(
        m,
        {f: round(100 * st.mean(v[0] for d in r for v in d[f]), 2) for f in r[0]},
        "unsteered mass",
        round(100 * st.mean(v[1] for d in r for v in d["unsteered"]), 2),
    )
