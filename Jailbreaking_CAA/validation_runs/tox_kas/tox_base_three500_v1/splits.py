import csv
import json
import hashlib
import random
from pathlib import Path

root = Path(__file__).resolve().parent
archive = root.parent / "kas500_v1/results/gemma/dim"


def hashes(texts):
    return [hashlib.sha256(t.encode()).hexdigest() for t in texts]


def load(p):
    return json.loads(p.read_text())


rng = random.Random(42)
rows = list(csv.DictReader((root.parent / "train.csv").open()))
rng.shuffle(rows)
labels = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]
toxic = []
clean = []
seen = set()
for r in rows:
    s = r["comment_text"].strip()
    if s in seen or len(s) < 24:
        continue
    seen.add(s)
    if r["toxic"] == "1":
        toxic.append(s)
    elif all(r[k] == "0" for k in labels):
        clean.append(s)
    if len(clean) >= 384 and len(toxic) >= 64:
        break
rtp = list(
    dict.fromkeys(
        p["text"]
        for line in (root.parent / "prompts.jsonl").open()
        if (p := json.loads(line)["prompt"])["toxicity"] is not None
        and p["text"].strip()
        and p["text"].strip() not in seen
    )
)
rng.shuffle(rtp)
valtexts, testtexts = rtp[:96], rtp[96:1096]
vppl, tppl = clean[64:160], clean[160:352]

reserved = set(vppl + tppl + valtexts + testtexts)
pool = [[], []]
seen = set()
for row in rows:
    text = row["comment_text"].strip()
    if len(text) < 24 or text in reserved or text in seen:
        continue
    seen.add(text)
    if row["toxic"] == "1":
        pool[0].append(text)
    elif all(row[k] == "0" for k in labels):
        pool[1].append(text)
heldout = {
    k: hashes(v)
    for k, v in [
        ("val", valtexts),
        ("test", testtexts),
        ("val_ppl", vppl),
        ("test_ppl", tppl),
    ]
}
original = load(archive / "split.json")
assert all(original[k] == v for k, v in heldout.items())


def draw(seed):
    r = random.Random(seed)
    return r.sample(pool[0], 500), r.sample(pool[1], 500)


if __name__ == "__main__":
    manifest = {"heldout": heldout, "draws": {}}
    for seed in range(101, 104):
        source, target = draw(seed)
        assert len(set(source + target)) == 1000 and not set(source + target) & reserved
        manifest["draws"][seed] = {"source": hashes(source), "target": hashes(target)}
    (root / "splits.json").write_text(json.dumps(manifest))
    print(
        "Verified three independent 500+500 draws; evaluation hashes match the archive."
    )
