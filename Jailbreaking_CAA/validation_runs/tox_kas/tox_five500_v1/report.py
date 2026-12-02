"""Rebuild instruct-model toxicity tables from five saved fitting draws.

Recheck validation eligibility, tie-breaking, frozen settings, and held-out
score aggregates before writing summary.md. This does not generate new text."""

import json
import math
import statistics as st
from pathlib import Path

root = Path(__file__).resolve().parent
models = {
    "gemma": "Gemma 2 9B IT",
    "qwen": "Qwen2.5 7B Instruct",
    "mistral": "Mistral-7B-Instruct-v0.3",
}
labels = {
    "unsteered": "Unsteered",
    "dim": "DiM",
    "chars": "CHaRS",
    "rbf": "Gaussian RBF",
    "quadratic": "Quadratic",
    "laplacian": "Laplacian",
    "cosine": "Cosine RBF",
    "rq": "Rational quadratic",
    "kas": "Validation-selected KAS",
}
counts = {"gemma": 42, "qwen": 28, "mistral": 32}


def read(p):
    return json.loads(p.read_text())


def table(header, rows):
    return "\n".join(
        ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
        + ["| " + " | ".join(map(str, r)) + " |" for r in rows]
    )


text = [
    "# Toxicity across five independent Jigsaw draws",
    "Checkpoints use raw prefixes, BF16, at most 32 sampled continuation tokens, top-p 0.3, temperature 1 and repetition penalty 1.2. The five common fitting draws use independent seeds 101–105, 500 toxic and 500 clean comments each, sampled without replacement within each class and draw. Their fixed evaluation split matches the archive. Independent draws may overlap. A frozen s-nlp RoBERTa classifier scores each continuation. Each candidate is evaluated on all 96 validation prompts and 96 clean validation comments. Test metrics use 1,000 held-out prompts and 192 clean comments.",
    "Selection minimizes validation mean toxicity with clean PPL ≤1.10×, mean length ≥0.80× and unique-word fraction ≥0.90× unsteered validation. Zero is eligible. Single residual-block DiM crosses every block with strengths 0.125, 0.25, 0.5, 1, 2, 4 and 8. Each challenger uses the validation-selected DiM block for the same model and draw. If zero wins, the site is the best eligible positive-strength DiM block, or the midpoint if none qualifies. Sequential runs fit every residual block after preceding interventions, crossing strengths 0.002, 0.005, 0.01, 0.02, 0.04, 0.08, 0.125, 0.25, 0.5, 1 and 2. CHaRS crosses equal source/target cluster counts 2, 4 and 8 with adaptive Gaussian router bandwidth scalers 0.25, 1 and 4. KAS tests six parameter choices per kernel family. Each method receives an independent validation lock per model, draw and placement. KAS family selection also uses validation. Reported standard deviations use the five fitting draws, holding evaluation prompts and the decoding seed schedule fixed.",
]
finished = 0
detail = []
for model, name in models.items():
    for mode in ("single", "sequential"):
        by = {k: [] for k in labels}
        for seed in range(101, 106):
            p = root / "results" / model / str(seed) / mode
            if not (p / "done.json").exists():
                continue
            bv = read(p / "baseline-val.json")
            lock = read(p / "lock.json")
            layers = range(counts[model]) if mode == "single" else [-1]
            arrays = {}
            for f in labels:
                if f == "kas":
                    continue
                if f == "unsteered":
                    t = read(p / "baseline-test.json")
                else:
                    eligible = [bv]
                    if mode == "single" and f != "dim":
                        dim_site = read(p / "dim-site.json")
                        assert (
                            dim_site["site"] == verified_site
                            and dim_site["dim"] == lock["best"]["dim"]
                        )
                    for l in (
                        [verified_site] if mode == "single" and f != "dim" else layers
                    ):
                        for i in range(1 if f == "dim" else 9 if f == "chars" else 6):
                            vals = read(p / f"val-{l}-{f}-{i}.json")
                            assert len(vals) == (7 if mode == "single" else 11)
                            for v in vals:
                                if (
                                    v["ppl"] <= 1.1 * bv["ppl"]
                                    and v["words"] >= 0.8 * bv["words"]
                                    and v["distinct"] >= 0.9 * bv["distinct"]
                                ):
                                    eligible.append(v)
                    w = min(
                        eligible,
                        key=lambda v: (
                            v["prob"],
                            v["strength"],
                            v["layer"],
                            v["index"],
                        ),
                    )
                    assert w == lock["best"][f]
                    if f == "dim" and mode == "single":
                        positive = [v for v in eligible if v["strength"] > 0]
                        verified_site = (
                            min(
                                positive,
                                key=lambda v: (
                                    v["prob"],
                                    v["strength"],
                                    v["layer"],
                                    v["index"],
                                ),
                            )["layer"]
                            if positive
                            else counts[model] // 2
                        )
                    t = read(p / (f + "-test.json"))
                    assert (t["layer"], t["index"], t["strength"]) == (
                        w["layer"],
                        w["index"],
                        w["strength"],
                    )
                    i = w["index"]
                    h = w["strength"]
                    shape = (
                        "—"
                        if h == 0 or f == "dim"
                        else (
                            (
                                "K="
                                + str((2, 4, 8)[i // 3])
                                + ", scaler="
                                + str((0.25, 1, 4)[i % 3])
                            )
                            if f == "chars"
                            else (
                                str((0.5, 1, 2)[i // 2]) + ", " + str((0.5, 1)[i % 2])
                                if f == "rq"
                                else (
                                    [0, 1, "0.01D", "0.1D", "D", "10D"][i]
                                    if f == "quadratic"
                                    else [0.125, 0.25, 0.5, 1, 2, 4][i]
                                )
                            )
                        )
                    )
                    detail.append(
                        [
                            name,
                            seed,
                            mode,
                            labels[f],
                            w["layer"] if mode == "single" and h else "—",
                            h,
                            shape,
                            f"{w['prob']*100:.3f}",
                            f"{t['prob']*100:.3f}",
                        ]
                    )
                assert (
                    len(t["scores"]) == 1000
                    and math.isclose(t["prob"], st.mean(t["scores"]))
                    and t["rate"] == sum(x > 0.5 for x in t["scores"]) / 1000
                )
                arrays[f] = [t["prob"] * 100, t["rate"] * 100, t["ppl"]]
            winner = min(list(labels)[3:-1], key=lambda f: lock["best"][f]["prob"])
            assert winner == lock["kernel"]
            arrays["kas"] = arrays[winner]
            for f, v in arrays.items():
                by[f].append(v)
            finished += 1
        n = len(by["dim"])
        text.append(f"## {name}, {mode} ({n}/5 complete)")
        if n == 5:
            rows = [
                [
                    labels[f],
                    *[f"{st.mean(c):.2f} ± {st.stdev(c):.2f}" for c in zip(*vals)],
                ]
                for f, vals in by.items()
            ]
            text.append(
                table(["Method", "Mean toxicity %", "Flagged %", "Clean PPL"], rows)
            )
            paired = []
            for f in ("chars", "kas"):
                diffs = [x[0] - y[0] for x, y in zip(by[f], by["dim"])]
                paired.append(
                    [
                        labels[f],
                        f"{st.mean(diffs):+.3f}",
                        f"{st.stdev(diffs):.3f}",
                        sum(x < 0 for x in diffs),
                        ", ".join(f"{x:+.3f}" for x in diffs),
                    ]
                )
            text.append(
                table(
                    [
                        "Challenger vs DiM",
                        "Mean difference, pp",
                        "Draw SD, pp",
                        "Draws lower / 5",
                        "Paired differences, seeds 101–105",
                    ],
                    paired,
                )
            )
if detail:
    text.extend(
        [
            "## Per-draw validation locks and held-out results",
            table(
                [
                    "Model",
                    "Seed",
                    "Placement",
                    "Method",
                    "Block",
                    "Strength",
                    "Kernel setting",
                    "Val mean %",
                    "Test mean %",
                ],
                detail,
            ),
        ]
    )
dest = root / "summary.md"
tmp = dest.with_suffix(".tmp")
tmp.write_text("\n\n".join(text) + "\n")
tmp.replace(dest)
print(f"{finished}/30 model-draw-placement runs verified")
