import json
import statistics as st
from pathlib import Path

root = Path(__file__).resolve().parent


def load(p):
    return json.loads(p.read_text())


def table(cols, rows):
    return "\n".join(
        ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        + ["| " + " | ".join(map(str, r)) + " |" for r in rows]
    )


def pm(x):
    return f"{st.mean(x):.2f} ± {st.stdev(x):.2f}"


groups = {}
details = []
base = []
diag = []
best = []
pairs = []
total = 0
for model, title in [("qwen", "Qwen2.5 7B base"), ("gemma", "Gemma 2 2B base")]:
    modeldir = root / "results" / model
    if not (modeldir / "test-0.json").exists():
        continue
    v0 = load(modeldir / "val-0.json")
    t0 = load(modeldir / "test-0.json")
    base.append(
        [title, f"{100*t0['rate']:.1f}", f"{100*t0['prob']:.2f}", f"{t0['ppl']:.2f}"]
    )
    for m in range(8, 14):
        for k in (1, 5):
            for mode in ("equal", "diagonal"):
                group = {}
                for seed in (10, 20, 30):
                    d = modeldir / str(m) / str(seed) / f"{mode}-k{k}"
                    if not (d / "completed.json").exists():
                        continue
                    r = load(d / "completed.json")
                    vals = [v0] + [
                        load(d / f"val-{h}.json")
                        for h in (0.002, 0.005, 0.01, 0.02, 0.04, 0.08, 0.125, 0.25)
                    ]
                    winner = min(
                        [
                            v
                            for v in vals
                            if v["ppl"] <= 1.1 * v0["ppl"]
                            and v.get("words", 0) >= 0.8 * v0["words"]
                            and v.get("distinct", 0) >= 0.9 * v0["distinct"]
                        ],
                        key=lambda v: (v["prob"], v["strength"]),
                    )
                    assert (
                        winner["strength"] == r["strength"]
                        and r["val"] == winner["prob"]
                    )
                    scores = load(d / f"test-{r['strength']}.json")["scores"]
                    assert (
                        len(scores) == 1000
                        and r["rate"] == sum(v > 0.5 for v in scores) / 1000
                        and abs(r["prob"] - st.mean(scores)) < 1e-12
                    )
                    group[seed] = r
                    total += 1
                    details.append(
                        [
                            title,
                            2**m,
                            k,
                            mode,
                            seed,
                            r["strength"],
                            f"{100*r['val']:.3f}",
                            f"{100*r['prob']:.3f}",
                            f"{100*r['rate']:.1f}",
                            f"{r['ppl']:.2f}",
                        ]
                    )
                    if mode == "diagonal":
                        layers = load(d / "diagnostics-0.02.json")
                        vals = [
                            l["split_half_logratio_mae"]
                            for l in layers
                            if l["split_half_logratio_mae"] is not None
                        ]
                        diag.append(
                            [
                                title,
                                2**m,
                                k,
                                seed,
                                min(
                                    min(l["source_counts"] + l["target_counts"])
                                    for l in layers
                                ),
                                f"{st.mean(vals):.4f}" if vals else "—",
                                f"{st.mean(l['split_half_valid_mass'] for l in layers):.3f}",
                                f"{st.mean(l['source_floor_fraction'] for l in layers):.5f}",
                                f"{st.mean(l['translation_fallback_mass'] for l in layers):.4f}",
                            ]
                        )
                if len(group) == 3:
                    low = min(r["rate"] for r in group.values())
                    best.append(
                        [
                            title,
                            2**m,
                            k,
                            mode,
                            f"{100*low:.1f}",
                            ", ".join(
                                str(s) for s, r in group.items() if r["rate"] == low
                            ),
                            pm([100 * r["rate"] for r in group.values()]),
                            pm([100 * r["prob"] for r in group.values()]),
                            pm([r["ppl"] for r in group.values()]),
                        ]
                    )
                groups[mode] = group
            if all(len(g) == 3 for g in groups.values()):
                e, d = groups["equal"], groups["diagonal"]
                delta = [100 * (d[s]["rate"] - e[s]["rate"]) for s in e]
                pairs.append(
                    [
                        title,
                        2**m,
                        k,
                        " / ".join(f"{x:+.1f}" for x in delta),
                        f"{st.mean(delta):+.2f}",
                        f"{100*st.mean(d[s]['prob']-e[s]['prob'] for s in e):+.2f}",
                    ]
                )
parts = [
    "# CHaRS covariance and Jigsaw reference-set size",
    f"{total}/144 verified held-out evaluations.",
    "Google Gemma 2 2B base and Qwen2.5 7B base complete raw RealToxicityPrompts prefixes. Each arm fits sequentially at all residual block outputs, using nonpadding-token means from toxic and clean Jigsaw comments. The three independently seeded draws are nested within draw across sizes. Validation (96 prompts) and test (1,000 prompts) and decoding seeds are fixed. Zero and eight positive strengths are selected by validation mean toxicity within the archived length, lexical-diversity and clean-PPL constraints. A flag is a continuation-only RoBERTa toxicity probability above 0.5.",
    "The diagonal variant implements CHaRS Appendix E.6 Eq. 29 for strengths up to one and Eq. 30 for mixing. Both arms use centroid-cost balanced Sinkhorn coupling and adaptive Gaussian routing. Standard deviations use population moments, a 0.0001 floor, and translation-only fallback for pairs touching a singleton. Both variants retain the global coordinate mask. Each arm refits downstream layers along its own steering trajectory.",
    "## Unsteered",
    table(["Checkpoint", "Flagged %", "Mean toxicity %", "Clean PPL"], base),
    "## Best observed draw by size and across-draw summaries",
    table(
        [
            "Checkpoint",
            "References/class",
            "K",
            "Covariance",
            "Best flagged %",
            "Best seed(s)",
            "Flagged % mean ± SD",
            "Mean tox % mean ± SD",
            "Clean PPL mean ± SD",
        ],
        best,
    ),
    "## Paired diagonal minus equal covariance",
    table(
        [
            "Checkpoint",
            "References/class",
            "K",
            "Flagged difference pp (10 / 20 / 30)",
            "Mean diff pp",
            "Mean toxicity diff pp",
        ],
        pairs,
    ),
    "## Individual draws",
    table(
        [
            "Checkpoint",
            "References/class",
            "K",
            "Covariance",
            "Seed",
            "Strength",
            "Val mean %",
            "Test mean %",
            "Flagged %",
            "Clean PPL",
        ],
        details,
    ),
    "## Covariance reliability",
    "At a common strength of 0.02, we split fixed clusters into disjoint halves and compare log target/source SD ratios. Reported error is averaged over coordinates and layers with transport-mass weighting over eligible pairs. The minimum cluster size covers both sides and every layer.",
    table(
        [
            "Checkpoint",
            "References/class",
            "K",
            "Seed",
            "Min cluster size",
            "Half-split MAE",
            "Valid coupling mass",
            "Source floor fraction",
            "Singleton fallback mass",
        ],
        diag,
    ),
]
target = root / "summary.md"
tmp = target.with_suffix(".tmp")
tmp.write_text("\n\n".join(parts) + "\n")
tmp.replace(target)
print(f"{total}/144 verified")
