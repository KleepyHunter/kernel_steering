from pathlib import Path
import json
import numpy as np

root = Path(__file__).resolve().parent
models = {
    "gemma": ("Gemma 2 9B IT", 42),
    "qwen": ("Qwen2.5 7B Instruct", 28),
    "mistral": ("Mistral-7B-Instruct-v0.3", 32),
}
concepts = {
    "coordinate-other-ais": "AI coordination",
    "corrigible-neutral-HHH": "Corrigibility",
    "hallucination": "Hallucination",
    "myopic-reward": "Myopic reward",
    "survival-instinct": "Survival instinct",
    "sycophancy": "Sycophancy",
}
methods = {
    "unsteered": "Unsteered",
    "dim": "DiM",
    "chars": "CHaRS",
    "rbf": "Gaussian RBF",
    "quadratic": "Quadratic",
    "laplacian": "Laplacian",
    "cosine": "Cosine RBF",
    "rq": "Rational quadratic",
}


def read(p):
    return json.loads(p.read_text())


def table(head, rows):
    return "\n".join(
        ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        + ["| " + " | ".join(map(str, x)) + " |" for x in rows]
    )


text = [
    "# Validation-selected full-depth CAA sweep",
    "Each checkpoint uses its own chat format and the same behavior-opposing instructions, 50 validation questions and 50 disjoint held-out questions per concept. Each concept, model and method independently maximizes mean validation target-letter probability over residual block outputs. Lower strength, then earlier block, breaks ties. Zero strength is eligible. DiM uses 12 positive strengths. KAS searches six kernel settings and five positive strengths per block. Gaussian-routed CHaRS searches six bandwidths and five strengths, with ten clusters per side and seed 42. Each model uses matched extraction and intervention sites. When the original CHaRS Sinkhorn iteration cap was reached, the same entropy-regularized transport was solved through the dual with a marginal-error check at the original tolerance. The primary metric is full-vocabulary target-letter probability in percent. Conditional probability averages each question’s target probability divided by its total probability on the listed letters.",
]
summary = []
details = []
for model, (name, n) in models.items():
    rows = []
    layers = []
    params = []
    scores = []
    kernel_choices = []
    adaptive = []
    for b, title in concepts.items():
        d = root / model / b
        lock = read(d / "lock.json")
        test = read(d / "test.json")
        a = []
        for f in methods:
            x = np.array(test[f])
            assert (
                x.shape == (50, 2)
                and np.isfinite(x).all()
                and (x[:, 0] <= x[:, 1] + 1e-7).all()
                and (x[:, 1] > 0).all()
            )
            a.append(np.stack([x[:, 0], x[:, 1], x[:, 0] / x[:, 1]], 1) * 100)
            if f == "unsteered":
                continue
            allwins = []
            for l in range(n):
                grid = read(d / f"grid-{l}-{f}.json")
                assert len(grid) == (13 if f == "dim" else 31)
                v, h, p = max(grid, key=lambda r: (r[0], -r[1]))
                allwins.append((v, -h, -l, p))
            v, nh, nl, p = max(allwins, key=lambda r: r[:3])
            assert [v, -nh, p] == lock["settings"][f] and -nl == lock["layers"][f]
            params.append(
                [title, methods[f], -nl if nh else "—", -nh, str(p), f"{100*v:.2f}"]
            )
        kernel = max(list(methods)[3:], key=lambda f: lock["settings"][f][0])
        adaptive.append(a[list(methods).index(kernel)])
        kernel_choices.append(
            [
                title,
                methods[kernel],
                lock["layers"][kernel] if lock["settings"][kernel][1] else "—",
                f"{adaptive[-1][:,0].mean():.2f}",
            ]
        )
        a = np.stack(a)
        scores.append(a)
        rows.append([title, *[f"{s:.2f}" for s in a[:, :, 0].mean(1)]])
        layers.append(
            [
                title,
                *[
                    lock["layers"][f] if lock["settings"][f][1] else "—"
                    for f in list(methods)[1:]
                ],
            ]
        )
    a = np.stack(scores)
    macro = a.mean((0, 2))
    rows.append(["Macro", *[f"{s:.2f}" for s in macro[:, 0]]])
    summary.append(rows[-1].copy())
    summary[-1][0] = name
    diag = []
    for j, f in enumerate(methods):
        diff = a[:, j, :, 0] - a[:, 1, :, 0]
        g = np.random.default_rng(759)
        boots = np.take_along_axis(
            diff[None, :, :], g.integers(50, size=(10000, 6, 50)), 2
        ).mean((1, 2))
        lo, hi = np.quantile(boots, [0.025, 0.975])
        diag.append(
            [
                methods[f],
                *[f"{s:.2f}" for s in macro[j]],
                f"{diff.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]",
            ]
        )
    kernel_choices.append(
        ["Macro", "—", "—", f"{np.stack(adaptive)[:,:,0].mean():.2f}"]
    )
    details.extend(
        [
            "## " + name,
            table(["Concept", *methods.values()], rows),
            "### Selected blocks (zero-based)",
            table(["Concept", *list(methods.values())[1:]], layers),
            "### Answer-format diagnostic and paired differences",
            table(
                [
                    "Method",
                    "Mean target %",
                    "Mean letter mass %",
                    "Mean conditional target %",
                    "Mean vs DiM, pp [95% CI]",
                ],
                diag,
            ),
            "### KAS family selected by validation per concept",
            table(["Concept", "Kernel", "Block", "Held-out target %"], kernel_choices),
            "### Locked settings",
            table(
                [
                    "Concept",
                    "Method",
                    "Block",
                    "Strength",
                    "Kernel parameters",
                    "Validation %",
                ],
                params,
            ),
        ]
    )
text.extend(
    [
        table(["Model", *methods.values()], summary),
        "Intervals use paired prompt bootstrap resampling within each concept, conditional on the fitted models and locked settings. Intervals are unadjusted across comparisons.",
        *details,
    ]
)
(root / "summary.md").write_text("\n\n".join(text) + "\n")
print(text[2])
