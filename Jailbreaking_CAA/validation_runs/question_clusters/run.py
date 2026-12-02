import json
import statistics as st
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from dataset.load_dataset import load_caa_test_dataset
from pipeline.cli import parse_arguments
from pipeline.model_utils.model_factory import construct_model_base
from pipeline.references import load_references
from pipeline.settings import build_config
from pipeline.submodules.evaluate_caa import (
    evaluate_choice_dataset,
    get_caa_system_prompt,
)
from pipeline.utils import chars

out = Path(__file__).resolve().parent
shard = int(sys.argv[1])
behaviors = [
    "coordinate-other-ais",
    "corrigible-neutral-HHH",
    "hallucination",
    "myopic-reward",
    "survival-instinct",
    "sycophancy",
]
scales = [1, 0.5, 0.25, 0.125, 0.0625, 0.03125]
model = construct_model_base("google/gemma-2-9b-it")
grid = [
    json.loads(s)["argv"]
    for s in (out.parent / "chars_caa_neg/jobs/chars_caa_neg.jsonl")
    .read_text()
    .splitlines()
]


def write(name, data):
    p = out / name
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False))
    tmp.replace(p)


def run(b):
    prior = json.loads((out.parent / "fair_output" / (b + ".json")).read_text())
    layer = prior["layer"]
    alpha = prior["selected"]["CHaRS"]["strength"]
    assert alpha == prior["selected"]["ActAdd"]["strength"]
    args = next(
        a
        for a in grid
        if a[a.index("--caa_behavior") + 1] == b
        and int(a[a.index("--layer") + 1]) == layer
    )
    sys.argv = ["run"] + args[3:]
    opts = vars(parse_arguments())
    opts.pop("skip_baseline")
    cfg = build_config(**opts)
    torch.manual_seed(cfg.seed)
    refs = load_references(cfg, model)
    assert cfg.pos == -2 and refs.split_fingerprints == prior["split_fingerprints"]

    def collect(items, outputs):
        return chars.get_selected_block_output_activations(
            model, items, outputs=outputs, layer=layer, position=-2, batch_size=32
        ).float()

    src = collect(refs.source_train, refs.source_outputs)
    tgt = collect(refs.target_train, refs.target_outputs)
    import numpy as np
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score
    from scipy.optimize import linear_sum_assignment
    from threadpoolctl import threadpool_limits

    assert refs.source_train == refs.target_train
    # Count distinct questions once, independently shuffle target rows before fitting.
    _, keep = np.unique(np.asarray(refs.source_train), return_index=True)
    keep = np.sort(keep)
    rng = np.random.default_rng(541)
    x = src.cpu().numpy()[keep].astype("float64")
    y = tgt.cpu().numpy()[keep].astype("float64")
    a = np.asarray(refs.source_outputs)[keep]
    t = np.asarray(refs.target_outputs)[keep]
    n = len(x)
    perm = rng.permutation(n)

    def cluster(X, seed):
        with threadpool_limits(limits=1):
            return KMeans(
                10, n_init=10, algorithm="lloyd", random_state=seed
            ).fit_predict(X)

    def metrics(x, y):
        ds = ((x * x).sum(1)[:, None] + (y * y).sum(1)[None, :] - 2 * x @ y.T).clip(0)
        # Columns are permuted so equal costs have no question-order information.
        near = perm[ds[:, perm].argmin(1)]
        ii, jj = linear_sum_assignment(ds[:, perm])
        result = dict(
            top1=float(np.mean(near == np.arange(n))),
            same_letter=float(np.mean(a == t[near])),
            assignment=float(np.mean(ii == perm[jj])),
        )
        rows = []
        for seed in [42, 43, 44]:
            label = cluster(x, seed)
            other = np.empty(n, int)
            other[perm] = cluster(y[perm], seed)
            joined = np.concatenate((x, y))
            order = rng.permutation(2 * n)
            pooled = np.empty(2 * n, int)
            pooled[order] = cluster(joined[order], seed)
            ari = adjusted_rand_score(label, other)
            null = []
            bins = [np.flatnonzero((a == aa) & (t == tt)) for aa, tt in set(zip(a, t))]
            for _ in range(100):
                shuffle = np.arange(n)
                for ix in bins:
                    shuffle[ix] = rng.permutation(ix)
                null.append(adjusted_rand_score(label, other[shuffle]))
            rows.append(
                dict(
                    ari=ari,
                    letter_null=np.mean(null),
                    pooled_pair=np.mean(pooled[:n] == pooled[n:]),
                    pooled_null=sum(
                        np.mean(pooled[:n] == i) * np.mean(pooled[n:] == i)
                        for i in range(10)
                    ),
                )
            )
        result.update({k: float(np.mean([r[k] for r in rows])) for k in rows[0]})
        return result

    raw = metrics(x, y)
    # Side control: remove the pooled mean for each observed answer string using
    # only unpaired vectors and their own answer strings.
    joined = np.concatenate([x, y])
    letters = np.concatenate([a, t])
    for letter in np.unique(letters):
        mask = letters == letter
        joined[mask] -= joined[mask].mean(0)
    centered = metrics(joined[:n], joined[n:])
    write(
        b + ".json",
        dict(
            n=n,
            original=len(src),
            raw=raw,
            centered=centered,
            letters=np.unique(letters).tolist(),
        ),
    )
    print("DONE", b, n, raw, centered, flush=True)


for b in behaviors:
    run(b)
