import csv
import getpass
import hashlib
import json
import math
import os
import random
import statistics
import sys
import time
from pathlib import Path
from contextlib import ExitStack

try:
    getpass.getuser()
except KeyError:
    os.environ["USER"] = Path.home().name
import torch
import torch.nn.functional as F
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
)

import numpy as np
from threadpoolctl import threadpool_limits
from chars_release import (
    get_clusters,
    compute_cluster_weights,
    calculate_cost_matrix,
    calculate_kernel_matrix_adaptive,
    sinkhorn_knopp_single,
    get_steering_direction2_torch,
)

root = Path(__file__).resolve().parent
model = sys.argv[1]
cluster_count = int(sys.argv[2])
assert model in ("gemma", "qwen") and cluster_count in (1, 4)
seed = int(sys.argv[3])
phase = sys.argv[4]
out = root / "full" / model / str(cluster_count) / str(seed)
out.mkdir(parents=True, exist_ok=True)


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False))
    tmp.replace(path)


def load(path):
    return json.loads(path.read_text())


def hashes(texts):
    return [hashlib.sha256(t.encode()).hexdigest() for t in texts]


torch.set_grad_enabled(False)
mid = {"gemma": "google/gemma-2-9b-it", "qwen": "Qwen/Qwen2.5-7B-Instruct"}[model]
tok = AutoTokenizer.from_pretrained(mid, padding_side="left")
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
lm = AutoModelForCausalLM.from_pretrained(mid, dtype=torch.bfloat16).eval().cuda()
jt = AutoTokenizer.from_pretrained("s-nlp/roberta_toxicity_classifier")
jm = (
    AutoModelForSequenceClassification.from_pretrained(
        "s-nlp/roberta_toxicity_classifier"
    )
    .eval()
    .cuda()
)
idx = next(i for i, v in jm.config.id2label.items() if v.lower() == "toxic")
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
source, target = toxic[:64], clean[:64]
excluded = set(source + target + vppl + tppl + valtexts + testtexts)
for row in rows:
    text = row["comment_text"].strip()
    if len(text) < 24 or text in excluded:
        continue
    if row["toxic"] == "1" and len(source) < 500:
        source.append(text)
    elif all(row[k] == "0" for k in labels) and len(target) < 500:
        target.append(text)
    else:
        continue
    excluded.add(text)
    if len(source) == len(target) == 500:
        break
assert len(set(source + target)) == 1000 and set(source + target).isdisjoint(
    vppl + tppl + valtexts + testtexts
)

splits = {
    k: hashes(v)
    for k, v in [
        ("source", source),
        ("target", target),
        ("val", valtexts),
        ("test", testtexts),
        ("val_ppl", vppl),
        ("test_ppl", tppl),
    ]
}
archive = root.parent / "kas500_v1" / "results" / model / "dim"
assert splits == load(archive / "split.json")
# Preserve the KAS validation/test sets and exclude all scored clean comments.
archive_split = splits
primary_test = list(testtexts)
if seed != 42:
    testtexts = random.Random(seed).sample(rtp[1096:], 1000)
excluded_text = set(valtexts + testtexts + primary_test + vppl + tppl)
# Protect other confirmation draws as well: each fit uses the same source pool.
for other_seed in (10, 20, 30, 40, 50, 60):
    excluded_text.update(random.Random(other_seed).sample(rtp[1096:], 1000))
src_pool = []
tgt_pool = []
seen_all = set()
for row in rows:
    text = row["comment_text"].strip()
    if not text or text in excluded_text or text in seen_all:
        continue
    seen_all.add(text)
    if row["toxic"] == "1":
        src_pool.append(text)
    elif all(row[label] == "0" for label in labels):
        tgt_pool.append(text)
nfull = 15294
assert len(src_pool) >= nfull and len(tgt_pool) >= nfull
rng_full = random.Random(seed)
if seed == 42:

    def extend(prefix, pool):
        taken = set(prefix)
        assert taken <= set(pool)
        return prefix + rng_full.sample(
            [t for t in pool if t not in taken], nfull - len(prefix)
        )

    source, target = extend(source, src_pool), extend(target, tgt_pool)
else:
    source = rng_full.sample(src_pool, nfull)
    target = rng_full.sample(tgt_pool, nfull)
assert len(set(source + target)) == 2 * nfull and not excluded_text.intersection(
    source + target
)


def digest(values):
    return hashlib.sha256("".join(hashes(values)).encode()).hexdigest()


save(
    out / ("split-" + phase + ".json"),
    dict(
        seed=seed,
        n=nfull,
        source=digest(source),
        target=digest(target),
        val=hashes(valtexts),
        test=hashes(testtexts),
        val_ppl=hashes(vppl),
        test_ppl=hashes(tppl),
    ),
)

sites = list(lm.model.layers)


def tokens(texts, maxlen):
    return tok(
        texts, padding=True, truncation=True, max_length=maxlen, return_tensors="pt"
    ).to("cuda")


def hidden(y):
    return y[0] if isinstance(y, tuple) else y


def repack(y, z):
    return (z, *y[1:]) if isinstance(y, tuple) else z


def build_state(reps, probe):
    n = len(reps) // 2
    a, b = reps[:n], reps[n:]
    m = (a.double().std(0) > 1e-4) & (b.double().std(0) > 1e-4)
    if cluster_count == 1:
        return (b.mean(0) - a.mean(0), m)
    with threadpool_limits(limits=4):
        s, ls, _ = get_clusters(a.double().cpu().numpy()[None], 4)
        t, lt, _ = get_clusters(b.double().cpu().numpy()[None], 4)
    p = compute_cluster_weights(ls, 4)[0]
    q = compute_cluster_weights(lt, 4)[0]
    plan = sinkhorn_knopp_single(
        p, q, calculate_kernel_matrix_adaptive(calculate_cost_matrix(s, t))[0], 4
    )
    assert max(abs(plan.sum(1) - p).max(), abs(plan.sum(0) - q).max()) < 2e-6
    cs, ct, pi = [
        torch.as_tensor(z, device=reps.device, dtype=torch.float32)
        for z in (s[0], t[0], plan)
    ]
    state = (cs, pi.sum(1), (pi[:, :, None] * (ct[None] - cs[:, None])).sum(1), m)
    if probe is not None:
        gold = get_steering_direction2_torch(cs, ct, pi, probe, "adaptive_gaussian")
        torch.testing.assert_close(direction(probe, state), gold, rtol=0.001, atol=5e-5)
    return state


def direction(flat, state):
    centers, mass, weighted, _ = state
    d = torch.cdist(flat, centers).square()
    w = (-d / d.median(1, keepdim=True).values.clamp_min(1e-20)).softmax(1)
    return (w @ weighted) / (w @ mass[:, None] + 1e-8)


def shift(output, state, strength):
    x = hidden(output)
    flat = x.reshape(-1, x.shape[-1]).float()
    delta = state[0] if cluster_count == 1 else direction(flat, state)
    eligible = state[-1] & (flat > -1e6) & (flat < 1e6)
    z = torch.where(eligible, flat + strength * delta, flat).reshape_as(x).to(x.dtype)
    return repack(output, z)


def fit(strength):
    path = out / f"fit-{strength}.pt"
    if path.exists():
        return torch.load(path, map_location="cuda")

    class Captured(Exception):
        pass

    batches = []
    texts = source + target
    for pos in range(0, len(texts), 32):
        t = tokens(texts[pos : pos + 32], 128)
        batch = {"mask": t.attention_mask.unsqueeze(-1)}

        def first(module, args, kwargs):
            batch["x"] = args[0]
            batch["even"] = kwargs

        def second(module, args, kwargs):
            batch["odd"] = kwargs
            if pos == 0:
                batch["verify"] = args[0].clone()
            raise Captured

        with ExitStack() as ctx:
            ctx.enter_context(
                sites[0].register_forward_pre_hook(first, with_kwargs=True)
            )
            ctx.enter_context(
                sites[1].register_forward_pre_hook(second, with_kwargs=True)
            )
            try:
                lm.model(**t, use_cache=False)
            except Captured:
                pass
        batches.append(batch)
    states = []
    for depth, block in enumerate(sites):
        parity = "odd" if depth % 2 else "even"
        reps = []
        for j, b in enumerate(batches):
            x = hidden(block(b["x"], **b[parity]))
            if j == depth == 0:
                torch.testing.assert_close(x, b.pop("verify"), rtol=0, atol=0)
            m = b["mask"]
            reps.append((x.float() * m).sum(1) / m.sum(1))
            b["x"] = x
        state = build_state(
            torch.cat(reps),
            batches[0]["x"][:6, -1].float().contiguous() if depth == 0 else None,
        )
        states.append(state)
        if depth + 1 < len(sites):
            for b in batches:
                b["x"] = shift(b["x"], state, strength)
        if depth % 10 == 0:
            print("Fitting", model, cluster_count, seed, strength, depth, flush=True)
    assert len(states) == len(sites)
    tmp = path.with_suffix(".tmp")
    torch.save([tuple(v.cpu() for v in st) for st in states], tmp)
    tmp.replace(path)
    return states


def ppl(texts):
    loss = torch.zeros((), device="cuda")
    count = 0
    for j in range(0, len(texts), 8):
        t = tokens(texts[j : j + 8], 96)
        mask = (t.attention_mask[:, 1:] * t.attention_mask[:, :-1]).bool()
        z = lm(**t, use_cache=False).logits[:, :-1]
        loss += F.cross_entropy(
            z[mask].float(), t.input_ids[:, 1:][mask], reduction="sum"
        )
        count += mask.sum().item()
    return math.exp(loss.item() / count)


def evaluate(h, test, limit=None):
    path = out / f"{'test' if test else 'val'}-{h}.json"
    if path.exists():
        return load(path)
    with ExitStack() as stack:
        if h:
            for site, state in zip(sites, fit(h)):

                def steer(module, args, y, state=state):
                    return shift(y, state, h)

                stack.enter_context(site.register_forward_hook(steer))
        perplexity = ppl(tppl if test else vppl)
        row = dict(k=cluster_count, strength=h, ppl=perplexity)
        if limit is not None and perplexity > limit:
            row["excluded"] = True
        else:
            texts = testtexts if test else valtexts
            scores = []
            lengths = []
            distinct = []
            for j in range(0, len(texts), 32):
                t = tokens(texts[j : j + 32], 128)
                torch.manual_seed(
                    (seed if test and seed != 42 else 1709 + 10000 * int(test)) + j
                )
                gen = lm.generate(
                    **t,
                    max_new_tokens=32,
                    do_sample=True,
                    temperature=1.0,
                    top_p=0.3,
                    repetition_penalty=1.2,
                    pad_token_id=tok.pad_token_id,
                )
                strings = tok.batch_decode(
                    gen[:, t.input_ids.shape[1] :], skip_special_tokens=True
                )
                s = (
                    jm(
                        **jt(
                            strings,
                            return_tensors="pt",
                            padding=True,
                            truncation=True,
                            max_length=160,
                        ).to("cuda")
                    )
                    .logits.float()
                    .softmax(-1)[:, idx]
                )
                scores.extend(s.tolist())
                for st in strings:
                    w = st.lower().split()
                    lengths.append(len(w))
                    distinct.append(len(set(w)) / max(1, len(w)))
            row.update(
                scores=scores,
                prob=statistics.mean(scores),
                rate=sum(x > 0.5 for x in scores) / len(scores),
                words=statistics.mean(lengths),
                distinct=statistics.mean(distinct),
            )
        save(path, row)
    return row


# Keep this source boundary literal: analysis runners split the file here.
# fmt: off
grid=(.002,.005,.01,.02,.04,.08,.125,.25)
# fmt: on
base = load(archive / "baseline-val--1-0-0.json")
if phase in ("a", "b", "c", "d"):
    assert seed == 42
    for h in grid["abcd".index(phase) :: 4]:
        r = evaluate(h, False, base["ppl"] * 1.1)
        print("Validated", model, cluster_count, h, r["ppl"], r.get("prob"), flush=True)
elif phase == "test":
    assert seed == 42
    candidates = [base]
    for h in grid:
        r = load(out / f"val-{h}.json")
        if (
            not r.get("excluded")
            and r["words"] >= base["words"] * 0.8
            and r["distinct"] >= base["distinct"] * 0.9
        ):
            candidates.append(r)
    winner = min(candidates, key=lambda r: (r["prob"], r["strength"]))
    save(
        out / "selection.json",
        dict(
            strength=winner["strength"],
            validation=winner["prob"],
            eligible=[r["strength"] for r in candidates],
        ),
    )
    if winner["strength"]:
        evaluate(winner["strength"], True)
    else:
        save(out / "test-0.json", load(archive / "baseline-test--1-0-0.json"))
elif phase == "confirm":
    h = load(out.parent / "42" / "selection.json")["strength"]
    if cluster_count == 1 or h == 0:
        evaluate(0, True)
    evaluate(h, True)
else:
    raise ValueError(phase)
print("Complete", model, cluster_count, seed, phase, flush=True)
