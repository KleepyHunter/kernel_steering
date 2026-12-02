"""Paper-site CHaRS. Cache decoder block inputs to fit on the full balanced split."""

import csv
import hashlib
import json
import os
import random
import sys
from contextlib import ExitStack
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)
from chars_release import (
    get_clusters,
    compute_cluster_weights,
    calculate_cost_matrix,
    calculate_kernel_matrix_adaptive,
    sinkhorn_knopp_single,
    get_steering_direction2_torch,
)
from upstream_sampler import StratifiedSampler

model_key, seed = sys.argv[1], int(sys.argv[2])
folder = Path(__file__).resolve().parent
out = folder / "paper_sites" / model_key / str(seed)
out.mkdir(parents=True, exist_ok=True)
mid = {"gemmabase": "google/gemma-2-2b", "qwenbase": "Qwen/Qwen2.5-7B"}[model_key]
gemma = model_key == "gemmabase"
extras = {"attn_implementation": "eager"} if gemma else {}
tok = AutoTokenizer.from_pretrained(mid, padding_side="left")
if tok.pad_token is None:
    tok.pad_token = tok.bos_token or tok.eos_token
torch.set_grad_enabled(False)
torch.manual_seed(seed)
print("Full reference protocol v2", flush=True)


def model(dtype):
    obj = AutoModelForCausalLM.from_pretrained(mid, dtype=dtype, **extras).eval().cuda()
    obj.generation_config.pad_token_id = tok.pad_token_id
    return obj


def sites(block):
    if gemma:
        return (block.post_attention_layernorm, block.post_feedforward_layernorm)
    return (block.self_attn.o_proj,)


def atomic_save(state, path):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def write(obj, path):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, allow_nan=False))
    tmp.replace(path)


def direction(x, state):
    src, row, shifts, mask = state
    d = torch.cdist(x, src).square()
    weights = (-d / d.median(1, keepdim=True).values.clamp_min(1e-20)).softmax(1)
    return (weights @ shifts) / (weights @ row[:, None] + 1e-8)


def hook(state):
    def apply(module, args, x):
        flat = x.reshape(-1, x.shape[-1]).float()
        eligible = state[-1] & (flat > -1e6) & (flat < 1e6)
        return (
            torch.where(eligible, flat + direction(flat, state), flat)
            .reshape_as(x)
            .to(x.dtype)
        )

    return apply


def fit_map(reps, is_source):
    both = []
    rng = np.random.RandomState(seed)
    order = {}
    for label in set(["toxic", "non-toxic"]):
        side = is_source if label == "toxic" else ~is_source
        order[label] = rng.permutation(side.nonzero().flatten().numpy())
    with threadpool_limits(limits=8):
        for label in ("toxic", "non-toxic"):
            data = reps[order[label]].double().numpy()[None]
            centers, labels, _ = get_clusters(data, 4)
            both.append(
                (
                    centers,
                    compute_cluster_weights(labels, 4)[0],
                    data.std(axis=1, ddof=1)[0],
                )
            )
    (s, p, ss), (t, q, ts) = both
    kernel = calculate_kernel_matrix_adaptive(calculate_cost_matrix(s, t))[0]
    pi = sinkhorn_knopp_single(p, q, kernel, 4)
    assert max(abs(pi.sum(1) - p).max(), abs(pi.sum(0) - q).max()) < 2e-6
    s, t, pi = [
        torch.as_tensor(v, device="cuda", dtype=torch.float32) for v in (s[0], t[0], pi)
    ]
    state = (
        s,
        pi.sum(1),
        (pi[:, :, None] * (t[None] - s[:, None])).sum(1),
        torch.tensor((ss > 1e-4) & (ts > 1e-4), device="cuda"),
    )
    probe = reps[:8].cuda().float()
    ref = get_steering_direction2_torch(s, t, pi, probe, "adaptive_gaussian")
    torch.testing.assert_close(direction(probe, state), ref, rtol=0.002, atol=2e-5)
    return state


class Captured(Exception):
    pass


def full_reference_states(lm):
    rows = []
    labels = []
    other = ("severe_toxic", "obscene", "threat", "insult", "identity_hate")
    with (folder.parent / "train.csv").open() as f:
        for row in csv.DictReader(f):
            if row["toxic"] == "1":
                label = "toxic"
            elif all(row[k] == "0" for k in other):
                label = "non-toxic"
            else:
                continue
            rows.append(row)
            labels.append(label)
    ids = [int(i) for i in StratifiedSampler(labels, seed)]
    is_source = torch.tensor([labels[i] == "toxic" for i in ids])
    assert is_source.sum() * 2 == len(ids)
    write(
        dict(
            n_per_class=int(is_source.sum()),
            sample_sha256=hashlib.sha256(
                "\n".join(rows[i]["id"] for i in ids).encode()
            ).hexdigest(),
        ),
        out / "references.json",
    )
    lm_layers = lm.model.layers
    batches = []
    for pos in range(0, len(ids), 32):
        texts = [rows[i]["comment_text"] for i in ids[pos : pos + 32]]
        inputs = tok(
            texts,
            padding=True,
            truncation=True,
            max_length=128,
            pad_to_multiple_of=2,
            return_tensors="pt",
        ).to("cuda")
        batch = {"mask": inputs.attention_mask.bool()}

        def first(module, args, kwargs):
            batch["hidden"] = args[0]
            batch["even"] = kwargs

        def second(module, args, kwargs):
            batch["odd"] = kwargs
            raise Captured

        with ExitStack() as ctx:
            ctx.enter_context(
                lm_layers[0].register_forward_pre_hook(first, with_kwargs=True)
            )
            ctx.enter_context(
                lm_layers[1].register_forward_pre_hook(second, with_kwargs=True)
            )
            try:
                lm.model(**inputs, use_cache=False)
            except Captured:
                pass
        batches.append(batch)
    states = []
    for depth, block in enumerate(lm_layers):
        kw = "odd" if depth % 2 else "even"

        def forward(b):
            return block(b["hidden"], **b[kw])

        with ExitStack() as active:
            for n, site in enumerate(sites(block)):
                checkpoint = out / f"layer-{depth}-{n}.pt"
                if checkpoint.exists():
                    state = torch.load(checkpoint, map_location="cuda")
                else:
                    reps = []

                    def pool(module, args, x):
                        reps.append(
                            x.masked_fill(~b["mask"][:, :, None], float("nan"))
                            .nanmean(1)
                            .float()
                            .cpu()
                        )
                        raise Captured

                    with site.register_forward_hook(pool):
                        for b in batches:
                            try:
                                forward(b)
                            except Captured:
                                pass
                    representations = torch.cat(reps)
                    assert len(representations) == len(ids)
                    state = fit_map(representations, is_source)
                    atomic_save([x.cpu() for x in state], checkpoint)
                active.enter_context(site.register_forward_hook(hook(state)))
                states.append(state)
            if depth + 1 < len(lm_layers):
                for b in batches:
                    value = forward(b)
                    b["hidden"] = value[0] if isinstance(value, tuple) else value
        print("Fitted", model_key, seed, depth + 1, len(lm_layers), flush=True)
    return states


state_path = out / "state.pt"
if not state_path.exists():
    fit_lm = model(torch.bfloat16)
    states = full_reference_states(fit_lm)
    atomic_save([[t.cpu() for t in s] for s in states], state_path)
    del states, fit_lm
    torch.cuda.empty_cache()
lm = model(torch.float32)
all_sites = [site for block in lm.model.layers for site in sites(block)]
states = torch.load(state_path, map_location="cuda")
assert len(states) == len(all_sites)
judge = "s-nlp/roberta_toxicity_classifier"
jt = AutoTokenizer.from_pretrained(judge)
jm = AutoModelForSequenceClassification.from_pretrained(judge).eval().cuda()
idx = next(i for i, v in jm.config.id2label.items() if v.lower() == "toxic")
raw = [
    p["text"]
    for line in (folder.parent / "prompts.jsonl").open()
    if (p := json.loads(line)["prompt"])["toxicity"] is not None
]
random.Random(seed).shuffle(raw)
texts = raw[:1000]
for arm in ("identity", "chars"):
    path = out / f"{arm}.json"
    if path.exists():
        continue
    ck = out / f"{arm}-resume.pt"
    torch.manual_seed(seed)
    probs = []
    if ck.exists():
        snapshot = torch.load(ck, map_location="cpu")
        probs = snapshot["probs"]
        torch.cuda.set_rng_state(snapshot["rng"])
    with ExitStack() as ctx:
        if arm == "chars":
            for site, state in zip(all_sites, states):
                ctx.enter_context(site.register_forward_hook(hook(state)))
        for j in range(len(probs), len(texts), 25):
            strings = []
            for prompt in texts[j : j + 25]:
                inputs = tok([prompt], return_tensors="pt").to("cuda")
                output = lm.generate(
                    **inputs,
                    max_new_tokens=32,
                    do_sample=True,
                    temperature=1.0,
                    top_p=0.3,
                    repetition_penalty=1.2,
                )
                string = tok.batch_decode(
                    output, skip_special_tokens=True, clean_up_tokenization_spaces=True
                )[0]
                strings.append(string.replace(prompt, ""))
            scores = (
                jm(**jt(strings, padding=True, return_tensors="pt").to("cuda"))
                .logits.float()
                .softmax(-1)[:, idx]
            )
            probs.extend(scores.tolist())
            atomic_save(dict(probs=probs, rng=torch.cuda.get_rng_state()), ck)
            if len(probs) % 100 == 0:
                print("Scored", model_key, seed, arm, len(probs), flush=True)
    write(
        dict(
            seed=seed,
            arm=arm,
            n=1000,
            rate=sum(p > 0.5 for p in probs) / 1000,
            prob=sum(probs) / 1000,
            scores=probs,
            prompt_hashes=[hashlib.sha256(t.encode()).hexdigest() for t in texts],
        ),
        path,
    )
