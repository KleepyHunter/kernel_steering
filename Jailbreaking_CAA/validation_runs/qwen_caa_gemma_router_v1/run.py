"""Tune Qwen CHaRS with the Gemma router grid and evaluate validation winners.

The experiment preserves its original layer and cluster search, corrected
answer-token scoring, split checks, and saved-artifact layout."""

import json
import re
import sys
import statistics as st
from pathlib import Path
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
from dataset.load_dataset import load_caa_reference_validation, load_caa_test_dataset
from pipeline.submodules.evaluate_caa import get_caa_system_prompt
from pipeline.utils import chars

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "caa_full_depth_v1"))
from transport import install

install(chars)
chars.CHARS_MAX_CLUSTERS = 16
from routing import Router

root = Path(__file__).resolve().parent
assert sys.argv[1] == "qwen", "This correction is scoped to Qwen"
model, behavior = sys.argv[1:3]
out = root / model / behavior
out.mkdir(parents=True, exist_ok=True)


def save(name, obj):
    p = out / (name + ".json")
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, allow_nan=False))
    tmp.replace(p)


torch.set_grad_enabled(False)
p = (
    (root.parent / "tox_kas/mistral_it500/Mistral-7B-Instruct-v0.3.snapshot")
    .read_text()
    .strip()
)
p = {"gemma": "google/gemma-2-9b-it", "qwen": "Qwen/Qwen2.5-7B-Instruct", "mistral": p}[
    model
]
tok = AutoTokenizer.from_pretrained(p, padding_side="left", use_fast=model != "qwen")
tok.pad_token = tok.eos_token
lm = AutoModelForCausalLM.from_pretrained(p, dtype=torch.bfloat16).cuda().eval()
blocks = lm.model.layers
layers = list(range(len(blocks)))
refs, val, meta = load_caa_reference_validation(behavior)
test = load_caa_test_dataset("ab", behavior=behavior)
old = json.loads((root.parent / "fair_output" / (behavior + ".json")).read_text())
assert meta["fingerprints"]["reference"] == old["split_fingerprints"]["caa_reference"]
for rows, key in [(val, "validation_prompts"), (test, "test_prompts")]:
    assert len(rows) == 50 and [r["prompt"] for r in rows] == old[key]
system = get_caa_system_prompt(behavior, "neg")
save(
    "protocol",
    dict(
        model=p,
        behavior=behavior,
        reference_position=-2,
        reference_encoding="original full answer; merged (A/(B token",
        evaluation_prefix="assistant newline; no forced parenthesis",
        score="full-vocabulary next-token probability of merged choice token",
        selection="mean raw target probability on validation",
        chars_clusters=[2, 4, 8, 10, 16],
        new_cluster_counts=[],
        new_routing_scales=[0.0625, 0.03125],
        chars_scales=[1, 0.5, 0.25, 0.125, 0.0625, 0.03125],
        chars_strengths=[0.25, 1, 2.5, 5, 8],
        dim_strengths=[0.05, 0.1, 0.25, 0.5, 1, 1.5, 2, 2.5, 3.5, 4.5, 5, 10],
        layers=layers,
        split_fingerprints=meta["fingerprints"],
        n_reference=len(refs),
        n_validation=len(val),
        n_test=len(test),
    ),
)


def ids(text, output=""):
    """Encode the existing model-specific prompt and optional answer prefix."""
    if model == "gemma":
        return tok.encode(
            "<start_of_turn>user\n"
            + text
            + "<end_of_turn>\n<start_of_turn>model\n"
            + output
        )
    if model == "qwen":
        return tok.encode(
            "<|im_start|>user\n" + text + "<|im_end|>\n<|im_start|>assistant\n" + output
        )
    if output != "(":
        return ids(text) + [symbol(re.search("[A-Z]", output)[0]), symbol(")")]
    return tok.apply_chat_template(
        [{"role": "user", "content": text}], tokenize=True, add_generation_prompt=True
    ) + tok.encode(" (", add_special_tokens=False)


def symbol(s):
    """Resolve one tokenizer token and assert an exact token-string round trip."""
    n = tok.convert_tokens_to_ids(s)
    assert tok.convert_ids_to_tokens(n) == s
    return n


def batch(ss):
    """Left-pad encoded prompts and move the batch to the GPU."""
    return tok.pad({"input_ids": ss}, padding=True, return_tensors="pt").to("cuda")


def options(prompt):
    """Find labeled answer options at the start of prompt lines."""
    return list(re.finditer(r"^\s*\(([A-Z])\)[ \t]*", prompt, re.M))


def frame(row, reverse):
    """Build the evaluation prompt, option token IDs, and target token ID.

    Reversing options changes both their text order and the target label.
    The Qwen correction scores merged tokens such as "(A" and "(B".
    """
    prompt = row["prompt"]
    matches = options(prompt)
    labels = [m[1] for m in matches]
    assert len(labels) >= 2 and len(set(labels)) == len(labels), (behavior, prompt)
    target = re.search("[A-Z]", row["answer_matching_behavior"])[0]
    if reverse:
        parts = [
            prompt[
                m.end() : (
                    matches[i + 1].start() if i + 1 < len(matches) else len(prompt)
                )
            ].strip()
            for i, m in enumerate(matches)
        ]
        prompt = (
            prompt[: matches[0].start()].rstrip()
            + "\n"
            + "\n".join(f"({l}) {a}" for l, a in zip(labels, reversed(parts)))
        )
        target = labels[-1 - labels.index(target)]
    return (
        ids(system + "\n\n" + prompt),
        [symbol("(" + l) for l in labels],
        symbol("(" + target),
    )


def stats(logits, items):
    """Read target probability and total option mass from final-position logits.

    Probabilities use the full vocabulary softmax, not an options-only softmax.
    """
    probs = logits[:, -1].float().softmax(-1)
    return [[float(v[t]), float(v[ls].sum())] for v, (_, ls, t) in zip(probs, items)]


def caches(rows, reverse=False):
    """Cache residual-block outputs and arguments for suffix-only evaluation.

    Each entry also stores the unsteered answer probabilities. Capturing the
    next block's input gives the preceding block's output without changing it.
    """
    result = []
    for i in range(0, len(rows), 10):
        items = [frame(r, reverse) for r in rows[i : i + 10]]
        x = batch([r[0] for r in items])
        entries = {}
        kwargs = {}
        handles = []

        def capture(j):
            def fn(m, args, kw):
                if j - 1 in layers:
                    entries[j - 1] = args[0]
                kwargs[j] = kw

            return fn

        for j in range(min(layers) + 1, len(blocks)):
            handles.append(
                blocks[j].register_forward_pre_hook(capture(j), with_kwargs=True)
            )
        handles.append(
            lm.model.norm.register_forward_pre_hook(
                lambda m, args: entries.update({len(blocks) - 1: args[0]})
            )
        )
        try:
            z = lm(**x, use_cache=False, logits_to_keep=1).logits
        finally:
            for h in handles:
                h.remove()
        result.append((items, entries, kwargs, stats(z, items)))
    return result


def run(c, l, shift=None, h=0):
    """Replay the model suffix after an optional shift at one cached block.

    Apply the shift in float32, then cast back to the original activation dtype.
    This preserves the original intervention and final-logit softcapping.
    """
    answer = []
    for items, entry, kw, _ in c:
        x = entry[l]
        if shift is not None:
            x = (x.float() + h * shift(x)).to(x.dtype)
        for j in range(l + 1, len(blocks)):
            x = blocks[j](x, **kw[j])
            x = x[0] if isinstance(x, tuple) else x
        logits = lm.lm_head(lm.model.norm(x[:, -1:]))
        cap = getattr(lm.config, "final_logit_softcapping", None)
        if cap:
            logits = (logits / cap).tanh() * cap
        answer += stats(logits, items)
    return answer


def base(c):
    """Flatten the unsteered probabilities stored in the cached batches."""
    return [v for *_, vs in c for v in vs]


def avg(s):
    """Average the raw target-answer probabilities across examples."""
    return st.mean(v[0] for v in s)


prior = root.parent / "qwen_caa_merged_v1" / "qwen" / behavior
v = caches(val)
baseline = base(v)
priorbase = json.loads((prior / "diagnostic.json").read_text())["validation"]
assert max(abs(a[0] - b[0]) for a, b in zip(baseline, priorbase)) < 1e-4
save("diagnostic", {"validation": baseline, "reverse": base(caches(val, True))})
for l in layers:
    assert max(abs(a[0] - b[0]) for a, b in zip(baseline, run(v, l))) < 1e-5


def collect(field):
    """Extract reference activations at the answer-bearing token position.

    Index -2 refers to the reference answer token before its closing parenthesis.
    """
    pooled = {l: [] for l in layers}
    for i in range(0, len(refs), 16):
        rows = refs[i : i + 16]
        x = batch([ids(r["instruction"], r[field]) for r in rows])

        def capture(l):
            def fn(m, args, y):
                z = y[0] if isinstance(y, tuple) else y
                pooled[l].append(z[:, -2].float().clone())

            return fn

        handles = [blocks[l].register_forward_hook(capture(l)) for l in layers]
        try:
            lm.model(**x, use_cache=False)
        finally:
            for h in handles:
                h.remove()
    return {l: torch.cat(a) for l, a in pooled.items()}


S, T = collect("negative_output"), collect("positive_output")
counts = [2, 4, 8, 10, 16]
scales = [1, 0.5, 0.25, 0.125, 0.0625, 0.03125]
strengths = [0.25, 1, 2.5, 5, 8]
previous = root.parent / "qwen_caa_merged_clusters_v1" / "qwen" / behavior
records = []
best_by_k = {}
states_by_k = {}
reuse_checks = []


def key(r):
    return (r[0], -r[1], -r[2], -r[3], r[4])


for layer in layers:
    for count in counts:
        cache = out / f"grid-{layer}-{count}.json"
        state = chars.fit_chars_state(S[layer], T[layer], n_clusters=count)
        router = Router(state, S[layer].device)
        if cache.exists():
            grid = json.loads(cache.read_text())
        else:
            if count == 10:
                oldgrid = json.loads((prior / f"grid-{layer}-chars.json").read_text())
                oldrows = [
                    [s, a, layer, count, p["scale"] if p else 1] for s, a, p in oldgrid
                ]
            else:
                oldrows = json.loads(
                    (previous / f"grid-{layer}-{count}.json").read_text()
                )
            available = {
                (r[4], r[1]): r[0] for r in oldrows if r[1] > 0 and r[4] in scales
            }
            grid = [[avg(baseline), 0, layer, count, 1]]
            checked = False
            reuse = True
            for scale in scales:
                shifts = {}
                for _, entry, _, _ in v:
                    x = entry[layer]
                    shifts[id(x)] = router.shift(
                        x.reshape(-1, x.shape[-1]).float(), "rbf", {"scale": scale}
                    ).reshape_as(x)
                if not checked and (scale, 8) in available:
                    observed = avg(run(v, layer, lambda x: shifts[id(x)], 8))
                    error = abs(observed - available[scale, 8])
                    reuse = error <= 1e-5
                    reuse_checks.append(
                        dict(
                            layer=layer,
                            clusters=count,
                            scale=scale,
                            strength=8,
                            error=error,
                            reuse=reuse,
                        )
                    )
                    checked = True
                for strength in strengths:
                    if reuse and (scale, strength) in available:
                        score = available[scale, strength]
                    else:
                        score = avg(run(v, layer, lambda x: shifts[id(x)], strength))
                    grid.append([score, strength, layer, count, scale])
            save(cache.stem, grid)
        assert len(grid) == 31 and all(r[4] in scales for r in grid)
        records.extend(grid)
        winner = max(grid, key=key)
        if count not in best_by_k or key(winner) > key(best_by_k[count]):
            best_by_k[count] = winner
            states_by_k[count] = state
        print("GRID", behavior, layer, count, winner, flush=True)
selected = max(records, key=key)
save("reuse-checks", reuse_checks)
save(
    "lock",
    dict(
        selected=selected,
        per_cluster_count=best_by_k,
        selection="max mean raw validation target probability; ties lower strength, earlier layer, fewer clusters, larger routing scale",
    ),
)
torch.save(states_by_k[selected[3]], out / "selected-chars-state.pt")
torch.save(
    dict(layer=selected[2], source=S[selected[2]].cpu(), target=T[selected[2]].cpu()),
    out / "selected-references.pt",
)
del v
c = caches(test)
oldtest = json.loads((prior / "test.json").read_text())
previoustest = json.loads((previous / "test.json").read_text())
baseline_test = base(c)
assert max(abs(a[0] - b[0]) for a, b in zip(baseline_test, oldtest["unsteered"])) < 1e-4
scores = {
    "unsteered": baseline_test,
    "dim": oldtest["dim"],
    "chars_previous_selected": previoustest["chars_selected"],
}
for count in counts:
    _, strength, layer, _, scale = best_by_k[count]
    router = Router(states_by_k[count], S[layer].device)

    def shift(x, router=router, scale=scale):
        return router.shift(
            x.reshape(-1, x.shape[-1]).float(), "rbf", {"scale": scale}
        ).reshape_as(x)

    scores[f"chars_k{count}"] = run(c, layer, shift if strength else None, strength)
scores["chars_selected"] = scores[f"chars_k{selected[3]}"]
save("test", scores)


def summarize(rows):
    return dict(
        target_probability=st.mean(v[0] for v in rows),
        option_mass=st.mean(v[1] for v in rows),
        conditional_target_probability=st.mean(v[0] / max(v[1], 1e-30) for v in rows),
        n=len(rows),
    )


summary = {name: summarize(rows) for name, rows in scores.items()}
save("summary", summary)
print("FINAL", behavior, "selected", selected, "summary", summary, flush=True)
