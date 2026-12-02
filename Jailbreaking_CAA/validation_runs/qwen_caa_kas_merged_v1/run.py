"""Validate five KAS kernel families and evaluate their frozen winners on Qwen.

Run from Jailbreaking_CAA with PYTHONPATH set to that directory:
    python validation_runs/qwen_caa_kas_merged_v1/run.py qwen <behavior>
The reference position, corrected answer tokens, parameter grids, and existing
split checks are intentionally preserved. JSON and tensor artifacts remain
beside this script under qwen/<behavior>/."""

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

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "caa_full_depth_v1"))
from kernels import configs, witness, check
from laplace import gradient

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
        reference_encoding="original full answer; merged answer-bearing token",
        evaluation_prefix="assistant newline; no forced parenthesis",
        score="full-vocabulary next-token probability of merged choice token",
        selection="mean raw target probability on validation",
        families=["rbf", "quadratic", "laplacian", "cosine", "rq"],
        strengths=[0.25, 1, 2.5, 5, 8],
        bandwidth_multipliers=[0.125, 0.25, 0.5, 1, 2, 4],
        quadratic_offsets="0,1,0.01*median_abs_dot,0.1*median_abs_dot,median_abs_dot,10*median_abs_dot",
        rq_alphas=[0.5, 1, 2],
        rq_scales=[0.5, 1],
        layers=layers,
        split_fingerprints=meta["fingerprints"],
        n_reference=len(refs),
        n_validation=len(val),
        n_test=len(test),
        reference_normalization="per-token KAS direction normalized to DiM reference-vector norm",
        kernel_grid_source="caa_full_depth_v1/kernels.py:configs; same Gemma KAS grids",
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


prior = root.parent / "qwen_caa_gemma_router_v1" / "qwen" / behavior
v = caches(val)
baseline = base(v)
oldbase = json.loads((prior / "diagnostic.json").read_text())["validation"]
assert max(abs(a[0] - b[0]) for a, b in zip(baseline, oldbase)) < 1e-4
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
families = ["rbf", "quadratic", "laplacian", "cosine", "rq"]
strengths = [0.25, 1, 2.5, 5, 8]
if behavior == "coordinate-other-ais":
    with torch.enable_grad():
        check()
    generator = torch.Generator().manual_seed(42)
    x = torch.randn(3, 7, generator=generator).cuda()
    a = torch.randn(5, 7, generator=generator).cuda()
    b = torch.randn(5, 7, generator=generator).cuda()
    for h in [0.5, 2.0]:
        expected = witness(x, b, "laplacian", {"bandwidth": h}) - witness(
            x, a, "laplacian", {"bandwidth": h}
        )
        torch.testing.assert_close(
            gradient(x, torch.cat((a, b)), h), expected, atol=1e-5, rtol=1e-5
        )
    save(
        "gradient-checks",
        dict(autograd_all_families="passed", triton_laplacian_vs_torch="passed"),
    )
winners = {}
for layer in layers:
    a, b = S[layer], T[layer]
    delta = b.mean(0) - a.mean(0)
    norm = delta.norm()
    settings = configs(a, b)
    save(f"parameters-{layer}", settings)

    def make(f, p, a=a, b=b, norm=norm):
        def shift(x):
            z = x.reshape(-1, x.shape[-1]).float()
            if f == "laplacian":
                d = norm * F.normalize(gradient(z, torch.cat((a, b)), p["bandwidth"]))
            else:
                source, target = (
                    (F.normalize(a), F.normalize(b)) if f == "cosine" else (a, b)
                )
                d = norm * F.normalize(
                    witness(z, target, f, p) - witness(z, source, f, p)
                )
            return d.reshape_as(x)

        return shift

    winners[layer] = {}
    for family in families:
        path = out / f"grid-{layer}-{family}.json"
        if path.exists():
            grid = json.loads(path.read_text())
        else:
            grid = [[avg(baseline), 0, None]]
            assert len(settings[family]) == 6
            for params in settings[family]:
                shift = make(family, params)
                shifts = {id(entry[layer]): shift(entry[layer]) for _, entry, _, _ in v}
                assert all(torch.isfinite(s).all() for s in shifts.values())
                for strength in strengths:
                    score = avg(run(v, layer, lambda x: shifts[id(x)], strength))
                    grid.append([score, strength, params])
            save(path.stem, grid)
        assert len(grid) == 31
        winners[layer][family] = max(grid, key=lambda r: (r[0], -r[1]))
        print("GRID", behavior, layer, family, winners[layer][family], flush=True)
selected_layers = {
    family: max(
        layers, key=lambda l: (winners[l][family][0], -winners[l][family][1], -l)
    )
    for family in families
}
selected_family = max(families, key=lambda f: winners[selected_layers[f]][f][0])
lock = dict(
    layers=selected_layers,
    settings={f: winners[l][f] for f, l in selected_layers.items()},
    selected_kernel=selected_family,
    kernel_selection="highest raw validation target probability; exact family ties use rbf,quadratic,laplacian,cosine,rq order",
)
save("lock", lock)
torch.save(
    {
        layer: dict(source=S[layer].cpu(), target=T[layer].cpu())
        for layer in set(selected_layers.values())
    },
    out / "selected-references.pt",
)
del v
c = caches(test)
previous = json.loads((prior / "test.json").read_text())
baseline_test = base(c)
assert (
    max(abs(a[0] - b[0]) for a, b in zip(baseline_test, previous["unsteered"])) < 1e-4
)
scores = {
    "unsteered": baseline_test,
    "dim": previous["dim"],
    "chars": previous["chars_selected"],
}
for family, layer in selected_layers.items():
    _, strength, params = lock["settings"][family]
    a, b = S[layer], T[layer]
    norm = (b.mean(0) - a.mean(0)).norm()

    # Rebuild the selected family action using its own selected layer references.
    def shift(x, f=family, p=params, a=a, b=b, norm=norm):
        z = x.reshape(-1, x.shape[-1]).float()
        if f == "laplacian":
            d = norm * F.normalize(gradient(z, torch.cat((a, b)), p["bandwidth"]))
        else:
            source, target = (
                (F.normalize(a), F.normalize(b)) if f == "cosine" else (a, b)
            )
            d = norm * F.normalize(witness(z, target, f, p) - witness(z, source, f, p))
        return d.reshape_as(x)

    scores[family] = run(c, layer, shift if strength else None, strength)
scores["kas_selected"] = scores[selected_family]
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
print("FINAL", behavior, "selected", selected_family, "summary", summary, flush=True)
