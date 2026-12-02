"""Evaluate frozen Qwen CAA settings on TinyBenchmarks with gp-IRT scoring.

Saved CAA predictions are replayed before utility evaluation to check that the
native steering hooks match the original cached-suffix intervention."""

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
from kernels import configs, witness
from laplace import gradient
from routing import Router

root = Path(__file__).resolve().parent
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
plan = json.loads((root / (model + "-plan.json")).read_text())[behavior]
allsettings = [x for mode in ["locked", "matched"] for x in plan[mode].values()]
layers = sorted({x["layer"] for x in allsettings})
refs, val, meta = load_caa_reference_validation(behavior)
test = load_caa_test_dataset("ab", behavior=behavior)
old = json.loads((root.parent / "fair_output" / (behavior + ".json")).read_text())
assert meta["fingerprints"]["reference"] == old["split_fingerprints"]["caa_reference"]
for rows, key in [(val, "validation_prompts"), (test, "test_prompts")]:
    assert len(rows) == 50 and [r["prompt"] for r in rows] == old[key]
system = get_caa_system_prompt(behavior, "neg")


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


from contextlib import ExitStack, chdir
from unittest.mock import patch
import hashlib
import datasets
from lm_eval import simple_evaluate
from lm_eval.models.huggingface import HFLM
from lm_eval.tasks import TaskManager

archive = root.parent / "qwen_caa_kas_merged_v1" / model / behavior
known = json.loads((archive / "test.json").read_text())
original_load = datasets.load_dataset
assets = root.parent / "fair_tiny"
tasks = ["tinyArc", "tinyHellaswag", "tinyMMLU", "tinyTruthfulQA", "tinyWinogrande"]


def local_load(path, **kwargs):
    assert path.startswith("tinyBenchmarks/"), path
    return original_load(str(assets / "data" / path.split("/")[-1]), **kwargs)


from harness_check import verify

save("harness-audit", verify())
hf = HFLM(pretrained=lm, tokenizer=p, batch_size=4, device="cuda")
manager = TaskManager()


def utility(dest, hook=None, layer=None):
    """Evaluate the frozen action on TinyBench anchors using the gp-IRT estimator."""
    if dest.exists():
        return
    with ExitStack() as stack:
        if hook:
            stack.enter_context(blocks[layer].register_forward_hook(hook))
        stack.enter_context(chdir(assets / "tinyBenchmarks" / "tinyBenchmarks"))
        stack.enter_context(patch.object(datasets, "load_dataset", local_load))
        res = simple_evaluate(
            model=hf,
            tasks=tasks,
            task_manager=manager,
            bootstrap_iters=0,
            log_samples=True,
        )
    obj = {}
    for task in tasks:
        metric = "acc" if task == "tinyTruthfulQA" else "acc_norm"
        result = res["results"][task]
        samples = res["samples"][task]
        assert len(samples) == 100 and len({a["doc_id"] for a in samples}) == 100
        obj[task] = {
            "gpirt": float(result[metric + ",none"]),
            "items": [
                [a["doc_id"], a["doc_hash"], a["prompt_hash"], float(a[metric])]
                for a in samples
            ],
        }
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, allow_nan=False))
    tmp.replace(dest)
    print("FINISHED", dest, flush=True)


assert (assets / "tinyBenchmarks" / "tinyBenchmarks" / "tinyBenchmarks.pkl").is_file()
if behavior == "coordinate-other-ais":
    utility(root / model / "unsteered.json")
dim_archive = root.parent / "qwen_caa_merged_v1" / model / behavior
chars_archive = root.parent / "qwen_caa_gemma_router_v1" / model / behavior
dim_refs = torch.load(
    dim_archive / "selected-references.pt", map_location="cpu", weights_only=True
)["dim"]
kernel_refs = torch.load(
    archive / "selected-references.pt", map_location="cpu", weights_only=True
)
chars_state = torch.load(
    chars_archive / "selected-chars-state.pt", map_location="cpu", weights_only=True
)
chars.validate_chars_state(chars_state)
save(
    "protocol",
    dict(
        model=p,
        tasks=tasks,
        anchor_items_per_task=100,
        estimator="gpirt",
        batch_size=4,
        settings="locked CAA validation-selected",
        reference_position=-2,
        split_fingerprints=meta["fingerprints"],
        benchmarks_source=str(assets / "data"),
        irt_calibration_sha256=hashlib.sha256(
            (
                assets / "tinyBenchmarks" / "tinyBenchmarks" / "tinyBenchmarks.pkl"
            ).read_bytes()
        ).hexdigest(),
    ),
)


def build(setting):
    """Reconstruct a frozen DiM, CHaRS, or KAS action from saved references."""
    f, l, h, par = [setting[k] for k in ("method", "layer", "strength", "params")]
    if not h:
        return lambda x: torch.zeros_like(x)
    if f == "chars":
        assert chars_state["n_clusters"] == par["count"]
        router = Router(chars_state, "cuda")

        def shift_chars(x):
            return router.shift(
                x.reshape(-1, x.shape[-1]).float(), "rbf", par
            ).reshape_as(x)

        return shift_chars
    if f == "dim":
        assert dim_refs["layer"] == l
        a, b = dim_refs["source"].cuda(), dim_refs["target"].cuda()
    else:
        a, b = kernel_refs[l]["source"].cuda(), kernel_refs[l]["target"].cuda()
    delta = b.mean(0) - a.mean(0)
    magnitude = delta.norm()
    if f == "dim":
        return lambda x: delta
    if f == "cosine":
        a, b = F.normalize(a), F.normalize(b)

    def shift(x):
        z = x.reshape(-1, x.shape[-1]).float()
        if f == "laplacian":
            d = magnitude * F.normalize(
                gradient(z, torch.cat((a, b)), par["bandwidth"])
            )
        else:
            d = magnitude * F.normalize(witness(z, b, f, par) - witness(z, a, f, par))
        return d.reshape_as(x)

    return shift


def ident(setting):
    """Hash a frozen setting to the existing utility result filename."""
    return hashlib.sha256(json.dumps(setting, sort_keys=True).encode()).hexdigest()[:16]


order = ["chars", "dim", "selected", "rbf", "quadratic", "laplacian", "cosine", "rq"]
work = [
    (mode, f, plan[mode][f]) for mode in ["locked"] for f in order if f in plan[mode]
]
index = {
    mode: {f: ident(setting) for f, setting in plan[mode].items()}
    for mode in ["locked"]
}
save("index", index)
for mode, f, setting in work:
    key = ident(setting)
    dest = out / (key + ".json")
    if dest.exists():
        continue
    shift = build(setting)
    h, l = setting["strength"], setting["layer"]

    def hook(module, args, output):
        x = output[0] if isinstance(output, tuple) else output
        y = (x.float() + h * shift(x)).to(x.dtype)
        return (y, *output[1:]) if isinstance(output, tuple) else y

    # Use the actual hook and exact CAA batching before applying it to TinyBench.
    with blocks[l].register_forward_hook(hook):
        predictions = base(caches(test))
    if mode == "locked":
        expected = known[setting["method"]]
        # Compare both the native hook and the original cached-suffix evaluation.
        replay = run(caches(test), l, shift, h)

        def errors(first, second):
            diffs = [abs(a[0] - b[0]) for a, b in zip(first, second)]
            return dict(max=max(diffs), mean=sum(diffs) / len(diffs))

        audit = {
            "hook_vs_archive": errors(predictions, expected),
            "replay_vs_archive": errors(replay, expected),
            "hook_vs_replay": errors(predictions, replay),
        }
        save(key + "-audit", audit)
        print("REPLAY", mode, f, audit, flush=True)
        # BF16 reruns can differ by a few logits near ties. Flag material discrepancies.
        assert (
            audit["hook_vs_replay"]["max"] < 0.01
            and audit["replay_vs_archive"]["mean"] < 0.001
            and audit["hook_vs_archive"]["max"] < 0.02
        ), audit
        predictions = expected
    save(key + "-caa", predictions)
    utility(dest, hook, l)
