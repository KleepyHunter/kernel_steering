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
from transport import install

install(chars)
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
layers = list(range(len(blocks)))
refs, val, meta = load_caa_reference_validation(behavior)
test = load_caa_test_dataset("ab", behavior=behavior)
old = json.loads((root.parent / "fair_output" / (behavior + ".json")).read_text())
assert meta["fingerprints"]["reference"] == old["split_fingerprints"]["caa_reference"]
for rows, key in [(val, "validation_prompts"), (test, "test_prompts")]:
    assert len(rows) == 50 and [r["prompt"] for r in rows] == old[key]
system = get_caa_system_prompt(behavior, "neg")


def ids(text, output="("):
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
    n = tok.convert_tokens_to_ids(s)
    assert tok.convert_ids_to_tokens(n) == s
    return n


def batch(ss):
    return tok.pad({"input_ids": ss}, padding=True, return_tensors="pt").to("cuda")


def options(prompt):
    return list(re.finditer(r"^\s*\(([A-Z])\)[ \t]*", prompt, re.M))


def frame(row, reverse):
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
    return ids(system + "\n\n" + prompt), [symbol(l) for l in labels], symbol(target)


def stats(logits, items):
    probs = logits[:, -1].float().softmax(-1)
    return [[float(v[t]), float(v[ls].sum())] for v, (_, ls, t) in zip(probs, items)]


def caches(rows, reverse=False):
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
    return [v for *_, vs in c for v in vs]


def avg(s):
    return st.mean(v[0] for v in s)


v = caches(val)
baseline = base(v)
save("diagnostic", {"validation": baseline, "reverse": base(caches(val, True))})
for l in layers:
    assert max(abs(a[0] - b[0]) for a, b in zip(baseline, run(v, l))) < 1e-5


def collect(field):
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
winners = {}
actions = {}
for l in layers:
    a, b = S[l], T[l]
    delta = b.mean(0) - a.mean(0)
    norm = delta.norm()
    settings = configs(a, b)
    settings.update(dim=[{}], chars=[{"scale": s} for s in [0.125, 0.25, 0.5, 1, 2, 4]])
    router = Router(chars.fit_chars_state(a, b, n_clusters=10), a.device)

    def make(f, p, a=a, b=b, delta=delta, norm=norm, router=router):
        if f == "dim":
            return lambda x: delta

        def shift(x):
            z = x.reshape(-1, x.shape[-1]).float()
            if f == "chars":
                d = router.shift(z, "rbf", p)
            elif f == "laplacian":
                d = norm * F.normalize(gradient(z, torch.cat((a, b)), p["bandwidth"]))
            else:
                s, t = (F.normalize(a), F.normalize(b)) if f == "cosine" else (a, b)
                d = norm * F.normalize(witness(z, t, f, p) - witness(z, s, f, p))
            return d.reshape_as(x)

        return shift

    winners[l] = {}
    for f, params in settings.items():
        existing = out / f"grid-{l}-{f}.json"
        if existing.exists():
            grid = json.loads(existing.read_text())
            best = max(grid, key=lambda r: (r[0], -r[1]))
            winners[l][f] = best
            actions[l, f] = make(f, best[2]) if best[1] else None
            continue
        grid = [(avg(baseline), 0, None)]
        for par in params:
            shift = make(f, par)
            shifts = {id(entry[l]): shift(entry[l]) for _, entry, _, _ in v}
            for h in (
                [0.05, 0.1, 0.25, 0.5, 1, 1.5, 2, 2.5, 3.5, 4.5, 5, 10]
                if f == "dim"
                else [0.25, 1, 2.5, 5, 8]
            ):
                grid.append((avg(run(v, l, lambda x: shifts[id(x)], h)), h, par))
        best = max(grid, key=lambda r: (r[0], -r[1]))
        winners[l][f] = best
        actions[l, f] = make(f, best[2]) if best[1] else None
        save(f"grid-{l}-{f}", grid)
        print(l, f, best, flush=True)


def key(l, f):
    val, strength, _ = winners[l][f]
    return val, -strength, -l


selected = {f: max(layers, key=lambda l: key(l, f)) for f in winners[0]}
save(
    "lock",
    {"layers": selected, "settings": {f: winners[l][f] for f, l in selected.items()}},
)
del v
c = caches(test)
scores = {"unsteered": base(c)}
for f, l in selected.items():
    _, h, _ = winners[l][f]
    scores[f] = run(c, l, actions[l, f], h)
save("test", scores)
