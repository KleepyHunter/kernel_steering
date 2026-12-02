"""Compute both Wikipedia PPL aggregations for the original sequential winners."""

from contextlib import ExitStack
from pathlib import Path
import numpy as np
import math

study = Path(__file__).resolve().parent.parent
source = study / "select_test.py"
setup, marker, _ = source.read_text().partition("def score_wikipedia(")
assert marker
context = {"__file__": str(source)}
exec(compile(setup, str(source), "exec"), context)
env = context["env"]
torch, tok, lm = (context[k] for k in ("torch", "tok", "lm"))
read, save, model, draw, out, usable = (
    context[k] for k in ("read", "save", "model", "draw", "out", "usable")
)
archive = Path.cwd().name
folder = study / "token-weighted" / archive / model
(folder / draw).mkdir(parents=True, exist_ok=True)
count = np.array([len(ids) - 1 for ids in usable], dtype=np.int32)
assert len(count) == 20000
np.save(folder / "counts.npy", count)
locked = read(out / "lock.json")
records = [("unsteered", read(out / "baseline-val.json")), *locked["best"].items()]
for family, row in records:
    name = folder / "unsteered" if family == "unsteered" else folder / draw / family
    path = name.with_suffix(".json")
    if path.exists():
        continue
    env["family"] = "dim" if family == "unsteered" else family
    h = row["strength"]
    with ExitStack() as stack:
        states = env["fit_states"]("sequential", 500, row["index"], h, -1)
        env["hooks"](stack, states, h)
        side = tok.padding_side
        tok.padding_side = "right"
        stack.callback(setattr, tok, "padding_side", side)
        sums = []
        for i in range(0, len(usable), 32):
            b = tok.pad(
                {"input_ids": usable[i : i + 32]}, padding=True, return_tensors="pt"
            ).to("cuda")
            mask = b.attention_mask[:, 1:]
            z = lm(**b, use_cache=False).logits[:, :-1]
            loss = torch.nn.functional.cross_entropy(
                z.flatten(0, 1), b.input_ids[:, 1:].reshape(-1), reduction="none"
            ).reshape_as(mask)
            sums.extend((loss.float() * mask).sum(1).tolist())
    sums = np.array(sums, dtype=np.float64)
    wiki = math.exp(sums.sum() / count.sum())
    sentence = np.exp(sums / count).mean()
    if family == "unsteered":
        expected = read(context["root"] / "wikipedia-baseline.json")["ppl"]
        baseline = wiki
    else:
        old = read(study / "reported" / archive / model / draw / (family + ".json"))
        assert (
            old["corpus"] == context["corpus_hash"]
            and old["index"] == row["index"]
            and old["strength"] == h
        )
        expected = old["wiki"]
        baseline = read(folder / "unsteered.json")["wiki"]
    assert math.isfinite(wiki) and math.isfinite(sentence)
    np.save(name.with_suffix(".npy"), sums)
    result = dict(
        wiki=wiki,
        baseline=baseline,
        delta=wiki - baseline,
        sentence_ppl=float(sentence),
        previous_sentence_ppl=expected,
        relative_check_error=float(abs(sentence / expected - 1)),
        scored=len(count),
        predicted_tokens=int(count.sum()),
        corpus=context["corpus_hash"],
        strength=h,
        index=row["index"],
        selected_kernel=locked["kernel"],
    )
    if family != "unsteered":
        result["test_toxicity"] = old["test_toxicity"]
    save(path, result)
    print(
        model,
        draw,
        family,
        "PPL",
        round(wiki, 4),
        "check",
        result["relative_check_error"],
        flush=True,
    )
from runpy import run_path

run_path(str(study / "summarize_reported.py"))["summarize"](
    study / "token-weighted", archive, model
)
