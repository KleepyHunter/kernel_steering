import inspect
import json
import sys
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import torch.nn.functional as F
from dataset.load_dataset import load_caa_test_dataset
from pipeline.cli import parse_arguments
from pipeline.settings import build_config
from pipeline.references import load_references
from pipeline.interventions import build_interventions
from pipeline.model_utils.model_factory import construct_model_base
from pipeline.submodules.evaluate_caa import (
    evaluate_choice_dataset,
    get_caa_system_prompt,
)
from pipeline.utils.hook_utils import get_activation_addition_input_pre_hook

base = Path("validation_runs")
out = base / "matched_output"
grid = [
    json.loads(s)["argv"]
    for s in (base / "rebuttal/jobs/caa_select_neg.jsonl").read_text().splitlines()
]
model = construct_model_base("google/gemma-2-9b-it")
normalize = F.normalize
from pipeline.utils import hook_utils

original = hook_utils.rbf_kernel
source = inspect.getsource(original)
scales = "[0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 100.0]"
assert source.count(scales) == 1
from itertools import product

candidate_scales = list(
    product((0.2, 0.4, 0.6, 0.8), (1.0, 1.25, 1.5, 1.75), (2.0, 3.0, 4.0, 5.0))
)


def make_kernel(values):
    namespace = original.__globals__.copy()
    exec(source.replace(scales, repr(list(values))), namespace)
    return namespace["rbf_kernel"]


kernels = {values: make_kernel(values) for values in candidate_scales}

from contextlib import nullcontext


def load(path):
    return json.loads(path.read_text())


for path in sorted((base / "kas_three_grid").glob("*.json")):
    mix = load(path)
    b = mix["behavior"]
    dirs = [base / "chars_comparison", base / "chars_3seed/43", base / "chars_3seed/44"]
    ch = [load(d / path.name) for d in dirs]
    layer = ch[0]["winner"]["layer"]
    assert all(
        c["winner"]["layer"] == layer and c["test_prompts"] == mix["test_prompts"]
        for c in ch
    )
    act = load(base / "table9_fixed" / (b + "_actadd.json"))
    args = next(
        a
        for a in grid
        if "--eta" in a
        and a[a.index("--caa_behavior") + 1] == b
        and int(a[a.index("--layer") + 1]) == layer
    )
    sys.argv = ["match"] + args[3:]
    opts = vars(parse_arguments())
    opts.pop("skip_baseline")
    opts.update(
        artifact_root=str(out / "fits"),
        eta=mix["eta"],
        evaluation_interventions=["actadd", "kernel"],
    )
    cfg = build_config(**opts)
    assert (
        cfg.kernel_extraction_source == "caa" and cfg.layer == layer and cfg.pos == -2
    )
    torch.manual_seed(cfg.seed)
    refs = load_references(cfg, model)
    h = build_interventions(cfg, model, refs, None, {"sigma": 1}).caa
    module, kas = h["kernel"][0][0]
    assert module is model.model_block_modules[layer]
    raw = inspect.getclosurevars(h["actadd"][0][0][1]).nonlocals["vector"]
    ah = get_activation_addition_input_pre_hook(raw, act["setting"]["strength"])
    test = load_caa_test_dataset("ab", behavior=b)
    assert [r["prompt"] for r in test] == mix["test_prompts"]
    prior = load(base / "displacement" / path.name)
    data = dict(
        behavior=b,
        output_layer=layer,
        position=-2,
        scales=mix["winner"]["scales"],
        kas_eta=mix["eta"],
        actadd_strength=act["setting"]["strength"],
        prompts=mix["test_prompts"],
        chars_probabilities=[c["test_probabilities"] for c in ch],
        unsteered=ch[0]["unsteered"],
        previous_scores={"actadd": ch[0]["actadd"], "kas": mix["test_probabilities"]},
        previous_displacement=prior,
    )
    for label, fn in [("actadd", ah), ("kas", kas)]:
        rows = []

        def output_hook(block, args, output):
            x = output[0] if isinstance(output, tuple) else output
            before = x.detach().float().clone()
            y = fn(block, (x.clone(),))[0]
            delta = (y.float() - before).norm(dim=-1)
            length = before.norm(dim=-1)
            assert (length > 0).all() and torch.isfinite(delta).all()
            rows.append(
                dict(
                    n=delta.numel(),
                    mean=delta.mean().item(),
                    relative=(delta / length).mean().item(),
                )
            )
            return (y, *output[1:]) if isinstance(output, tuple) else y

        with (
            patch.object(hook_utils, "rbf_kernel", kernels[tuple(data["scales"])])
            if label == "kas"
            else nullcontext()
        ):
            res = evaluate_choice_dataset(
                model,
                test,
                "answer_matching_behavior",
                [],
                [(module, output_hook)],
                system_prompt=get_caa_system_prompt(b, "neg"),
            )
        probs = [r["target_probability"] for r in res["predictions"]]
        assert len(probs) == len(rows) == 50 and all(0 <= v <= 1 for v in probs)
        assert [r["n"] for r in rows] == [r["n"] for r in prior["chars42"]["rows"]]
        data[label] = dict(probabilities=probs, displacements=rows)
    (out / path.name).write_text(json.dumps(data))
    print("MATCHED", b, layer, flush=True)
