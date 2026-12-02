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
out = base / "kas_gain_ablation"
grid = [
    json.loads(s)["argv"]
    for s in (base / "rebuttal/jobs/caa_select_neg.jsonl").read_text().splitlines()
]
model = construct_model_base("google/gemma-2-9b-it")
normalize = F.normalize
for path in sorted((base / "table9_fixed").glob("*_kernel.json")):
    behavior = path.name.removesuffix("_kernel.json")
    native = json.loads(path.read_text())
    act = json.loads(path.with_name(behavior + "_actadd.json").read_text())
    layer, eta = native["setting"]["layer"], native["setting"]["strength"]
    aa = act["setting"]["strength"]
    argv = next(
        a
        for a in grid
        if "--eta" in a
        and a[a.index("--caa_behavior") + 1] == behavior
        and int(a[a.index("--layer") + 1]) == layer
        and float(a[a.index("--eta") + 1]) == eta
    )
    sys.argv = ["ablate"] + argv[3:]
    opts = vars(parse_arguments())
    opts.pop("skip_baseline")
    opts.update(
        artifact_root=str(out / "fits"), evaluation_interventions=["kernel", "actadd"]
    )
    cfg = build_config(**opts)
    torch.manual_seed(cfg.seed)
    refs = load_references(cfg, model)
    hooks = build_interventions(cfg, model, refs, None, {"sigma": 1}).caa
    module, kas = hooks["kernel"][0][0]
    raw = inspect.getclosurevars(hooks["actadd"][0][0][1]).nonlocals["vector"]
    dtype = inspect.getclosurevars(kas).nonlocals["source"].dtype
    system = get_caa_system_prompt(behavior, "neg")
    test = load_caa_test_dataset("ab", behavior=behavior)

    def score(data, hook):
        return evaluate_choice_dataset(
            model,
            data,
            "answer_matching_behavior",
            [(module, hook)],
            [],
            system_prompt=system,
        )

    prompt_means = []

    def capture(block, inputs):
        def observe(*args, **kwargs):
            d = normalize(*args, **kwargs)
            prompt_means.append(d.detach().float().mean(dim=0))
            return d

        with patch.object(F, "normalize", observe):
            return kas(block, inputs)

    # Summarize original per-token directions within this complete prompt.
    def single_prompt(block, inputs):
        def shared(*args, **kwargs):
            unit = normalize(*args, **kwargs)
            return normalize(unit.float().mean(dim=0), dim=0).to(unit).expand_as(unit)

        with patch.object(F, "normalize", shared):
            return kas(block, inputs)

    score(refs.caa_validation_dataset, capture)
    assert len(prompt_means) == 50
    fixed = normalize(torch.stack(prompt_means).mean(dim=0), dim=0)
    rawunit = normalize(raw.to(fixed).float(), dim=0)

    def replace_direction(direction):
        def hook(block, inputs):
            x = inputs[0]
            work = x.to(torch.promote_types(dtype, x.dtype))
            return ((work + eta * direction.to(work)).to(x.dtype), *inputs[1:])

        return hook

    def probs(results):
        assert [x["prompt"] for x in results["predictions"]] == [
            x["prompt"] for x in native["predictions"]
        ]
        return [x["target_probability"] for x in results["predictions"]]

    results = {}
    results["one_direction_per_prompt"] = probs(score(test, single_prompt))
    norm = raw.float().norm().item()
    results["matched_actadd_native_math"] = probs(
        score(test, get_activation_addition_input_pre_hook(raw, eta / norm))
    )

    def original_length(block, inputs):
        x = inputs[0]
        work = x.to(torch.promote_types(dtype, x.dtype))
        return ((work + aa * norm * rawunit.to(work)).to(x.dtype), *inputs[1:])

    results["original_length_matched_math"] = probs(score(test, original_length))
    (out / (behavior + "_controls.json")).write_text(json.dumps(results))
    print(
        "CONTROL",
        behavior,
        {k: round(100 * np.mean(v), 3) for k, v in results.items()},
        flush=True,
    )
