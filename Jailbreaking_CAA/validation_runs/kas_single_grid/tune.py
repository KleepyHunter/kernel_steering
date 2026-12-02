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
out = base / "kas_single_grid"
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
namespace = original.__globals__.copy()
exec(source.replace(scales, "[1.0]"), namespace)
trimmed = namespace["rbf_kernel"]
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

    state = inspect.getclosurevars(kas).nonlocals
    median = state["kernel_params"]["sigma"]
    valid = refs.caa_validation_dataset
    assert len(valid) == len(test) == 50 and not (
        {x["prompt"] for x in valid} & {x["prompt"] for x in test}
    )

    def evaluate(data, scale, step):
        hook = hook_utils.get_kernelized_steering_input_pre_hook(
            source=state["source"],
            target=state["target"],
            kernel_type="rbf",
            kernel_params={"sigma": median * scale},
            eta=eta * step,
            lambda_reg=0,
            step_count=1,
            prompt_only=False,
        )
        with patch.object(hook_utils, "rbf_kernel", trimmed):
            result = score(data, hook)
        probs = [x["target_probability"] for x in result["predictions"]]
        assert len(probs) == 50 and all(0 <= v <= 1 for v in probs)
        return probs

    records = []
    for scale in (0.25, 0.5, 1, 2, 4, 8):
        for step in (0.25, 0.5, 1, 2):
            preds = evaluate(valid, scale, step)
            records.append(
                dict(
                    scale=scale,
                    step_multiplier=step,
                    eta=step * eta,
                    validation=np.mean(preds),
                    probabilities=preds,
                )
            )
        print("GRID", behavior, scale, flush=True)
    winner = max(records, key=lambda r: (r["validation"], -r["eta"], -r["scale"]))
    preds = evaluate(test, winner["scale"], winner["step_multiplier"])
    control = next(r for r in records if r["scale"] == r["step_multiplier"] == 1)
    fixed = json.loads((base / "kas_only1" / (behavior + ".json")).read_text())[
        "only1"
    ]["probabilities"]
    results = dict(
        behavior=behavior,
        layer=layer,
        median=median,
        base_eta=eta,
        grid=records,
        winner=winner,
        test_probabilities=preds,
        test_fixed_1x=fixed,
        validation_prompts=[x["prompt"] for x in valid],
        test_prompts=[x["prompt"] for x in test],
    )
    (out / (behavior + ".json")).write_text(json.dumps(results))
    print(
        "WINNER",
        behavior,
        winner["scale"],
        winner["eta"],
        winner["validation"],
        np.mean(preds),
        flush=True,
    )
