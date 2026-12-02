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
out = base / "kas_three_grid"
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

    single = json.loads((base / "kas_single_grid" / (behavior + ".json")).read_text())
    assert single["validation_prompts"] == [x["prompt"] for x in valid]
    eta = single["winner"]["eta"]

    def evaluate(data, values):
        hook = hook_utils.get_kernelized_steering_input_pre_hook(
            source=state["source"],
            target=state["target"],
            kernel_type="rbf",
            kernel_params={"sigma": median},
            eta=eta,
            lambda_reg=0,
            step_count=1,
            prompt_only=False,
        )
        with patch.object(hook_utils, "rbf_kernel", kernels[tuple(values)]):
            result = score(data, hook)
        probs = [x["target_probability"] for x in result["predictions"]]
        assert len(probs) == len(data) == 50 and all(0 <= v <= 1 for v in probs)
        return probs

    journal = out / (behavior + ".jsonl")
    records = (
        [json.loads(line) for line in journal.read_text().splitlines()]
        if journal.exists()
        else []
    )
    assert [tuple(x["scales"]) for x in records] == candidate_scales[: len(records)]
    for values in candidate_scales[len(records) :]:
        probs = evaluate(valid, values)
        record = dict(
            scales=values, validation=float(np.mean(probs)), probabilities=probs
        )
        records.append(record)
        with journal.open("a") as f:
            f.write(json.dumps(record) + "\n")
    winner = max(records, key=lambda row: row["validation"])
    preds = evaluate(test, winner["scales"])
    assert single["test_prompts"] == [x["prompt"] for x in test]
    results = dict(
        behavior=behavior,
        layer=layer,
        median=median,
        eta=eta,
        grid=records,
        winner=winner,
        test_probabilities=preds,
        single_validation=single["winner"]["validation"],
        single_test=single["test_probabilities"],
        validation_prompts=single["validation_prompts"],
        test_prompts=single["test_prompts"],
    )
    (out / (behavior + ".json")).write_text(json.dumps(results))
    print(
        "WINNER",
        behavior,
        winner["scales"],
        eta,
        winner["validation"],
        np.mean(preds),
        flush=True,
    )
