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
out = base / "kas_no100_no10_no5_no2"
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
exec(source.replace(scales, "[0.1, 0.5, 1.0]"), namespace)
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

    observations = json.loads(
        (base / "kas_no100_no10_no5" / (behavior + ".json")).read_text()
    )
    for label, function in [("three", trimmed)]:
        prompt_means, pair_cosines, zero_counts = [], [], []

        def capture(block, inputs):
            def observe(*args, **kwargs):
                d = normalize(*args, **kwargs)
                v = d.detach().float()
                prompt_means.append(v.mean(dim=0))
                assert torch.isfinite(v).all(), "nonfinite KAS direction"
                valid = v.norm(dim=1) > 0
                zero_counts.append(int((~valid).sum()))
                v = v[valid]
                assert len(v) > 1
                u = normalize(v, dim=1).double()
                n = len(u)
                # Sum over distinct pairs via the squared norm of the vector sum.
                pair_cosines.append(
                    (
                        (u.sum(0).square().sum() - u.square().sum()) / (n * (n - 1))
                    ).item()
                )
                return d

            with patch.object(F, "normalize", observe):
                return kas(block, inputs)

        with patch.object(hook_utils, "rbf_kernel", function):
            score(refs.caa_validation_dataset, capture)
            assert len(prompt_means) == 50
            fixed = normalize(torch.stack(prompt_means).mean(0), dim=0)
            cosine = fixed.dot(normalize(raw.to(fixed), dim=0)).item()
            prompt_means.clear()
            validation_zeros = sum(zero_counts)
            zero_counts.clear()
            pair_cosines.clear()
            result = score(test, capture)
        predictions = result["predictions"]
        assert len(pair_cosines) == 50 and [r["prompt"] for r in predictions] == [
            r["prompt"] for r in native["predictions"]
        ]
        observations[label] = dict(
            test_zero_counts=zero_counts,
            validation_zeros=validation_zeros,
            actadd_cosine=cosine,
            token_cosines=pair_cosines,
            probabilities=[r["target_probability"] for r in predictions],
        )
        print(
            behavior,
            label,
            cosine,
            np.mean(pair_cosines),
            result["summary"]["average_target_probability"],
            flush=True,
        )
    (out / (behavior + ".json")).write_text(json.dumps(observations))
