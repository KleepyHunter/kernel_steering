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
out = base / "displacement"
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

from pipeline.utils import chars
from contextlib import nullcontext


def load(path):
    return json.loads(path.read_text())


def activation(x):
    return x[0] if isinstance(x, tuple) else x


for path in sorted((base / "kas_three_grid").glob("*.json")):
    mix = load(path)
    behavior = mix["behavior"]
    test = load_caa_test_dataset("ab", behavior=behavior)
    assert [r["prompt"] for r in test] == mix["test_prompts"]
    data = {}
    for method in ["actadd", "kas", "chars42", "chars43", "chars44"]:
        patcher = nullcontext()
        post = method.startswith("chars")
        if post:
            seed = int(method[-2:])
            chars.CHARS_KMEANS_SEED = seed
            folder = base / (
                "chars_comparison" if seed == 42 else f"chars_3seed/{seed}"
            )
            run = load(folder / path.name)
            layer = run["winner"]["layer"]
            statepaths = [
                f
                for f in (folder / "fits").rglob("chars_state.pt")
                if f"layer-{layer}" in f.parts and f"caa_behavior-{behavior}" in f.parts
            ]
            assert len(statepaths) == 1
            state = torch.load(statepaths[0], weights_only=True, map_location="cpu")
            assert state["state_fingerprint"] == run["state_fingerprints"][str(layer)]
            hook = chars.get_chars_output_hook(state, alpha=run["winner"]["alpha"])
            expected = run["test_probabilities"]
        else:
            is_kas = method == "kas"
            act = load(base / "table9_fixed" / (behavior + "_actadd.json"))
            layer = mix["layer"] if is_kas else act["setting"]["layer"]
            eta = mix["eta"] if is_kas else act["setting"]["strength"]
            argv = next(
                a
                for a in grid
                if "--eta" in a
                and a[a.index("--caa_behavior") + 1] == behavior
                and int(a[a.index("--layer") + 1]) == layer
            )
            sys.argv = ["measure"] + argv[3:]
            opts = vars(parse_arguments())
            opts.pop("skip_baseline")
            opts.update(
                artifact_root=str(out / "fits"),
                eta=eta,
                evaluation_interventions=["kernel" if is_kas else "actadd"],
            )
            cfg = build_config(**opts)
            torch.manual_seed(cfg.seed)
            refs = load_references(cfg, model)
            pre = build_interventions(cfg, model, refs, None, {"sigma": 1}).caa[
                "kernel" if is_kas else "actadd"
            ][0]
            hook = pre[0][1]
            expected = (
                mix["test_probabilities"]
                if is_kas
                else [r["target_probability"] for r in act["predictions"]]
            )
            if is_kas:
                patcher = patch.object(
                    hook_utils, "rbf_kernel", kernels[tuple(mix["winner"]["scales"])]
                )
        rows = []

        def measured(*args):
            before = activation(args[-1]).detach().float().clone()
            after = hook(*args)
            delta = (activation(after).float() - before).norm(dim=-1)
            length = before.norm(dim=-1)
            assert (
                before.shape[0] == 1
                and (length > 0).all()
                and torch.isfinite(delta).all()
            )
            rows.append(
                dict(
                    n=delta.numel(),
                    mean=delta.mean().item(),
                    relative=(delta / length).mean().item(),
                    last=delta[0, -1].item(),
                    zeros=int((delta == 0).sum()),
                )
            )
            return after

        wrapped = [(model.model_block_modules[layer], measured)]
        with patcher:
            result = evaluate_choice_dataset(
                model,
                test,
                "answer_matching_behavior",
                [] if post else wrapped,
                wrapped if post else [],
                system_prompt=get_caa_system_prompt(behavior, "neg"),
            )
        probs = [r["target_probability"] for r in result["predictions"]]
        assert len(rows) == len(probs) == 50
        data[method] = dict(
            layer=layer,
            rows=rows,
            max_score_diff=max(abs(x - y) for x, y in zip(probs, expected)),
        )
        print("MEASURED", behavior, method, data[method]["max_score_diff"], flush=True)
    (out / path.name).write_text(json.dumps(data))
