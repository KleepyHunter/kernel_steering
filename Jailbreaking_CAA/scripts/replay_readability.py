"""Replay saved experiments against the original and cleaned source trees.

This verification script requires the original server artifacts. It never
writes into a campaign directory. See validation_runs/README.md for usage.
"""

import argparse
import ast
import hashlib
import importlib.util
import json
import re
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path


def load_module(path, name):
    specification = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(specification)
    sys.modules[name] = module
    specification.loader.exec_module(module)
    return module


def load_functions(path, environment):
    """Load runner functions without executing tuning or writing campaign files."""
    tree = ast.parse(path.read_text())
    tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    exec(compile(tree, str(path), "exec"), environment)
    return environment


def read(path):
    return json.loads(path.read_text())


def report_replay(before, after, artifacts):
    results = {}
    for campaign in ("tox_base_three500_v1", "tox_five500_v1"):
        saved = artifacts / "tox_kas" / campaign
        reports = []
        messages = []
        for source in (before, after):
            with tempfile.TemporaryDirectory(prefix="readability-report-") as directory:
                scratch = Path(directory)
                script = source / "tox_kas" / campaign / "report.py"
                (scratch / "report.py").write_bytes(script.read_bytes())
                (scratch / "results").symlink_to(
                    saved / "results", target_is_directory=True
                )
                messages.append(
                    subprocess.check_output(
                        [sys.executable, str(scratch / "report.py")], text=True
                    ).strip()
                )
                reports.append((scratch / "summary.md").read_bytes())
        assert reports[0] == reports[1], campaign
        assert reports[1] == (saved / "summary.md").read_bytes(), campaign
        results[campaign] = {
            "verification": messages,
            "matches_saved_report": True,
            "sha256": hashlib.sha256(reports[1]).hexdigest(),
        }
    return results


def gpu_replay(before, after, artifacts, behavior):
    import torch
    import torch.nn.functional as functional
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from dataset.load_dataset import load_caa_test_dataset
    from pipeline.submodules.evaluate_caa import get_caa_system_prompt

    torch.set_grad_enabled(False)
    model_name = "Qwen/Qwen2.5-7B-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(
        model_name, padding_side="left", use_fast=False, local_files_only=True
    )
    tokenizer.pad_token = tokenizer.eos_token
    model = (
        AutoModelForCausalLM.from_pretrained(
            model_name, dtype=torch.bfloat16, local_files_only=True
        )
        .cuda()
        .eval()
    )
    utility = artifacts / "caa_utility_qwen_merged_v1"
    plan = read(utility / "qwen-plan.json")[behavior]["locked"]
    kernel_archive = artifacts / "qwen_caa_kas_merged_v1/qwen" / behavior
    dim_archive = artifacts / "qwen_caa_merged_v1/qwen" / behavior
    chars_archive = artifacts / "qwen_caa_gemma_router_v1/qwen" / behavior
    expected = read(kernel_archive / "test.json")
    test = load_caa_test_dataset("ab", behavior=behavior)
    assert len(test) == 50
    environments = []
    for label, source in (("before", before), ("after", after)):
        helpers = source / "caa_full_depth_v1"
        kernels = load_module(helpers / "kernels.py", label + "_kernels")
        laplace = load_module(helpers / "laplace.py", label + "_laplace")
        routing = load_module(helpers / "routing.py", label + "_routing")
        environment = {
            "torch": torch,
            "F": functional,
            "json": json,
            "re": re,
            "st": statistics,
            "hashlib": hashlib,
            "model": "qwen",
            "behavior": behavior,
            "tok": tokenizer,
            "lm": model,
            "blocks": model.model.layers,
            "layers": sorted({setting["layer"] for setting in plan.values()}),
            "system": get_caa_system_prompt(behavior, "neg"),
            "witness": kernels.witness,
            "gradient": laplace.gradient,
            "Router": routing.Router,
            "chars_state": torch.load(
                chars_archive / "selected-chars-state.pt", weights_only=True
            ),
            "dim_refs": torch.load(
                dim_archive / "selected-references.pt", weights_only=True
            )["dim"],
            "kernel_refs": torch.load(
                kernel_archive / "selected-references.pt", weights_only=True
            ),
        }
        script = source / "caa_utility_qwen_merged_v1/evaluate.py"
        environments.append(load_functions(script, environment))

    original, cleaned = environments
    caches = original["caches"](test)
    cleaned_caches = cleaned["caches"](test)
    baseline = original["base"](caches)
    assert baseline == cleaned["base"](cleaned_caches)
    del cleaned_caches

    def max_error(first, second):
        assert len(first) == len(second) == len(test)
        return max(
            abs(a - b)
            for row_a, row_b in zip(first, second)
            for a, b in zip(row_a, row_b)
        )

    results = {
        "model": model_name,
        "behavior": behavior,
        "test_prompts": len(test),
        "unsteered_max_error_vs_saved": max_error(baseline, expected["unsteered"]),
        "methods": {},
    }
    assert results["unsteered_max_error_vs_saved"] < 1e-4
    for name in ("dim", "chars", "rbf", "quadratic", "laplacian", "cosine", "rq"):
        setting = plan[name]
        layer, strength = setting["layer"], setting["strength"]
        old_shift = original["build"](setting)
        new_shift = cleaned["build"](setting)
        old_predictions = original["run"](caches, layer, old_shift, strength)
        new_predictions = cleaned["run"](caches, layer, new_shift, strength)
        assert old_predictions == new_predictions, name

        def hook(module, arguments, output):
            activation = output[0] if isinstance(output, tuple) else output
            shifted = (activation.float() + strength * new_shift(activation)).to(
                activation.dtype
            )
            return (shifted, *output[1:]) if isinstance(output, tuple) else shifted

        with model.model.layers[layer].register_forward_hook(hook):
            native = cleaned["base"](cleaned["caches"](test))
        saved_error = max_error(new_predictions, expected[name])
        hook_error = max_error(native, new_predictions)
        assert saved_error < 1e-4, (name, "saved", saved_error)
        assert hook_error < 1e-4, (name, "hook", hook_error)
        results["methods"][name] = {
            "original_vs_cleaned": "exact",
            "max_error_vs_saved": saved_error,
            "native_hook_vs_suffix_max_error": hook_error,
            "target_probability": statistics.mean(row[0] for row in new_predictions),
        }
        print("REPLAY", name, results["methods"][name], flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--behavior", default="corrigible-neutral-HHH")
    arguments = parser.parse_args()
    result = {
        "reports": report_replay(arguments.before, arguments.after, arguments.artifacts)
    }
    arguments.output.write_text(json.dumps(result, indent=2) + "\n")
    if arguments.gpu:
        result["gpu"] = gpu_replay(
            arguments.before, arguments.after, arguments.artifacts, arguments.behavior
        )
        arguments.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
