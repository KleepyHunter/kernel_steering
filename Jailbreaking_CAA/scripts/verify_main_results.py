"""Check the retained main-result sources and their kernel implementations.

Run from any directory inside the repository:
    python Jailbreaking_CAA/scripts/verify_main_results.py
    python Jailbreaking_CAA/scripts/verify_main_results.py --tensor-tests

The default check needs only Python and Git. Tensor checks also require PyTorch.
GPU replay and saved-result report checks are documented in validation_runs/README.md.
"""

import argparse
import ast
import json
import subprocess
import types
from pathlib import Path


BASELINE = "efbe233da60723a010ee9e27c02d4f2078d35582"


class ExecutableTree(ast.NodeTransformer):
    """Ignore documentation and normalize imports without reordering anything."""

    def visit_Import(self, node):
        return [ast.Import(names=[alias]) for alias in node.names]

    def generic_visit(self, node):
        node = super().generic_visit(node)
        if isinstance(
            node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        ):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                node.body = node.body[1:]
        return node


def git(root, *arguments):
    return subprocess.check_output(["git", "-C", str(root), *arguments], text=True)


def executable_tree(source):
    return ast.dump(ExecutableTree().visit(ast.parse(source)), include_attributes=False)


def load_helpers(source, filename):
    """Load only the side-effect-free kernel or router helper modules."""
    module = types.ModuleType(filename)
    module.__file__ = filename
    exec(compile(source, filename, "exec"), module.__dict__)
    return module


def compare_tensors(sources):
    import torch
    import torch.nn.functional as functional

    torch.set_num_threads(2)
    generator = torch.Generator().manual_seed(20261202)
    comparisons = 0
    kernel_modules = 0
    router_modules = 0

    def exact(first, second):
        nonlocal comparisons
        torch.testing.assert_close(first, second, rtol=0, atol=0, equal_nan=True)
        comparisons += 1

    for path, original, cleaned in sources:
        if path.name not in ("kernels.py", "routing.py"):
            continue
        before = load_helpers(original, str(path) + ":before")
        after = load_helpers(cleaned, str(path) + ":after")
        if path.name == "kernels.py":
            kernel_modules += 1
            # Each implementation retains its independent autograd check.
            before.check()
            after.check()
            for dtype in (torch.float32, torch.float64):
                for width in (7, 64):
                    source = torch.randn(11, width, generator=generator, dtype=dtype)
                    target = torch.randn(13, width, generator=generator, dtype=dtype)
                    tokens = torch.randn(17, width, generator=generator, dtype=dtype)
                    old_grid = before.configs(source, target)
                    new_grid = after.configs(source, target)
                    assert old_grid == new_grid, path
                    for family, candidates in old_grid.items():
                        references = (
                            functional.normalize(target)
                            if family == "cosine"
                            else target
                        )
                        for parameters in candidates:
                            exact(
                                before.witness(tokens, references, family, parameters),
                                after.witness(tokens, references, family, parameters),
                            )
        else:
            router_modules += 1
            centers = torch.randn(4, 12, generator=generator)
            mass = torch.tensor([0.1, 0.2, 0.3, 0.4])
            state = {
                "source_centroids": centers,
                "row_masses": mass,
                "row_weighted_shifts": torch.randn(4, 12, generator=generator),
            }
            before_router = before.Router(state, "cpu")
            after_router = after.Router(state, "cpu")
            tokens = torch.randn(17, 12, generator=generator)
            grid = before.grid(centers, centers + 0.5)
            assert grid == after.grid(centers, centers + 0.5), path
            for family, candidates in grid.items():
                exact(
                    before_router.features(tokens, family),
                    after_router.features(tokens, family),
                )
                for parameters in candidates:
                    exact(
                        before_router.shift(tokens, family, parameters),
                        after_router.shift(tokens, family, parameters),
                    )
                    for output in (tokens, (tokens, "unchanged auxiliary output")):
                        first = before_router.hook(family, parameters, 0.5)(
                            None, (), output
                        )
                        second = after_router.hook(family, parameters, 0.5)(
                            None, (), output
                        )
                        if isinstance(output, tuple):
                            assert first[1:] == second[1:] == output[1:]
                            first, second = first[0], second[0]
                        exact(first, second)
            assert before_router.hook("rbf", {"scale": 1}, 0) is None
            assert after_router.hook("rbf", {"scale": 1}, 0) is None

    return {
        "kernel_modules": kernel_modules,
        "router_modules": router_modules,
        "exact_tensor_comparisons": comparisons,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", default=BASELINE)
    parser.add_argument("--tensor-tests", action="store_true")
    parser.add_argument("--output", type=Path)
    arguments = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    experiments = root / "Jailbreaking_CAA/validation_runs"
    manifest = json.loads((experiments / "main_results.json").read_text())
    required = {
        Path("Jailbreaking_CAA/validation_runs") / directory / filename
        for directory, filenames in manifest["experiments"].items()
        for filename in filenames
    }
    for path in required:
        if not (root / path).is_file():
            raise AssertionError(f"Required main-result file is missing: {path}")
    expected_python = {path for path in required if path.suffix == ".py"}
    actual_python = {path.relative_to(root) for path in experiments.rglob("*.py")}
    if expected_python != actual_python:
        raise AssertionError("Experiment sources differ from main_results.json")
    shared = experiments / "caa_full_depth_v1"
    local_modules = {
        "kernels",
        "laplace",
        "routing",
        "transport",
        "splits",
        "chars_release",
        "harness_check",
    }
    for path in expected_python:
        for node in ast.walk(ast.parse((root / path).read_text())):
            if isinstance(node, ast.ImportFrom) and node.module in local_modules:
                candidates = [
                    (root / path).parent / (node.module + ".py"),
                    shared / (node.module + ".py"),
                ]
                if not any(candidate.is_file() for candidate in candidates):
                    raise AssertionError(f"Missing local import {node.module}: {path}")
    paths = sorted(expected_python | {Path("Jailbreaking_CAA/pipeline/evaluation.py")})
    sources = []
    for name in paths:
        path = Path(name)
        if path.suffix != ".py":
            continue
        original = git(root, "show", f"{arguments.baseline}:{name}")
        cleaned = (root / path).read_text()
        if executable_tree(original) != executable_tree(cleaned):
            raise AssertionError(f"Executable code differs: {path}")
        compile(cleaned, str(path), "exec")
        sources.append((path, original, cleaned))
    result = {
        "baseline": arguments.baseline,
        "python_files_checked": len(sources),
        "executable_ast": "identical",
        "compilation": "passed",
        "main_result_python_files": len(expected_python),
        "local_import_dependencies": "present",
    }
    if arguments.tensor_tests:
        result["tensors"] = compare_tensors(sources)
    report = json.dumps(result, indent=2) + "\n"
    print(report, end="")
    if arguments.output:
        arguments.output.write_text(report)


if __name__ == "__main__":
    main()
