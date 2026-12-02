# CAA and toxicity experiment scripts

This directory preserves the experiment-by-experiment source layout used for
the CAA and toxicity studies. Run scripts from `Jailbreaking_CAA/`, with that
directory on `PYTHONPATH`. These scripts depend on the surrounding repository;
they are not a standalone package.

## Where to start

| Experiment | Directory | Main entry point |
| --- | --- | --- |
| Gemma and Mistral CAA kernel sweeps | `caa_full_depth_v1/` | `run.py` |
| CAA CHaRS cluster-count sweep | `caa_chars_k_sweep/` | `run.py` |
| Qwen answer-token diagnostic | `qwen_caa_token_audit/` | `audit.py` |
| Qwen CAA DiM with corrected answer tokens | `qwen_caa_merged_v1/` | `run.py` |
| Qwen CAA CHaRS using the Gemma router grid | `qwen_caa_gemma_router_v1/` | `run.py` |
| Qwen CAA five-family KAS sweep | `qwen_caa_kas_merged_v1/` | `run.py` |
| Gemma and Mistral TinyBench utility | `caa_utility/` | `evaluate.py` |
| Corrected Qwen TinyBench utility | `caa_utility_qwen_merged_v1/` | `evaluate.py` |
| Instruct-model toxicity, five fitting draws | `tox_kas/tox_five500_v1/` | `run.py`, `report.py` |
| Base-model toxicity, three fitting draws | `tox_kas/tox_base_three500_v1/` | `run.py`, `report.py` |
| Base-model direction-shuffling ablation | `tox_kas/base_shuffle_locked_v1/` | `run.py` |
| Qwen Laplacian direction ablations | `tox_kas/qwen_lap_*/` | `run.py` |

Other directories retain earlier sweeps, controls, and analyses. This readability
pass does not reorganize them or change which experiment a script implements.

## Kernel helpers

`caa_full_depth_v1/kernels.py` implements the gradients and parameter grids for
Gaussian RBF (`rbf`), quadratic (`quadratic`), L1 Laplacian (`laplacian`), cosine
RBF (`cosine`), and rational quadratic (`rq`). A call to `witness` computes the
gradient against one reference set. KAS subtracts the source gradient from the
target gradient; the runner then applies normalization and steering strength.

`laplace.py` contains the tiled Triton implementation of the Laplacian gradient.
`routing.py` implements mixtures of CHaRS cluster shifts after OT coupling.
Historical campaigns retain their own helper copies so that this pass preserves
their import paths and experiment behavior.

## Data and execution

The Git snapshot includes source code, not the complete server artifacts.
Depending on the campaign, scripts also need checkpoint snapshot paths, cached
datasets, split fingerprints, validation grids, frozen settings, reference
tensors, and previous campaign outputs. A fresh clone alone is insufficient
for every historical script. Generated artifacts remain excluded by the
repository's `validation_runs` ignore rule; already tracked source files are
still versioned normally.

For example, with the original environment and artifacts available:

```bash
cd Jailbreaking_CAA
export PYTHONPATH="$PWD"
python validation_runs/qwen_caa_kas_merged_v1/run.py qwen corrigible-neutral-HHH
python validation_runs/tox_kas/tox_base_three500_v1/run.py qwen 101 single
```

Some older ablations load a prefix of another runner by splitting its source at
an exact string. Those boundary lines are explicitly marked with `# fmt: off`
and `# fmt: on`. Their spelling must stay intact until that loading mechanism is
replaced in a separate change.

## Readability verification

The reference commit before cleanup is
`d4e6ad0e353166148b6bc383d83bbbb8a2b7bd7c`. The cleanup expands compound lines,
separates imports without sorting them, adds spacing, and documents kernel
shapes and evaluation behavior. It preserves executable statements, constants,
operation order, filenames, and public function signatures.

From `Jailbreaking_CAA/`, run:

```bash
# Standard-library check of all 165 original Python files and source boundaries.
python scripts/verify_experiment_readability.py

# Also compare kernel gradients, parameter grids, routers, and output hooks.
python scripts/verify_experiment_readability.py --tensor-tests

# Existing repository regression suite, using Python 3.11 or newer.
python -m pytest tests -q
```

The source comparison ignores locations and docstrings, and expands multi-module
imports in their original order. It does not ignore executable changes. Tensor
comparisons require exact equality, and each kernel helper also runs its existing
analytical-gradient check against autograd.

Server replay scripts require both source trees and the original saved artifacts.
Prepare an original tree without changing the current checkout:

```bash
mkdir -p /tmp/steering-original
git -C .. archive d4e6ad0e353166148b6bc383d83bbbb8a2b7bd7c \
  Jailbreaking_CAA/validation_runs | tar -x -C /tmp/steering-original
```

Then, from `Jailbreaking_CAA/`, set `CAA_ARTIFACTS` to the original server's
`Jailbreaking_CAA/validation_runs` directory and run:

```bash
python scripts/replay_readability.py \
  --before /tmp/steering-original/Jailbreaking_CAA/validation_runs \
  --after "$PWD/validation_runs" --artifacts "$CAA_ARTIFACTS" \
  --output /tmp/caa-readability-replay.json --gpu

```

The replay script reconstructs both toxicity reports in temporary directories
and compares their bytes with the saved reports. With `--gpu`, it also replays
all 50 held-out Qwen instruct corrigibility prompts with unsteered, DiM, CHaRS,
and all five KAS families, comparing original code, cleaned code, saved results,
and native steering hooks.

The replay script does not overwrite the original campaign outputs.

These are focused replay checks, not a rerun of every hyperparameter search,
all toxicity generations, or the full TinyBench evaluation.

## Verified on 2026-12-02

| Check | Result |
| --- | --- |
| Original executable structure and compilation | All 165 Python files passed |
| Literal boundaries used by source-loading ablations | All 8 passed |
| Kernel and router tensors | 1,845 exact comparisons passed |
| Existing regression suite, Python 3.11.18 | 55 tests and 9 subtests passed |
| Base toxicity report, three draws | 18 model/draw/placement runs rechecked; report bytes identical |
| Instruct toxicity report, five draws | 30 model/draw/placement runs rechecked; report bytes identical |
| Qwen instruct corrigibility, all 50 test prompts | Unsteered, DiM, CHaRS, and five KAS families exactly match saved probabilities |
| Native steering hooks versus cached suffix replay | Exact agreement for all seven steering methods |

The GPU replay used `nvcr.io/nvidia/pytorch:26.01-py3`, Transformers 4.57.6,
Accelerate 1.13.0, and the original saved references and settings. The detailed
results are in `readability_verification.json`.

An additional fresh toxicity-generation replay could not be completed because
of container-registry and cluster-scheduling failures; its queued trials were
disabled. Toxicity verification here reconstructs saved reports and checks
unchanged executable code and kernel outputs. It does not claim new toxicity
generation or a fresh tuning sweep.
