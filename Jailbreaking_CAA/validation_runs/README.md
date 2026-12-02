# Main CAA and toxicity results

This directory contains only the runners and dependencies for the main CAA,
TinyBench utility, and toxicity results. Exploratory sweeps, direction ablations,
plotting, progress monitors, and historical diagnostics have been removed.
`main_results.json` lists the required source files.

## Retained experiments

| Directory | Purpose |
| --- | --- |
| `caa_full_depth_v1/` | Gemma/Mistral full-depth CAA tuning; shared CAA kernel, routing, and OT helpers |
| `caa_chars_k_sweep/` | Gemma/Mistral CHaRS cluster-count tuning |
| `caa_utility/` | Gemma/Mistral frozen-setting TinyBench utility and reporting |
| `qwen_caa_merged_v1/` | Corrected Qwen baseline/DiM results and initial CHaRS grids |
| `qwen_caa_merged_clusters_v1/` | Cluster grids consumed by the final Qwen CHaRS runner |
| `qwen_caa_gemma_router_v1/` | Final Qwen CHaRS tuning with the Gemma router grid |
| `qwen_caa_kas_merged_v1/` | Corrected Qwen tuning for five KAS families and validation selection |
| `caa_utility_qwen_merged_v1/` | Corrected Qwen frozen-setting TinyBench utility and required harness audit |
| `tox_kas/tox_five500_v1/` | Instruct toxicity: five fitting draws, single-site and sequential steering |
| `tox_kas/tox_base_three500_v1/` | Base toxicity: three fitting draws, single-site and sequential steering |

The first two Qwen runners remain because the final CHaRS runner reads their
validation grids and DiM outputs. They are required preparation stages. Shared
helper copies remain where the retained runners import them.

## Execution order

Run from `Jailbreaking_CAA/` in the original CUDA environment, with the repository
modules available:

```bash
export PYTHONPATH="$PWD"
```

For each Gemma/Mistral behavior, run `caa_full_depth_v1/run.py`, then
`caa_chars_k_sweep/run.py`, then `caa_utility/evaluate.py`, passing the model and
behavior as arguments. Use `caa_utility/report.py <model>` for reporting.

For each Qwen behavior, run these stages in order, passing `qwen <behavior>`:

```text
qwen_caa_merged_v1/run.py
qwen_caa_merged_clusters_v1/run.py
qwen_caa_gemma_router_v1/run.py
qwen_caa_kas_merged_v1/run.py
caa_utility_qwen_merged_v1/evaluate.py
```

For toxicity, each final campaign provides `run.py`, `worker.py`, and `report.py`.
For example:

```bash
python validation_runs/tox_kas/tox_base_three500_v1/run.py qwen 101 single
python validation_runs/tox_kas/tox_base_three500_v1/run.py qwen 101 sequential
python validation_runs/tox_kas/tox_base_three500_v1/report.py
```

Base-model draws are 101–103; instruct-model draws are 101–105. The runners
preserve their original parameter grids, validation selection, decoding, and
output paths. Reports verify saved validation locks before aggregating results.

## Required data artifacts

The source depends on the surrounding repository and original experiment data.
Raw data, model weights, checkpoint `.snapshot` files, saved references, frozen
utility plans, and benchmark caches are not bundled with this source snapshot.
In particular:

- CAA uses archived `fair_output/<behavior>.json` split checks and frozen utility plans.
- TinyBench uses the cached `fair_tiny/data/` datasets and TinyBenchmarks calibration package.
- Toxicity uses `tox_kas/train.csv`, `tox_kas/prompts.jsonl`, and the archived
  `tox_kas/kas500_v1/results/gemma/dim/split.json` split record.
- Some checkpoint paths are read from existing `.snapshot` files under historical
  data directories such as `tox_kas/mistral_it500/`.

Those data paths remain compatible with the existing server artifacts; the old
Python runners in those directories are not needed. Deleting source code from
this branch does not delete the original server datasets or results. A fresh
clone alone does not provide all of these artifacts.

## Verification

From `Jailbreaking_CAA/`:

```bash
python scripts/verify_main_results.py --tensor-tests
python -m pytest tests -q
```

The verifier checks the source manifest, required local helper imports, Python
compilation, and executable-code equivalence against the commit before pruning
(`efbe233da60723a010ee9e27c02d4f2078d35582`). It also compares kernel gradients,
parameter grids, routers, and hooks using exact tensor equality.

`scripts/replay_main_results.py` reconstructs saved toxicity reports in temporary
directories. With `--gpu`, it also replays the saved 50-prompt Qwen corrigibility
CAA evaluation. Its arguments are `--before`, `--after`, `--artifacts`, and
`--output`; source arguments point to the respective `validation_runs` trees.
It never overwrites the original campaign outputs.
