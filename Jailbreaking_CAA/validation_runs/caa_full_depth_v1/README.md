# Full-depth CAA kernel sweep

From `Jailbreaking_CAA/`, on a CUDA machine with PyTorch, Triton, Transformers 4.57.6, SciPy, scikit-learn and checkpoint access, run:

```sh
PYTHONPATH=. python validation_runs/caa_full_depth_v1/run.py gemma hallucination
```

The model argument accepts `gemma`, `qwen` or `mistral`. The six behavior keys and checksums for the original splits are in `split_digests.json`. Each run saves validation grids, selected settings and test predictions under the model and behavior directory. After completing all three models and six behaviors, run `python validation_runs/caa_full_depth_v1/report.py` for the tables.

The sweep compares DiM, Gaussian-routed CHaRS and five KAS kernels at matched residual block outputs. Each kernel uses the target-minus-source gradient normalized to the DiM displacement norm before applying the strength. To check the PyTorch kernel gradients against autograd, run `python -c 'from kernels import check; check()'` from this directory.
