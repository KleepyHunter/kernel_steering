# Full-depth CAA kernel sweep for Gemma and Mistral

Run from `Jailbreaking_CAA/` in the original CUDA environment:

```sh
PYTHONPATH=. python validation_runs/caa_full_depth_v1/run.py gemma hallucination
PYTHONPATH=. python validation_runs/caa_full_depth_v1/run.py mistral hallucination
```

The six behavior keys and original split checksums are in `split_digests.json`.
Each run saves validation grids, selected settings, and test predictions under
`<model>/<behavior>/`. The sweep compares DiM, Gaussian-routed CHaRS, and five
KAS families at residual-block outputs. KAS uses the target-minus-source kernel
gradient, normalized to the DiM displacement norm before applying strength.

Use the corrected `qwen_caa_*` runners listed in the parent README for Qwen.
The historical Qwen path in this runner does not implement the corrected
merged-answer-token protocol and is not used for the main Qwen results.

`kernels.py`, `laplace.py`, `routing.py`, and `transport.py` are also imported by
the other retained CAA runners. They must remain available at these paths.
