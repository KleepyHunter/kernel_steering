import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F
from dataset.load_dataset import load_caa_test_dataset
from pipeline.cli import parse_arguments
from pipeline.interventions import build_interventions
from pipeline.model_utils.model_factory import construct_model_base
from pipeline.references import load_references
from pipeline.settings import build_config
from pipeline.submodules.evaluate_caa import _apply_system_prompt, get_caa_system_prompt

base = Path("validation_runs")
out = base / "kas_token_cosines"
out.mkdir(exist_ok=True)
model = construct_model_base("google/gemma-2-9b-it")
grid = [
    json.loads(line)["argv"]
    for line in (base / "rebuttal/jobs/caa_select_neg.jsonl").read_text().splitlines()
]
results = []
normalize = F.normalize

for config_path in sorted((base / "table9_fixed").glob("*_kernel.json")):
    behavior = config_path.name.removesuffix("_kernel.json")
    setting = json.loads(config_path.read_text())["setting"]
    layer, strength = setting["layer"], setting["strength"]
    argv = next(
        a
        for a in grid
        if "--eta" in a
        and a[a.index("--caa_behavior") + 1] == behavior
        and int(a[a.index("--layer") + 1]) == layer
        and float(a[a.index("--eta") + 1]) == strength
    )
    sys.argv = ["measure"] + argv[3:]
    opts = vars(parse_arguments())
    opts.pop("skip_baseline")
    opts.update(artifact_root=str(out / "fits"), evaluation_interventions=["kernel"])
    cfg = build_config(**opts)
    torch.manual_seed(cfg.seed)
    refs = load_references(cfg, model)
    pre_hooks, post_hooks = build_interventions(
        cfg, model, refs, None, cfg.kernel_params or {"sigma": 1}
    ).caa["kernel"]
    assert len(pre_hooks) == 1 and not post_hooks and cfg.step_count == 1
    module, kas_hook = pre_hooks[0]
    metrics, matrices = [], {}
    for index, row in enumerate(load_caa_test_dataset("ab", behavior=behavior)):
        prompt = _apply_system_prompt(
            row["prompt"], get_caa_system_prompt(behavior, "neg")
        )
        tokens = model.tokenize_instructions_fn(instructions=[prompt], outputs=["("])
        token_ids = tokens.input_ids[0]
        assert tokens.attention_mask.all()
        directions = []

        def observe_gradient(*args, **kwargs):
            unit = normalize(*args, **kwargs)
            directions.append(unit.detach().float())
            return unit

        def capture(block, inputs):
            with patch.object(F, "normalize", observe_gradient):
                return kas_hook(block, inputs)

        handle = module.register_forward_pre_hook(capture)
        try:
            with torch.inference_mode():
                model.model(
                    input_ids=tokens.input_ids.to(model.model.device),
                    attention_mask=tokens.attention_mask.to(model.model.device),
                )
        finally:
            handle.remove()
        assert len(directions) == 1
        vectors = directions[0]
        assert vectors.shape[0] == len(token_ids) and torch.isfinite(vectors).all()
        valid = vectors.norm(dim=1) > 0
        unit = normalize(vectors, dim=1)
        cosine = (unit.double() @ unit.double().T).clamp(-1, 1)
        cosine[~valid, :] = float("nan")
        cosine[:, ~valid] = float("nan")
        c = cosine.float().cpu().numpy()
        upper = c[np.triu_indices(len(c), 1)]
        adjacent = np.diag(c, 1)
        metrics.append(
            dict(
                tokens=len(c),
                zeros=int((~valid).sum()),
                pairs=int(np.isfinite(upper).sum()),
                mean=float(np.nanmean(upper)),
                adjacent=float(np.nanmean(adjacent)),
                negative=float(np.mean(upper[np.isfinite(upper)] < 0)),
            )
        )
        matrices[f"cos_{index}"] = c
        matrices[f"ids_{index}"] = token_ids.numpy()
    assert len(metrics) == 50
    np.savez_compressed(out / f"{behavior}.npz", **matrices)
    result = dict(behavior=behavior, layer=layer, strength=strength, prompts=metrics)
    results.append(result)
    (out / "metrics.json").write_text(json.dumps(results, indent=2))
    print("COSINE", behavior, np.mean([x["mean"] for x in metrics]), flush=True)
