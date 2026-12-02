from pathlib import Path
from collections import defaultdict
import sys
import json
import statistics
import torch
from dataset.load_dataset import load_caa_test_dataset
from pipeline.cli import parse_arguments
from pipeline.settings import build_config
from pipeline.references import load_references
from pipeline.interventions import generate_and_save_chars_state
from pipeline.model_utils.model_factory import construct_model_base
from pipeline.submodules.evaluate_caa import (
    evaluate_choice_dataset,
    get_caa_system_prompt,
)
from pipeline.utils.chars import get_chars_output_hook
from pipeline.validation_selection import CAA_STRENGTHS, CAA_LAYERS

base = Path("validation_runs")
import pipeline.utils.chars as chars

seed = int(sys.argv[1])
chars.CHARS_KMEANS_SEED = seed
assert chars.chars_recipe()["kmeans"]["seed"] == seed
out = base / "chars_3seed" / str(seed)
out.mkdir(exist_ok=True)
jobs = defaultdict(dict)
for s in (base / "chars_caa_neg/jobs/chars_caa_neg.jsonl").read_text().splitlines():
    args = json.loads(s)["argv"]
    behavior = args[args.index("--caa_behavior") + 1]
    jobs[behavior][
        int(args[args.index("--layer") + 1]),
        float(args[args.index("--chars_alpha") + 1]),
    ] = args
model = construct_model_base("google/gemma-2-9b-it")
for behavior, grid in jobs.items():
    if (out / (behavior + ".json")).exists():
        continue
    assert set(grid) == {
        (layer, alpha) for layer in CAA_LAYERS for alpha in CAA_STRENGTHS
    }
    system = get_caa_system_prompt(behavior, "neg")
    records = []
    states = {}

    def evaluate(data, layer, alpha):
        state = states[layer]
        hook = get_chars_output_hook(state, alpha=alpha, prompt_only=False)
        res = evaluate_choice_dataset(
            model,
            data,
            "answer_matching_behavior",
            [],
            [(model.model_block_modules[layer], hook)],
            system_prompt=system,
        )
        probs = [x["target_probability"] for x in res["predictions"]]
        assert len(probs) == 50 and all(0 <= x <= 1 for x in probs)
        assert [x["prompt"] for x in res["predictions"]] == [x["prompt"] for x in data]
        return probs

    for layer in CAA_LAYERS:
        sys.argv = ["run"] + grid[layer, 0][3:]
        opts = vars(parse_arguments())
        opts.pop("skip_baseline")
        opts.update(artifact_root=str(out / "fits"), chars_state_path=None)
        cfg = build_config(**opts)
        torch.manual_seed(cfg.seed)
        refs = load_references(cfg, model)
        states[layer] = generate_and_save_chars_state(
            cfg,
            model,
            refs.target_train,
            refs.source_train,
            target_outputs=refs.target_outputs,
            source_outputs=refs.source_outputs,
            reference_split_fingerprints=refs.split_fingerprints,
        )
        valid = refs.caa_validation_dataset
        for alpha in CAA_STRENGTHS:
            preds = evaluate(valid, layer, alpha)
            records.append(
                dict(
                    layer=layer,
                    alpha=alpha,
                    validation=statistics.mean(preds),
                    probabilities=preds,
                )
            )
        print("LAYER", behavior, layer, flush=True)
    winner = min(records, key=lambda x: (-x["validation"], x["alpha"], x["layer"]))
    test = load_caa_test_dataset("ab", behavior=behavior)
    assert not ({x["prompt"] for x in test} & {x["prompt"] for x in valid})
    probs = evaluate(test, winner["layer"], winner["alpha"])
    mix = json.loads((base / "kas_three_grid" / (behavior + ".json")).read_text())
    assert mix["test_prompts"] == [x["prompt"] for x in test] and mix[
        "validation_prompts"
    ] == [x["prompt"] for x in valid]
    result = dict(
        behavior=behavior,
        seed=seed,
        split_seed=cfg.split_seed,
        k=cfg.chars_clusters,
        grid=records,
        winner=winner,
        test_prompts=mix["test_prompts"],
        validation_prompts=mix["validation_prompts"],
        test_probabilities=probs,
        kas=mix["test_probabilities"],
        state_fingerprints={l: s["state_fingerprint"] for l, s in states.items()},
    )
    for key, path in [
        ("actadd", base / "table9_fixed" / (behavior + "_actadd.json")),
        ("unsteered", base / "unsteered_check" / (behavior + ".json")),
    ]:
        rows = json.loads(path.read_text())["predictions"]
        assert [r["prompt"] for r in rows] == result["test_prompts"]
        result[key] = [r["target_probability"] for r in rows]
    (out / (behavior + ".json")).write_text(json.dumps(result))
    print(
        "WINNER",
        behavior,
        winner["layer"],
        winner["alpha"],
        winner["validation"],
        statistics.mean(probs),
        flush=True,
    )
