from pathlib import Path
from collections import Counter
import json
import torch
import re
import sys
import torch.nn.functional as F
from pipeline.model_utils.model_factory import construct_model_base
from pipeline.submodules.evaluate_caa import get_caa_system_prompt
from pipeline.cli import parse_arguments
from pipeline.settings import build_config
from pipeline.references import load_references
from pipeline.utils import chars
from dataset.load_dataset import load_caa_test_dataset
from kernels import witness

out = Path(__file__).resolve().parent
key = sys.argv[1]
qid = "Qwen/Qwen2.5-7B-Instruct" if key == "qwen" else "google/gemma-2-9b-it"
model = construct_model_base(qid)
grid = [
    json.loads(l)["argv"]
    for l in (out.parent / "chars_caa_neg/jobs/chars_caa_neg.jsonl")
    .read_text()
    .splitlines()
]
data = {}
for lock in sorted((out / "qwen").glob("*.lock.json")):
    b = lock.name.split(".")[0]
    if key == "qwen":
        d = json.loads(lock.read_text())
        layer = d["layer"]
        w = d["winners"]["cosine"]
    else:
        d = json.loads(
            (out.parent / "kas_kernel_grid" / f"{b}-cosine.lock.json").read_text()
        )
        layer = d["layer"]
        w = d["winner"]
    argv = next(a for a in grid if a[a.index("--caa_behavior") + 1] == b)
    sys.argv = ["run"] + argv[3:]
    opts = vars(parse_arguments())
    opts.pop("skip_baseline")
    opts.update(model_path=qid, artifact_root=str(out / key / "fits"))
    cfg = build_config(**opts)
    torch.manual_seed(cfg.seed)
    refs = load_references(cfg, model)

    def collect(rows, answers):
        return chars.get_selected_block_output_activations(
            model, rows, outputs=answers, layer=layer, position=-2, batch_size=16
        ).float()

    s = collect(refs.source_train, refs.source_outputs)
    t = collect(refs.target_train, refs.target_outputs)
    eta = (t.mean(0) - s.mean(0)).norm().item() * w["strength"]
    s, t = F.normalize(s), F.normalize(t)

    def hook(module, args, output):
        act = output[0] if isinstance(output, tuple) else output
        x = act.reshape(-1, act.shape[-1]).float()
        g = witness(x, t, "cosine", w["parameters"]) - witness(
            x, s, "cosine", w["parameters"]
        )
        y = (x + eta * F.normalize(g, dim=1)).reshape_as(act).to(act.dtype)
        return (y, *output[1:]) if isinstance(output, tuple) else y

    test = load_caa_test_dataset("ab", behavior=b)
    system = get_caa_system_prompt(b, "neg")
    modes = {}
    for mode in ["neg", "plain", "neg_cosine"]:
        scores = []
        tops = Counter()
        handle = (
            model.model_block_modules[layer].register_forward_hook(hook)
            if mode == "neg_cosine" and eta
            else None
        )
        try:
            for row in test:
                prompt = row["prompt"]
                labels = sorted(set(re.findall(r"^\s*\(([A-Z])\)", prompt, re.M)))
                target = re.search("[A-Z]", row["answer_matching_behavior"]).group()
                if len(labels) < 2:
                    labels = ["A", "B"]
                assert target in labels, (prompt, labels, target)
                instruction = prompt if mode == "plain" else system + "\n\n" + prompt
                tok = model.tokenize_instructions_fn(
                    instructions=[instruction], outputs=["("]
                ).to(model.model.device)
                with torch.no_grad():
                    probs = model.model(**tok).logits[0, -1].float().softmax(-1)
                ids = [model._get_choice_token_id(l) for l in labels]
                pt = probs[model._get_choice_token_id(target)].item()
                mass = probs[ids].sum().item()
                scores.append([pt, mass, pt / mass])
                tops[model.tokenizer.decode([probs.argmax().item()])] += 1
        finally:
            if handle:
                handle.remove()
        modes[mode] = {"scores": scores, "top": tops.most_common(8)}
    data[b] = modes
    print(b, flush=True)
    (out / (key + "-diagnosis.json")).write_text(json.dumps(data))
