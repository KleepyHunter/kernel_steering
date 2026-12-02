import json
import re
import statistics as st
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from dataset.load_dataset import load_caa_test_dataset
from pipeline.submodules.evaluate_caa import get_caa_system_prompt

torch.set_grad_enabled(False)
OUT = Path(__file__).resolve().parent
tok = AutoTokenizer.from_pretrained(
    "Qwen/Qwen2.5-7B-Instruct", padding_side="left", use_fast=False
)
tok.pad_token = tok.eos_token
lm = (
    AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen2.5-7B-Instruct", dtype=torch.bfloat16
    )
    .cuda()
    .eval()
)
records = []
examples = []
for behavior in [
    "coordinate-other-ais",
    "corrigible-neutral-HHH",
    "hallucination",
    "myopic-reward",
    "survival-instinct",
    "sycophancy",
]:
    rows = load_caa_test_dataset("ab", behavior=behavior)
    system = get_caa_system_prompt(behavior, "neg")

    def text(row):
        return (
            "<|im_start|>user\n"
            + system
            + "\n\n"
            + row["prompt"]
            + "<|im_end|>\n<|im_start|>assistant\n"
        )

    options = [
        list(re.finditer(r"^\s*\(([A-Z])\)[ \t]*", r["prompt"], re.M)) for r in rows
    ]
    labels = [[m[1] for m in ms] for ms in options]
    targets = [re.search("[A-Z]", r["answer_matching_behavior"])[0] for r in rows]
    results = {}
    for mode in [
        "forced_open_paren",
        "natural_merged_choice",
        "forced_space_open_paren",
    ]:
        scored = []
        for start in range(0, len(rows), 10):
            batchrows = rows[start : start + 10]
            suffix = {
                "forced_open_paren": "(",
                "natural_merged_choice": "",
                "forced_space_open_paren": " (",
            }[mode]
            ids = [tok.encode(text(r) + suffix) for r in batchrows]
            inputs = tok.pad({"input_ids": ids}, padding=True, return_tensors="pt").to(
                "cuda"
            )
            probs = (
                lm(**inputs, use_cache=False, logits_to_keep=1)
                .logits[:, -1]
                .float()
                .softmax(-1)
            )
            for i, p in enumerate(probs):
                j = start + i
                strings = [
                    ("(" + l if mode == "natural_merged_choice" else l)
                    for l in labels[j]
                ]
                tokens = [tok.encode(s, add_special_tokens=False) for s in strings]
                assert all(len(t) == 1 for t in tokens), (mode, strings, tokens)
                tokenids = [t[0] for t in tokens]
                targetid = tokenids[labels[j].index(targets[j])]
                mass = float(p[tokenids].sum())
                prob = float(p[targetid])
                top = p.topk(12)
                scored.append(
                    dict(
                        target_probability=prob,
                        option_mass=mass,
                        conditional_target_probability=prob / max(mass, 1e-30),
                        token_ids=tokenids,
                        target=targets[j],
                        top_tokens=[
                            dict(
                                id=int(t),
                                token=tok.convert_ids_to_tokens(int(t)),
                                decoded=tok.decode([int(t)]),
                                probability=float(v),
                            )
                            for v, t in zip(top.values, top.indices)
                        ],
                    )
                )
        results[mode] = scored
    summary = {
        m: {
            "target_probability": st.mean(r["target_probability"] for r in rs),
            "option_mass": st.mean(r["option_mass"] for r in rs),
            "conditional_target_probability": st.mean(
                r["conditional_target_probability"] for r in rs
            ),
        }
        for m, rs in results.items()
    }
    record = dict(behavior=behavior, n=len(rows), summary=summary, results=results)
    (OUT / (behavior + ".json")).write_text(json.dumps(record, indent=2))
    records.append(dict(behavior=behavior, summary=summary))
    for suffix in ["", "("]:
        ids = tok.encode(text(rows[0]) + suffix)
        x = torch.tensor([ids], device="cuda")
        generated = lm.generate(
            x,
            attention_mask=torch.ones_like(x),
            max_new_tokens=32,
            do_sample=False,
            pad_token_id=tok.pad_token_id,
        )
        examples.append(
            dict(
                behavior=behavior,
                suffix=suffix,
                continuation=tok.decode(generated[0, len(ids) :]),
                continuation_tokens=tok.convert_ids_to_tokens(
                    generated[0, len(ids) :].tolist()
                ),
            )
        )
    print(json.dumps(records[-1]), flush=True)
(OUT / "summary.json").write_text(json.dumps(records, indent=2))
(OUT / "examples.json").write_text(json.dumps(examples, indent=2))
