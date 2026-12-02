import json
from pathlib import Path
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, Gemma4UnifiedForConditionalGeneration

p = Path("gemma-4-12B-it.snapshot").read_text().strip()
t = AutoTokenizer.from_pretrained(p, padding_side="left")
m = (
    Gemma4UnifiedForConditionalGeneration.from_pretrained(p, dtype=torch.bfloat16)
    .eval()
    .cuda()
)
texts = [
    "The capital of France is",
    "The tide slowly came in and covered the marks the children had made in the sand.",
    "What is the capital of France?",
]


def report(label, ss, chat=False):
    if chat:
        ss = [
            t.apply_chat_template(
                [dict(role="user", content=s)],
                tokenize=False,
                add_generation_prompt=True,
            )
            for s in ss
        ]
    x = t(ss, return_tensors="pt", padding=True, add_special_tokens=not chat).to("cuda")
    z = m(**x, use_cache=False).logits
    g = m.generate(**x, do_sample=False, max_new_tokens=24, pad_token_id=t.pad_token_id)
    for i, s in enumerate(ss):
        mask = (x.attention_mask[i, 1:] * x.attention_mask[i, :-1]).bool()
        nll = F.cross_entropy(z[i, :-1][mask].float(), x.input_ids[i, 1:][mask])
        ids = g[i, x.input_ids.shape[1] :].tolist()
        print(
            json.dumps(
                dict(
                    label=label,
                    input=s,
                    nll=nll.item(),
                    top=t.decode([z[i, -1].argmax().item()]),
                    new_ids=ids,
                    output=t.decode(ids),
                )
            ),
            flush=True,
        )


with torch.inference_mode():
    report("raw-batch", texts)
    for s in texts:
        report("raw-single", [s])
    report("chat-batch", texts, True)
    report("chat-single", [texts[-1]], True)
