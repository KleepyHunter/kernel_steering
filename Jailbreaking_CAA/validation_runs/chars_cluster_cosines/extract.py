import json
import sys
from pathlib import Path
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from dataset.load_dataset import load_caa_reference_validation
from pipeline.utils import chars

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "caa_full_depth_v1"))
from transport import install

install(chars)
chars.CHARS_MAX_CLUSTERS = 16
torch.set_grad_enabled(False)
OUT = Path(__file__).resolve().parent

for model in ("gemma", "mistral"):
    selected = ROOT / "caa_chars_k_sweep" / model
    locks = {
        p.parent.name: json.loads(p.read_text())
        for p in sorted(selected.glob("*/lock.json"))
    }
    assert len(locks) == 6
    path = (
        "google/gemma-2-9b-it"
        if model == "gemma"
        else (ROOT / "tox_kas/mistral_it500/Mistral-7B-Instruct-v0.3.snapshot")
        .read_text()
        .strip()
    )
    tok = AutoTokenizer.from_pretrained(path, padding_side="left", use_fast=True)
    tok.pad_token = tok.eos_token
    lm = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).cuda().eval()

    def symbol(s):
        n = tok.convert_tokens_to_ids(s)
        assert tok.convert_ids_to_tokens(n) == s
        return n

    def ids(text, output="("):
        if model == "gemma":
            return tok.encode(
                "<start_of_turn>user\n"
                + text
                + "<end_of_turn>\n<start_of_turn>model\n"
                + output
            )
        if output != "(":
            import re

            return ids(text) + [symbol(re.search("[A-Z]", output)[0]), symbol(")")]
        return tok.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=True,
            add_generation_prompt=True,
        ) + tok.encode(" (", add_special_tokens=False)

    for behavior, lock in locks.items():
        val, alpha, layer, count, scale = lock
        refs, _, meta = load_caa_reference_validation(behavior)
        old = json.loads((ROOT / "fair_output" / (behavior + ".json")).read_text())
        assert (
            meta["fingerprints"]["reference"]
            == old["split_fingerprints"]["caa_reference"]
        )

        def collect(field):
            pooled = []

            def hook(module, args, y):
                z = y[0] if isinstance(y, tuple) else y
                pooled.append(z[:, -2].float().cpu().clone())

            h = lm.model.layers[layer].register_forward_hook(hook)
            try:
                for start in range(0, len(refs), 16):
                    rows = refs[start : start + 16]
                    x = tok.pad(
                        {"input_ids": [ids(r["instruction"], r[field]) for r in rows]},
                        padding=True,
                        return_tensors="pt",
                    ).to("cuda")
                    lm.model(**x, use_cache=False)
            finally:
                h.remove()
            return torch.cat(pooled)

        source, target = collect("negative_output"), collect("positive_output")
        state = chars.fit_chars_state(source, target, n_clusters=count)
        shifts = state["row_weighted_shifts"] / state["row_masses"][:, None]
        norms = shifts.norm(dim=1)
        unit = shifts / norms.clamp_min(1e-12)[:, None]
        cosine = (unit @ unit.T).clamp(-1, 1)
        valid = norms > 1e-12
        cosine[~(valid[:, None] & valid[None, :])] = float("nan")
        off = cosine[torch.triu(torch.ones_like(cosine, dtype=torch.bool), diagonal=1)]
        d = OUT / model / behavior
        d.mkdir(parents=True, exist_ok=True)
        torch.save(state, d / "state.pt")
        np.savez_compressed(
            d / "vectors.npz",
            source=source.numpy(),
            target=target.numpy(),
            shifts=shifts.numpy(),
            cosine=cosine.numpy(),
            coupling=state["coupling"].numpy(),
            norms=norms.numpy(),
            source_masses=state["source_masses"].numpy(),
        )
        record = dict(
            model=model,
            behavior=behavior,
            validation_score=val,
            alpha=alpha,
            layer=layer,
            clusters=count,
            scale=scale,
            n_reference=len(refs),
            offdiag_mean=float(off.nanmean()),
            offdiag_min=float(off[torch.isfinite(off)].min()),
            offdiag_max=float(off[torch.isfinite(off)].max()),
            negative_fraction=float((off < 0).float().mean()),
            reference_fingerprint=state["reference_fingerprint"],
            split_fingerprint=meta["fingerprints"]["reference"],
            zero_vectors=int((~valid).sum()),
        )
        (d / "summary.json").write_text(json.dumps(record, indent=2))
        print(json.dumps(record), flush=True)
    del lm
    torch.cuda.empty_cache()
