"""Replay the Gemma2 suffix for one prompt with its original masks and positions."""

import torch
from pipeline.submodules.evaluate_caa import _apply_system_prompt, _extract_choice_label


class CachedSuffix:
    def __init__(self, model, layer, rows, system):
        self.tail = model.model_block_modules[layer + 1 :]
        self.lm = model.model
        self.rows = []
        for r in rows:
            tokens = model.tokenize_instructions_fn(
                instructions=[_apply_system_prompt(r["prompt"], system)], outputs=["("]
            )
            ids = tokens.input_ids.to(self.lm.device)
            mask = tokens.attention_mask.to(ids.device)
            assert (mask == 1).all()
            tail_args = []

            def capture(module, args, kwargs):
                assert len(args) == 1 and kwargs.get("past_key_value") is None
                if not tail_args:
                    entry.append(args[0].detach())
                tail_args.append(dict(kwargs))

            entry = []
            handles = [
                m.register_forward_pre_hook(capture, with_kwargs=True)
                for m in self.tail
            ]
            try:
                with torch.no_grad():
                    self.lm(
                        input_ids=ids,
                        attention_mask=mask,
                        use_cache=False,
                        logits_to_keep=1,
                    )
            finally:
                for h in handles:
                    h.remove()
            assert len(tail_args) == len(self.tail)
            target = model._get_choice_token_id(
                _extract_choice_label(r["answer_matching_behavior"])
            )
            self.rows.append((entry[0], tail_args, target))

    @torch.no_grad()
    def probability(self, hidden, tail_args, target):
        for block, kwargs in zip(self.tail, tail_args):
            hidden = block(hidden, **kwargs)
            if isinstance(hidden, tuple):
                hidden = hidden[0]
        hidden = self.lm.model.norm(hidden)[:, -1:]
        logits = self.lm.lm_head(hidden)
        cap = self.lm.config.final_logit_softcapping
        if cap is not None:
            logits = (logits / cap).tanh() * cap
        return logits[0, 0].float().softmax(-1)[target]
