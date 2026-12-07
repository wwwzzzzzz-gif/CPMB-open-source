from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from cpmb.eval.model_wrappers import temporary_padding_side
from cpmb.train.mcqa_objectives import OPTION_LABELS


def compute_causal_lm_option_logprobs(
    *,
    model: Any,
    tokenizer: Any,
    device: str,
    prompts: list[str],
    max_input_length: int,
    option_labels: list[str] | None = None,
) -> torch.Tensor:
    labels = option_labels or OPTION_LABELS
    prompt_texts = []
    full_texts = []
    for prompt in prompts:
        for label in labels:
            prompt_texts.append(prompt)
            full_texts.append(f"{prompt}{label}")

    prompt_lengths = [
        len(tokenizer(prompt, add_special_tokens=True)["input_ids"])
        for prompt in prompt_texts
    ]
    with temporary_padding_side(tokenizer, "right"):
        encoded = tokenizer(full_texts, return_tensors="pt", padding=True, truncation=False)
    if int(encoded["input_ids"].shape[1]) > max_input_length:
        raise RuntimeError(
            "Option scoring input exceeds max_input_length. "
            f"length={int(encoded['input_ids'].shape[1])}, max_input_length={max_input_length}"
        )
    encoded = {key: value.to(device) for key, value in encoded.items()}
    with torch.enable_grad():
        outputs = model(**encoded, use_cache=False, return_dict=True)
    log_probs = F.log_softmax(outputs.logits[:, :-1, :].float(), dim=-1)
    target_ids = encoded["input_ids"][:, 1:]
    attention = encoded["attention_mask"][:, 1:]
    rows = []
    for row_index, prompt_length in enumerate(prompt_lengths):
        token_count = int(attention[row_index].sum().item()) + 1
        start = max(prompt_length - 1, 0)
        end = token_count - 1
        if end <= start:
            rows.append(torch.zeros((), device=log_probs.device, dtype=log_probs.dtype))
            continue
        selected = log_probs[row_index, start:end, :].gather(
            dim=-1,
            index=target_ids[row_index, start:end].unsqueeze(-1),
        )
        rows.append(selected.squeeze(-1).sum())
    return torch.stack(rows).view(len(prompts), len(labels))
