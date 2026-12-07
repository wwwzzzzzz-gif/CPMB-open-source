from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from cpmb.eval.model_wrappers import get_token_length


@dataclass(frozen=True)
class PreparedBudgetedPrompt:
    prompt: str
    adjusted_variable_text: str
    prompt_token_length: int
    prompt_was_truncated: bool


def fit_prompt_with_variable_text_to_budget(
    build_prompt: Callable[[str], str],
    variable_text: str,
    tokenizer: Any,
    max_input_length: int,
    variable_name: str = "variable_text",
) -> PreparedBudgetedPrompt:
    """
    Fit a prompt into the token budget by truncating only the variable text slot.

    This keeps the prompt template and fixed fields unchanged, which is required
    for prompt-aware budgeting in teacher/baseline paths. Callers may pass a
    builder for the prompt alone or for the full supervised sequence when they
    need to reserve room for gold answer tokens.
    """

    normalized_variable_text = variable_text.strip()
    prompt = build_prompt(normalized_variable_text)
    prompt_token_length = get_token_length(tokenizer, prompt)
    if prompt_token_length <= max_input_length:
        return PreparedBudgetedPrompt(
            prompt=prompt,
            adjusted_variable_text=normalized_variable_text,
            prompt_token_length=prompt_token_length,
            prompt_was_truncated=False,
        )

    empty_prompt = build_prompt("")
    empty_prompt_length = get_token_length(tokenizer, empty_prompt)
    if empty_prompt_length > max_input_length:
        raise RuntimeError(
            f"Prompt wrapper exceeds max_input_length even with empty {variable_name}. "
            f"prompt_length={empty_prompt_length}, "
            f"max_input_length={max_input_length}"
        )

    left = 0
    right = len(normalized_variable_text)
    best_text = ""

    while left <= right:
        mid = (left + right) // 2
        candidate_text = normalized_variable_text[:mid].rstrip()
        candidate_prompt = build_prompt(candidate_text)
        candidate_length = get_token_length(tokenizer, candidate_prompt)
        if candidate_length <= max_input_length:
            best_text = candidate_text
            left = mid + 1
        else:
            right = mid - 1

    final_prompt = build_prompt(best_text)
    final_prompt_length = get_token_length(tokenizer, final_prompt)
    if final_prompt_length > max_input_length:
        raise RuntimeError(
            f"Failed to fit prompt within max_input_length by truncating {variable_name}. "
            f"prompt_length={final_prompt_length}, "
            f"max_input_length={max_input_length}"
        )

    return PreparedBudgetedPrompt(
        prompt=final_prompt,
        adjusted_variable_text=best_text,
        prompt_token_length=final_prompt_length,
        prompt_was_truncated=True,
    )
