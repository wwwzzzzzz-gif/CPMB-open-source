from __future__ import annotations

from dataclasses import dataclass

from cpmb.data.input_builders import build_cpmb_receiver_prompt


RECEIVER_CONTEXT_MODES = ("full_context", "question_only")
PROMPT_STYLE_SENDER_CONTEXT_QUESTION = "sender_context_question"
PROMPT_STYLE_RECEIVER_FULL_CONTEXT = "receiver_full_context"
PROMPT_STYLE_RECEIVER_QUESTION_ONLY = "receiver_question_only"


@dataclass(frozen=True)
class QasperC2CPrompt:
    text: str
    question_span: tuple[int, int]
    context_char_length_before_truncation: int
    context_char_length_after_truncation: int
    token_length_before_truncation: int
    token_length_after_truncation: int

    @property
    def was_truncated(self) -> bool:
        return (
            self.context_char_length_after_truncation
            < self.context_char_length_before_truncation
        )


def normalize_receiver_context_mode(receiver_context_mode: str) -> str:
    mode = str(receiver_context_mode).strip()
    if mode not in RECEIVER_CONTEXT_MODES:
        raise ValueError(
            "receiver_context_mode must be one of: "
            + ", ".join(RECEIVER_CONTEXT_MODES)
        )
    return mode


def receiver_prompt_style_for_mode(receiver_context_mode: str) -> str:
    mode = normalize_receiver_context_mode(receiver_context_mode)
    return (
        PROMPT_STYLE_RECEIVER_FULL_CONTEXT
        if mode == "full_context"
        else PROMPT_STYLE_RECEIVER_QUESTION_ONLY
    )


def compose_qasper_c2c_prompt(
    *,
    context: str,
    question: str,
    prompt_style: str = PROMPT_STYLE_SENDER_CONTEXT_QUESTION,
    token_length_before_truncation: int = 0,
    token_length_after_truncation: int = 0,
    context_char_length_before_truncation: int | None = None,
) -> QasperC2CPrompt:
    context = context.strip()
    question = question.strip()
    if not question:
        raise ValueError("Qasper C2C requires a non-empty question.")
    if prompt_style in {
        PROMPT_STYLE_SENDER_CONTEXT_QUESTION,
        PROMPT_STYLE_RECEIVER_FULL_CONTEXT,
    }:
        prefix = f"Context:\n{context}\n\nQuestion:\n"
        context_after = len(context)
        prompt_text = f"{prefix}{question}\n\nAnswer:\n"
    elif prompt_style == PROMPT_STYLE_RECEIVER_QUESTION_ONLY:
        from legacy_prompt import build_legacy_receiver_prompt
        prompt_text = build_legacy_receiver_prompt(question)
        question_start_in_prompt = prompt_text.rfind(question)
        if question_start_in_prompt < 0:
            raise RuntimeError('Legacy prompt did not contain the current question')
        prefix = prompt_text[:question_start_in_prompt]
        context_after = 0
    else:
        raise ValueError(f"Unknown Qasper C2C prompt_style: {prompt_style}")
    question_start = len(prefix)
    question_end = question_start + len(question)
    context_before = (
        context_after
        if context_char_length_before_truncation is None
        else int(context_char_length_before_truncation)
    )
    return QasperC2CPrompt(
        text=prompt_text,
        question_span=(question_start, question_end),
        context_char_length_before_truncation=context_before,
        context_char_length_after_truncation=context_after,
        token_length_before_truncation=int(token_length_before_truncation),
        token_length_after_truncation=int(token_length_after_truncation),
    )
