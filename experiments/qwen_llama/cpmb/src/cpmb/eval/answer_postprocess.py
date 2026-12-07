from __future__ import annotations


ANSWER_POSTPROCESS_STOP_PATTERNS: tuple[str, ...] = (
    "\n\nQuestion:",
    "\nQuestion:",
    "\n\nAnswer:",
    "\nAnswer:",
    "\n\nContext:",
    "\nContext:",
    "\n\nExplanation:",
    "\nExplanation:",
)


def postprocess_generated_answer(
    text: str,
    *,
    stop_patterns: tuple[str, ...] = ANSWER_POSTPROCESS_STOP_PATTERNS,
) -> str:
    answer = text.strip()
    if answer.startswith("Answer:"):
        answer = answer[len("Answer:") :].strip()

    first_stop_index: int | None = None
    for pattern in stop_patterns:
        index = answer.find(pattern)
        if index >= 0 and (first_stop_index is None or index < first_stop_index):
            first_stop_index = index
    if first_stop_index is not None:
        answer = answer[:first_stop_index].strip()
    return answer
