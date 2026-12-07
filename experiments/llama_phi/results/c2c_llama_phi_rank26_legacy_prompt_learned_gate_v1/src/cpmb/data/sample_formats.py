from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class QASample:
    sample_id: str
    question: str
    context: str
    answer: str
    dataset: str = ""
    config: str = ""
    split: str = ""
    sender_input: str = ""
    receiver_input: str = ""
    answer_text: str = ""
    choices: list[dict[str, str]] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def id(self) -> str:
        return self.sample_id

    def to_dict(self) -> dict[str, str]:
        payload: dict[str, Any] = {
            "id": self.sample_id,
            "question": self.question,
            "context": self.context,
            "answer": self.answer,
        }
        if self.dataset:
            payload["dataset"] = self.dataset
        if self.config:
            payload["config"] = self.config
        if self.split:
            payload["split"] = self.split
        if self.sender_input:
            payload["sender_input"] = self.sender_input
        if self.receiver_input:
            payload["receiver_input"] = self.receiver_input
        if self.answer_text:
            payload["answer_text"] = self.answer_text
        if self.choices:
            payload["choices"] = self.choices
        if self.meta:
            payload["meta"] = self.meta
        return payload


def coerce_to_text(value: Any) -> str:
    """Convert common JSONL field values into a stable string form."""

    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def build_question_context_text(sample: QASample) -> str:
    """
    Build the standard sender/teacher-side text view.

    Keep this aligned with the composition rule used by token statistics and
    truncation utilities: `question`, blank line, then `context`.
    """

    question = sample.question.strip()
    context = sample.context.strip()

    if question and context:
        return f"{question}\n\n{context}"
    return question or context


def build_question_only_text(sample: QASample) -> str:
    return sample.question.strip()


def build_full_text(sample: QASample) -> str:
    """Readable debugging view; not a model prompt or chat template."""

    parts = [
        f"Question: {sample.question.strip()}",
        f"Context:\n{sample.context.strip()}",
        f"Answer: {sample.answer.strip()}",
    ]
    return "\n\n".join(parts).strip()
