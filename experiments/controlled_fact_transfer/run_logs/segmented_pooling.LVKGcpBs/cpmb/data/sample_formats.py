from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class QASample:
    sample_id: str
    question: str
    context: str
    answer: str

    @property
    def id(self) -> str:
        return self.sample_id

    def to_dict(self) -> dict[str, str]:
        return {
            "id": self.sample_id,
            "question": self.question,
            "context": self.context,
            "answer": self.answer,
        }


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
