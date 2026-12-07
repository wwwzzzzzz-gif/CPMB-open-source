from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch


@dataclass(frozen=True)
class CachedTeacherOptionLogits:
    sample_id: str
    gold: str
    option_labels: list[str]
    logits: torch.Tensor
    probs: torch.Tensor
    teacher_pred: str
    teacher_correct: bool
    metadata: dict[str, Any] = field(default_factory=dict)


class TeacherOptionLogitsCache:
    def __init__(self, cache_dir: str | Path) -> None:
        self.cache_dir = Path(cache_dir).expanduser().resolve()
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def get_path(self, sample_id: str) -> Path:
        return self.cache_dir / f"{sample_id}.pt"

    def exists(self, sample_id: str) -> bool:
        return self.get_path(sample_id).is_file()

    def save(self, record: CachedTeacherOptionLogits) -> Path:
        path = self.get_path(record.sample_id)
        logits = record.logits.detach().cpu().float()
        probs = record.probs.detach().cpu().float()
        torch.save(
            {
                "sample_id": record.sample_id,
                "gold": record.gold,
                "option_labels": list(record.option_labels),
                "teacher_option_logits": logits,
                "teacher_option_probs": probs,
                "logits": logits,
                "probs": probs,
                "teacher_pred": record.teacher_pred,
                "teacher_correct": bool(record.teacher_correct),
                "metadata": dict(record.metadata),
            },
            path,
        )
        return path

    def load(self, sample_id: str) -> CachedTeacherOptionLogits:
        payload = torch.load(self.get_path(sample_id), map_location="cpu")
        logits = (
            payload["teacher_option_logits"]
            if "teacher_option_logits" in payload
            else payload["logits"]
        )
        probs = (
            payload["teacher_option_probs"]
            if "teacher_option_probs" in payload
            else payload["probs"]
        )
        return CachedTeacherOptionLogits(
            sample_id=str(payload["sample_id"]),
            gold=str(payload["gold"]),
            option_labels=[str(item) for item in payload["option_labels"]],
            logits=logits.float(),
            probs=probs.float(),
            teacher_pred=str(payload["teacher_pred"]),
            teacher_correct=bool(payload["teacher_correct"]),
            metadata=dict(payload.get("metadata", {})),
        )
