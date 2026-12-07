from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch


@dataclass(frozen=True)
class CachedTeacherTopK:
    sample_id: str
    positions: torch.Tensor
    token_ids: torch.Tensor
    logits: torch.Tensor
    metadata: dict[str, Any] = field(default_factory=dict)


class TeacherTopKCache:
    def __init__(self, cache_dir: str | Path) -> None:
        self.cache_dir = Path(cache_dir).expanduser().resolve()
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def get_path(self, sample_id: str) -> Path:
        return self.cache_dir / f"{sample_id}.pt"

    def exists(self, sample_id: str) -> bool:
        return self.get_path(sample_id).is_file()

    def save(self, record: CachedTeacherTopK) -> Path:
        path = self.get_path(record.sample_id)
        payload = {
            "sample_id": record.sample_id,
            "positions": record.positions.detach().cpu(),
            "token_ids": record.token_ids.detach().cpu(),
            "logits": record.logits.detach().cpu(),
            "metadata": dict(record.metadata),
        }
        torch.save(payload, path)
        return path

    def load(self, sample_id: str) -> CachedTeacherTopK:
        payload = torch.load(self.get_path(sample_id), map_location="cpu")
        return CachedTeacherTopK(
            sample_id=str(payload["sample_id"]),
            positions=payload["positions"].long(),
            token_ids=payload["token_ids"].long(),
            logits=payload["logits"].float(),
            metadata=dict(payload.get("metadata", {})),
        )
