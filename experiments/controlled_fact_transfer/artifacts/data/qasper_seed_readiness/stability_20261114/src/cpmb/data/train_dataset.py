from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from torch.utils.data import Dataset

from cpmb.data.dataset_loader import load_jsonl_dataset
from cpmb.data.sample_formats import QASample
from cpmb.data.packet_cache import SenderStateCache
from cpmb.data.teacher_cache import CachedTeacherTopK, TeacherTopKCache
from cpmb.modules.packet_types import CachedSenderState


@dataclass(frozen=True)
class TrainBatch:
    sample_ids: list[str]
    questions: list[str]
    contexts: list[str]
    answers: list[str]
    cached_sender_states: list[CachedSenderState | None]
    teacher_topk_entries: list[CachedTeacherTopK | None]


class CPMBTrainDataset(Dataset):
    def __init__(
        self,
        input_path: str | Path,
        packet_cache_dir: str | Path | None = None,
        teacher_cache_dir: str | Path | None = None,
        require_sender_cache: bool = False,
        require_teacher_cache: bool = False,
        max_samples: int | None = None,
    ) -> None:
        samples = load_jsonl_dataset(input_path)
        if max_samples is not None:
            samples = samples[:max_samples]
        self.samples = samples
        self.require_sender_cache = require_sender_cache
        self.require_teacher_cache = require_teacher_cache
        self.packet_cache = (
            SenderStateCache(packet_cache_dir) if packet_cache_dir is not None else None
        )
        self.teacher_cache = (
            TeacherTopKCache(teacher_cache_dir) if teacher_cache_dir is not None else None
        )
        if self.require_sender_cache and self.packet_cache is None:
            raise ValueError(
                "require_sender_cache=True requires packet_cache_dir to be set."
            )
        if self.require_teacher_cache and self.teacher_cache is None:
            raise ValueError(
                "require_teacher_cache=True requires teacher_cache_dir to be set."
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = self.samples[index]
        cached_sender_state = None
        teacher_topk_entry = None
        if self.packet_cache is not None:
            if self.packet_cache.exists(sample.id):
                cached_sender_state = self.packet_cache.load(sample.id)
            elif self.require_sender_cache:
                raise FileNotFoundError(
                    "Missing sender cache for sample in cache-only mode: "
                    f"sample_id={sample.id}, cache_dir={self.packet_cache.cache_dir}"
                )
        if self.teacher_cache is not None:
            if self.teacher_cache.exists(sample.id):
                teacher_topk_entry = self.teacher_cache.load(sample.id)
            elif self.require_teacher_cache:
                raise FileNotFoundError(
                    "Missing teacher cache for sample in KD mode: "
                    f"sample_id={sample.id}, cache_dir={self.teacher_cache.cache_dir}"
                )

        return {
            "sample": sample,
            "cached_sender_state": cached_sender_state,
            "teacher_topk_entry": teacher_topk_entry,
        }


def cpmb_collate_fn(items: list[dict[str, Any]]) -> TrainBatch:
    samples: list[QASample] = [item["sample"] for item in items]
    cached_sender_states = [item.get("cached_sender_state") for item in items]
    teacher_topk_entries = [item.get("teacher_topk_entry") for item in items]
    return TrainBatch(
        sample_ids=[sample.id for sample in samples],
        questions=[sample.question for sample in samples],
        contexts=[sample.context for sample in samples],
        answers=[sample.answer for sample in samples],
        cached_sender_states=cached_sender_states,
        teacher_topk_entries=teacher_topk_entries,
    )
