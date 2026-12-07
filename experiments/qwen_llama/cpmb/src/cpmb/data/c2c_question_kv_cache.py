from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from cpmb.data.sample_formats import QASample
from cpmb.modules.c2c_token_alignment import TokenAlignment, TokenAlignmentDebug


C2C_QUESTION_KV_CACHE_FORMAT_VERSION = 1


@dataclass(frozen=True)
class C2CQuestionPrompt:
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


def hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def stable_sample_key(sample: QASample, *, split: str | None = None, row_index: int | None = None) -> str:
    if sample.id.strip():
        return sample.id.strip()
    parts = [
        split or "unknown",
        str(row_index if row_index is not None else -1),
        hash_text(sample.question.strip())[:16],
        hash_text(sample.context.strip())[:16],
    ]
    return "::".join(parts)


def compose_qasper_c2c_prompt(
    *,
    context: str,
    question: str,
    token_length_before_truncation: int = 0,
    token_length_after_truncation: int = 0,
    context_char_length_before_truncation: int | None = None,
) -> C2CQuestionPrompt:
    context = context.strip()
    question = question.strip()
    if not question:
        raise ValueError("Qasper C2C requires a non-empty question.")
    prefix = f"Context:\n{context}\n\nQuestion:\n"
    suffix = "\n\nAnswer:\n"
    question_start = len(prefix)
    question_end = question_start + len(question)
    return C2CQuestionPrompt(
        text=f"{prefix}{question}{suffix}",
        question_span=(question_start, question_end),
        context_char_length_before_truncation=(
            len(context)
            if context_char_length_before_truncation is None
            else int(context_char_length_before_truncation)
        ),
        context_char_length_after_truncation=len(context),
        token_length_before_truncation=int(token_length_before_truncation),
        token_length_after_truncation=int(token_length_after_truncation),
    )


def token_length(tokenizer: Any, text: str) -> int:
    return len(
        tokenizer(
            text,
            add_special_tokens=True,
            truncation=False,
        )["input_ids"]
    )


def build_length_limited_sender_prompt(
    *,
    sample: QASample,
    tokenizer: Any,
    max_length: int,
) -> C2CQuestionPrompt:
    original_context = sample.context.strip()
    question = sample.question.strip()
    if not question:
        raise ValueError(f"Qasper C2C requires a non-empty question: sample_id={sample.id}")

    def prompt_for_context(context: str) -> C2CQuestionPrompt:
        return compose_qasper_c2c_prompt(
            context=context,
            question=question,
            context_char_length_before_truncation=len(original_context),
        )

    full_prompt = prompt_for_context(original_context)
    before_length = token_length(tokenizer, full_prompt.text)
    if before_length <= int(max_length):
        return compose_qasper_c2c_prompt(
            context=original_context,
            question=question,
            token_length_before_truncation=before_length,
            token_length_after_truncation=before_length,
            context_char_length_before_truncation=len(original_context),
        )

    minimal_prompt = prompt_for_context("")
    minimal_length = token_length(tokenizer, minimal_prompt.text)
    if minimal_length > int(max_length):
        raise RuntimeError(
            "Qasper C2C question segment exceeds sender input length after "
            f"removing context. sample_id={sample.id}, "
            f"question_length={minimal_length}, max_sender_input_length={max_length}"
        )

    low = 0
    high = len(original_context)
    best_context = ""
    best_length = minimal_length
    while low <= high:
        mid = (low + high) // 2
        candidate_context = original_context[:mid].rstrip()
        candidate_prompt = prompt_for_context(candidate_context)
        candidate_length = token_length(tokenizer, candidate_prompt.text)
        if candidate_length <= int(max_length):
            best_context = candidate_context
            best_length = candidate_length
            low = mid + 1
        else:
            high = mid - 1

    return compose_qasper_c2c_prompt(
        context=best_context,
        question=question,
        token_length_before_truncation=before_length,
        token_length_after_truncation=best_length,
        context_char_length_before_truncation=len(original_context),
    )


def tokenize_with_offsets(tokenizer: Any, text: str) -> dict[str, Any]:
    encoded = tokenizer(
        text,
        add_special_tokens=True,
        return_offsets_mapping=True,
        truncation=False,
    )
    if "offset_mapping" not in encoded:
        raise RuntimeError("C2C question KV cache requires a fast tokenizer.")
    return encoded


def overlap_size(left: tuple[int, int], right: tuple[int, int]) -> int:
    start = max(int(left[0]), int(right[0]))
    end = min(int(left[1]), int(right[1]))
    return max(0, end - start)


def question_token_metadata(
    *,
    tokenizer: Any,
    prompt_text: str,
    question_span: tuple[int, int],
) -> dict[str, Any]:
    encoded = tokenize_with_offsets(tokenizer, prompt_text)
    input_ids = [int(token_id) for token_id in encoded["input_ids"]]
    offsets = [(int(start), int(end)) for start, end in encoded["offset_mapping"]]
    question_start, question_end = int(question_span[0]), int(question_span[1])
    question_indices = [
        index
        for index, span in enumerate(offsets)
        if span != (0, 0) and overlap_size(span, (question_start, question_end)) > 0
    ]
    if not question_indices:
        raise RuntimeError("C2C question KV cache found zero sender question tokens.")
    relative_offsets = []
    question_input_ids = []
    for index in question_indices:
        start, end = offsets[index]
        relative_offsets.append(
            [
                max(int(start), question_start) - question_start,
                min(int(end), question_end) - question_start,
            ]
        )
        question_input_ids.append(int(input_ids[index]))
    return {
        "input_ids": input_ids,
        "offsets": offsets,
        "question_indices": question_indices,
        "question_input_ids": question_input_ids,
        "question_token_offsets_relative": relative_offsets,
        "question_token_span": [int(question_indices[0]), int(question_indices[-1]) + 1],
        "question_token_count": len(question_indices),
    }


def build_cached_sender_alignment(
    *,
    cache_record: dict[str, Any],
    receiver_tokenizer: Any,
    receiver_text: str,
    receiver_char_span: tuple[int, int],
    debug_examples: int = 8,
) -> TokenAlignment:
    receiver_encoded = tokenize_with_offsets(receiver_tokenizer, receiver_text)
    receiver_ids = [int(token_id) for token_id in receiver_encoded["input_ids"]]
    receiver_offsets = [
        (int(start), int(end)) for start, end in receiver_encoded["offset_mapping"]
    ]
    receiver_span = (int(receiver_char_span[0]), int(receiver_char_span[1]))
    sender_offsets = [
        (int(item[0]), int(item[1]))
        for item in cache_record.get("question_token_offsets_relative", [])
    ]
    sender_ids = [int(token_id) for token_id in cache_record.get("question_input_ids", [])]
    if not sender_offsets:
        raise RuntimeError(
            "Cached sender question KV record has no question token offsets: "
            f"sample_key={cache_record.get('sample_key')}"
        )

    receiver_to_sender: list[int] = []
    receiver_valid_mask: list[bool] = []
    warnings: list[str] = []
    examples: list[dict[str, Any]] = []
    for receiver_index, raw_receiver_offset in enumerate(receiver_offsets):
        if raw_receiver_offset == (0, 0):
            receiver_to_sender.append(-1)
            receiver_valid_mask.append(False)
            continue
        if overlap_size(raw_receiver_offset, receiver_span) <= 0:
            receiver_to_sender.append(-1)
            receiver_valid_mask.append(False)
            continue
        relative_receiver_span = (
            max(raw_receiver_offset[0], receiver_span[0]) - receiver_span[0],
            min(raw_receiver_offset[1], receiver_span[1]) - receiver_span[0],
        )
        best_sender_index = -1
        best_overlap = 0
        for sender_index, sender_offset in enumerate(sender_offsets):
            overlap = overlap_size(sender_offset, relative_receiver_span)
            if overlap > best_overlap:
                best_sender_index = sender_index
                best_overlap = overlap
        if best_sender_index < 0:
            receiver_to_sender.append(-1)
            receiver_valid_mask.append(False)
            warnings.append(
                f"receiver token index={receiver_index} has no cached sender overlap"
            )
            continue
        receiver_to_sender.append(best_sender_index)
        receiver_valid_mask.append(True)
        if len(examples) < debug_examples:
            examples.append(
                {
                    "receiver_index": receiver_index,
                    "receiver_span": list(raw_receiver_offset),
                    "sender_index": best_sender_index,
                    "sender_question_relative_span": list(sender_offsets[best_sender_index]),
                    "overlap": best_overlap,
                }
            )

    mapped_count = sum(1 for item in receiver_valid_mask if item)
    receiver_span_token_count = sum(
        1
        for span in receiver_offsets
        if span != (0, 0) and overlap_size(span, receiver_span) > 0
    )
    coverage = (
        mapped_count / receiver_span_token_count if receiver_span_token_count else 0.0
    )
    return TokenAlignment(
        sender_text="cached_sender_question_kv",
        receiver_text=receiver_text,
        sender_input_ids=sender_ids,
        receiver_input_ids=receiver_ids,
        receiver_to_sender=receiver_to_sender,
        receiver_valid_mask=receiver_valid_mask,
        debug=TokenAlignmentDebug(
            sender_token_length=int(cache_record.get("question_token_count", len(sender_ids))),
            receiver_token_length=len(receiver_ids),
            aligned_sender_kv_length=len(receiver_to_sender),
            mapped_count=mapped_count,
            coverage=float(coverage),
            warnings=warnings,
            examples=examples,
        ),
    )


class C2CQuestionKVCacheReader:
    def __init__(self, cache_dir: str | Path) -> None:
        self.cache_dir = Path(cache_dir).expanduser().resolve()
        manifest_path = self.cache_dir / "manifest.json"
        index_path = self.cache_dir / "index.jsonl"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"C2C sender KV cache manifest missing: {manifest_path}")
        if not index_path.is_file():
            raise FileNotFoundError(f"C2C sender KV cache index missing: {index_path}")
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.index: dict[str, dict[str, Any]] = {}
        with index_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                entry = json.loads(line)
                self.index[str(entry["sample_key"])] = entry
        self._shard_cache: dict[str, list[dict[str, Any]]] = {}

    def validate_config(
        self,
        *,
        split: str | None,
        sender_layers: list[int],
        max_sender_input_length: int,
    ) -> None:
        if split is not None and self.manifest.get("split") != split:
            raise ValueError(
                "C2C sender KV cache split mismatch: "
                f"cache={self.manifest.get('split')}, requested={split}"
            )
        cached_layers = [int(layer) for layer in self.manifest.get("sender_layers", [])]
        if cached_layers != [int(layer) for layer in sender_layers]:
            raise ValueError(
                "C2C sender KV cache sender_layers mismatch: "
                f"cache={cached_layers}, requested={sender_layers}"
            )
        cached_max_length = int(self.manifest.get("max_sender_input_length", -1))
        if cached_max_length != int(max_sender_input_length):
            raise ValueError(
                "C2C sender KV cache max_sender_input_length mismatch: "
                f"cache={cached_max_length}, requested={max_sender_input_length}"
            )

    def __len__(self) -> int:
        return len(self.index)

    def get(self, sample_key: str) -> dict[str, Any]:
        entry = self.index.get(str(sample_key))
        if entry is None:
            raise KeyError(f"Missing C2C sender KV cache record: sample_key={sample_key}")
        shard_file = str(entry["shard_file"])
        if shard_file not in self._shard_cache:
            shard_path = self.cache_dir / shard_file
            if not shard_path.is_file():
                raise FileNotFoundError(f"C2C sender KV cache shard missing: {shard_path}")
            shard = torch.load(shard_path, map_location="cpu")
            records = shard["records"] if isinstance(shard, dict) and "records" in shard else shard
            self._shard_cache[shard_file] = records
        return self._shard_cache[shard_file][int(entry["item_index"])]
