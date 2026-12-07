from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class TokenAlignmentDebug:
    sender_token_length: int
    receiver_token_length: int
    aligned_sender_kv_length: int
    mapped_count: int
    coverage: float
    warnings: list[str] = field(default_factory=list)
    examples: list[dict[str, Any]] = field(default_factory=list)


@dataclass(frozen=True)
class TokenAlignment:
    sender_text: str
    receiver_text: str
    sender_input_ids: list[int]
    receiver_input_ids: list[int]
    receiver_to_sender: list[int]
    receiver_valid_mask: list[bool]
    debug: TokenAlignmentDebug


def _tokenize_with_offsets(
    tokenizer: Any,
    text: str,
    *,
    add_special_tokens: bool,
) -> dict[str, Any]:
    encoded = tokenizer(
        text,
        add_special_tokens=add_special_tokens,
        return_offsets_mapping=True,
        truncation=False,
    )
    if "offset_mapping" not in encoded:
        raise RuntimeError(
            "C2C token alignment requires a fast tokenizer with offset mappings."
        )
    # Preserve token IDs; repair degenerate ByteLevel offsets only in this adapter.
    # Some local Llama tokenizer files report (start,start) for nonempty tokens.
    ids = list(encoded["input_ids"])
    offsets = list(encoded["offset_mapping"])
    special = set(getattr(tokenizer, "all_special_ids", []))
    broken = any(int(b) <= int(a) for token, (a,b) in zip(ids, offsets) if token not in special)
    if broken:
        import json, bisect
        decoder = json.loads(tokenizer.backend_tokenizer.to_str()).get("decoder", {})
        if decoder.get("type") != "ByteLevel":
            raise RuntimeError("Degenerate offsets from a non-ByteLevel tokenizer")
        from transformers.models.gpt2.tokenization_gpt2 import bytes_to_unicode
        byte_decoder = {v:k for k,v in bytes_to_unicode().items()}
        target = text.encode("utf-8")
        boundaries = [0]
        for char in text:
            boundaries.append(boundaries[-1] + len(char.encode("utf-8")))
        repaired, position = [], 0
        added = tokenizer.get_added_vocab()
        for token_id in ids:
            token = tokenizer.convert_ids_to_tokens(int(token_id))
            if token in added:
                piece = token.encode("utf-8")
                if target[position:position+len(piece)] != piece:
                    repaired.append((0,0)); continue
            else:
                piece = bytes(byte_decoder[c] for c in token)
            if target[position:position+len(piece)] != piece:
                raise RuntimeError("ByteLevel offset repair failed exact byte roundtrip")
            start = max(0, bisect.bisect_right(boundaries, position)-1)
            position += len(piece)
            end = bisect.bisect_left(boundaries, position)
            repaired.append((start,end))
        if position != len(target):
            raise RuntimeError("ByteLevel offset repair did not cover full text")
        encoded["offset_mapping"] = repaired
        assert list(encoded["input_ids"]) == ids
    return encoded


def _overlap_size(left: tuple[int, int], right: tuple[int, int]) -> int:
    start = max(int(left[0]), int(right[0]))
    end = min(int(left[1]), int(right[1]))
    return max(0, end - start)


def _decode_token(tokenizer: Any, token_id: int) -> str:
    try:
        return tokenizer.decode([int(token_id)])
    except Exception:
        return str(token_id)


def build_span_alignment(
    *,
    sender_tokenizer: Any,
    receiver_tokenizer: Any,
    sender_text: str,
    receiver_text: str,
    sender_char_span: tuple[int, int],
    receiver_char_span: tuple[int, int],
    add_special_tokens: bool = True,
    debug_examples: int = 8,
) -> TokenAlignment:
    """
    Align receiver tokens inside receiver_char_span to sender tokens inside
    sender_char_span by character overlap.

    Tokens outside the receiver span are deliberately masked out. For Qasper
    C2C this keeps context-first prompts intact while passing only question K/V.
    """

    sender_encoded = _tokenize_with_offsets(
        sender_tokenizer,
        sender_text,
        add_special_tokens=add_special_tokens,
    )
    receiver_encoded = _tokenize_with_offsets(
        receiver_tokenizer,
        receiver_text,
        add_special_tokens=add_special_tokens,
    )
    sender_ids = [int(token_id) for token_id in sender_encoded["input_ids"]]
    receiver_ids = [int(token_id) for token_id in receiver_encoded["input_ids"]]
    sender_offsets = [
        (int(start), int(end)) for start, end in sender_encoded["offset_mapping"]
    ]
    receiver_offsets = [
        (int(start), int(end)) for start, end in receiver_encoded["offset_mapping"]
    ]
    sender_span = (int(sender_char_span[0]), int(sender_char_span[1]))
    receiver_span = (int(receiver_char_span[0]), int(receiver_char_span[1]))
    sender_span_length = max(sender_span[1] - sender_span[0], 1)
    receiver_span_length = max(receiver_span[1] - receiver_span[0], 1)

    sender_candidate_indices = [
        index
        for index, span in enumerate(sender_offsets)
        if span != (0, 0) and _overlap_size(span, sender_span) > 0
    ]
    warnings: list[str] = []
    if not sender_candidate_indices:
        warnings.append("no sender tokens overlap the requested alignment span")

    receiver_to_sender: list[int] = []
    receiver_valid_mask: list[bool] = []
    examples: list[dict[str, Any]] = []
    for receiver_index, raw_receiver_offset in enumerate(receiver_offsets):
        if raw_receiver_offset == (0, 0):
            receiver_to_sender.append(-1)
            receiver_valid_mask.append(False)
            continue
        if _overlap_size(raw_receiver_offset, receiver_span) <= 0:
            receiver_to_sender.append(-1)
            receiver_valid_mask.append(False)
            continue

        relative_start = (
            (raw_receiver_offset[0] - receiver_span[0])
            / receiver_span_length
            * sender_span_length
        )
        relative_end = (
            (raw_receiver_offset[1] - receiver_span[0])
            / receiver_span_length
            * sender_span_length
        )
        shifted_span = (
            int(round(sender_span[0] + relative_start)),
            int(round(sender_span[0] + relative_end)),
        )
        best_sender_index = -1
        best_overlap = 0
        for sender_index in sender_candidate_indices:
            overlap = _overlap_size(sender_offsets[sender_index], shifted_span)
            if overlap > best_overlap:
                best_overlap = overlap
                best_sender_index = sender_index

        if best_sender_index < 0:
            warnings.append(
                f"receiver token index={receiver_index} span={raw_receiver_offset} "
                "has no sender overlap"
            )
            receiver_to_sender.append(-1)
            receiver_valid_mask.append(False)
            continue

        receiver_to_sender.append(best_sender_index)
        receiver_valid_mask.append(True)
        if len(examples) < debug_examples:
            examples.append(
                {
                    "receiver_index": receiver_index,
                    "receiver_span": list(raw_receiver_offset),
                    "receiver_token": _decode_token(
                        receiver_tokenizer,
                        receiver_ids[receiver_index],
                    ),
                    "sender_index": best_sender_index,
                    "sender_span": list(sender_offsets[best_sender_index]),
                    "sender_token": _decode_token(
                        sender_tokenizer,
                        sender_ids[best_sender_index],
                    ),
                    "overlap": best_overlap,
                }
            )

    mapped_count = sum(1 for item in receiver_valid_mask if item)
    receiver_span_token_count = sum(
        1
        for span in receiver_offsets
        if span != (0, 0) and _overlap_size(span, receiver_span) > 0
    )
    coverage = (
        mapped_count / receiver_span_token_count if receiver_span_token_count else 0.0
    )
    return TokenAlignment(
        sender_text=sender_text,
        receiver_text=receiver_text,
        sender_input_ids=sender_ids,
        receiver_input_ids=receiver_ids,
        receiver_to_sender=receiver_to_sender,
        receiver_valid_mask=receiver_valid_mask,
        debug=TokenAlignmentDebug(
            sender_token_length=len(sender_ids),
            receiver_token_length=len(receiver_ids),
            aligned_sender_kv_length=len(receiver_to_sender),
            mapped_count=mapped_count,
            coverage=float(coverage),
            warnings=warnings,
            examples=examples,
        ),
    )
