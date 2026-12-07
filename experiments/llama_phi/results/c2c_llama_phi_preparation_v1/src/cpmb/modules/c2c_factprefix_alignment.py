from __future__ import annotations

from typing import Any

from cpmb.modules.c2c_token_alignment import (
    TokenAlignment,
    TokenAlignmentDebug,
    _decode_token,
    _overlap_size,
    _tokenize_with_offsets,
)


def normalize_fact_prefix(fact_text: str) -> str:
    stripped = fact_text.strip()
    if stripped.startswith("Fact:"):
        return f"{stripped}\n\n"
    return f"Fact:\n{stripped}\n\n"


def build_factprefix_alignment(
    *,
    sender_tokenizer: Any,
    receiver_tokenizer: Any,
    fact_text: str,
    receiver_text: str,
    include_receiver_text_in_sender: bool = True,
    add_special_tokens: bool = True,
    debug_examples: int = 8,
) -> TokenAlignment:
    """Align Receiver prompt tokens to a Sender suffix conditioned on the fact."""

    fact_prefix = normalize_fact_prefix(fact_text)
    sender_text = (
        fact_prefix + receiver_text
        if include_receiver_text_in_sender
        else fact_prefix.strip()
    )
    sender_encoded = _tokenize_with_offsets(
        sender_tokenizer, sender_text, add_special_tokens=add_special_tokens
    )
    receiver_encoded = _tokenize_with_offsets(
        receiver_tokenizer, receiver_text, add_special_tokens=add_special_tokens
    )
    sender_ids = [int(item) for item in sender_encoded["input_ids"]]
    receiver_ids = [int(item) for item in receiver_encoded["input_ids"]]
    sender_offsets = [(int(a), int(b)) for a, b in sender_encoded["offset_mapping"]]
    receiver_offsets = [(int(a), int(b)) for a, b in receiver_encoded["offset_mapping"]]
    warnings: list[str] = []
    examples: list[dict[str, Any]] = []

    if include_receiver_text_in_sender:
        sender_span_start = len(fact_prefix)
        sender_candidates = [
            index
            for index, span in enumerate(sender_offsets)
            if span != (0, 0)
            and _overlap_size(span, (sender_span_start, len(sender_text))) > 0
        ]
    else:
        sender_span_start = 0
        sender_candidates = [
            index for index, span in enumerate(sender_offsets) if span != (0, 0)
        ]

    receiver_content_indices = [
        index for index, span in enumerate(receiver_offsets) if span != (0, 0)
    ]
    receiver_to_sender: list[int] = []
    receiver_valid_mask: list[bool] = []
    for receiver_index, receiver_span in enumerate(receiver_offsets):
        if receiver_span == (0, 0) or not sender_candidates:
            receiver_to_sender.append(-1)
            receiver_valid_mask.append(False)
            continue
        if include_receiver_text_in_sender:
            shifted = (
                receiver_span[0] + sender_span_start,
                receiver_span[1] + sender_span_start,
            )
            overlaps = [
                (_overlap_size(sender_offsets[index], shifted), index)
                for index in sender_candidates
            ]
            overlap, sender_index = max(overlaps)
            if overlap <= 0:
                sender_index = -1
        else:
            order = receiver_content_indices.index(receiver_index)
            denominator = max(len(receiver_content_indices) - 1, 1)
            position = round(order * (len(sender_candidates) - 1) / denominator)
            sender_index = sender_candidates[position]
            overlap = 0
        receiver_to_sender.append(sender_index)
        receiver_valid_mask.append(sender_index >= 0)
        if sender_index >= 0 and len(examples) < debug_examples:
            examples.append(
                {
                    "receiver_index": receiver_index,
                    "receiver_token": _decode_token(receiver_tokenizer, receiver_ids[receiver_index]),
                    "sender_index": sender_index,
                    "sender_token": _decode_token(sender_tokenizer, sender_ids[sender_index]),
                    "overlap": overlap,
                }
            )
    mapped = sum(receiver_valid_mask)
    if not mapped:
        warnings.append("no Receiver tokens could be aligned to Sender K/V")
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
            mapped_count=mapped,
            coverage=mapped / len(receiver_valid_mask) if receiver_valid_mask else 0.0,
            warnings=warnings,
            examples=examples,
        ),
    )
