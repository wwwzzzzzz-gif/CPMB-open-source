from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    from cpmb.data.input_builders import (
        build_cpmb_sender_prompt,
        build_cpmb_sender_prompt_middle,
        build_cpmb_sender_prompt_prefix,
        build_sender_source_text,
    )
    from cpmb.data.sample_formats import QASample
    from cpmb.modules.packet_types import CPMBPacket
except ImportError:
    sys.path.append(str(Path(__file__).resolve().parents[2]))
    from cpmb.data.input_builders import (
        build_cpmb_sender_prompt,
        build_cpmb_sender_prompt_middle,
        build_cpmb_sender_prompt_prefix,
        build_sender_source_text,
    )
    from cpmb.data.sample_formats import QASample
    from cpmb.modules.packet_types import CPMBPacket


@dataclass(frozen=True)
class ExtractedValueCache:
    values: Any
    input_token_length: int
    num_layers: int
    selected_layer_index: int
    sequence_length: int
    num_key_value_heads: int
    head_dim: int


@dataclass(frozen=True)
class ExtractedSenderLayerValues:
    layer_keys: dict[int, Any]
    layer_values: dict[int, Any]
    question_key_summaries: dict[int, Any]
    token_positions: Any
    token_ids: Any
    input_token_length: int
    original_input_token_length: int
    question_token_start: int
    question_token_length: int
    context_token_start: int
    context_token_length: int
    original_context_token_length: int
    adjusted_context_token_length: int
    prompt_was_truncated: bool
    num_layers: int
    num_key_value_heads: int
    head_dim: int
    cache_version: str


@dataclass(frozen=True)
class PreparedSenderPrompt:
    prompt: str
    adjusted_context: str
    prompt_token_length: int
    original_prompt_token_length: int
    original_context_token_length: int
    adjusted_context_token_length: int
    prompt_was_truncated: bool


@dataclass(frozen=True)
class SenderPromptTokenSpans:
    prompt: str
    encoded: dict[str, Any]
    question_token_start: int
    question_token_length: int
    context_token_start: int
    context_token_length: int


def preview_text(text: str, limit: int = 240) -> str:
    return text[:limit].replace("\n", " ")


def normalize_layer_cache(layer_cache: Any, layer_index: int) -> tuple[Any, Any]:
    if isinstance(layer_cache, (list, tuple)):
        if len(layer_cache) < 2:
            raise TypeError(
                "Each layer cache must contain at least key and value tensors. "
                f"Got layer {layer_index} with length: {len(layer_cache)}"
            )
        key_tensor, value_tensor = layer_cache[0], layer_cache[1]
    else:
        key_tensor = None
        value_tensor = None
        for key_attr in ("keys", "key", "key_cache", "key_states"):
            key_tensor = getattr(layer_cache, key_attr, None)
            if key_tensor is not None:
                break
        for value_attr in ("values", "value", "value_cache", "value_states"):
            value_tensor = getattr(layer_cache, value_attr, None)
            if value_tensor is not None:
                break

    if key_tensor is None or value_tensor is None:
        raise TypeError(
            "Each layer cache is expected to expose key/value tensors. "
            f"Got layer {layer_index} with type: {type(layer_cache)!r}."
        )
    return key_tensor, value_tensor


def normalize_dynamic_cache(past_key_values: Any) -> list[tuple[Any, Any]]:
    layers = getattr(past_key_values, "layers", None)
    if layers is not None:
        normalized_layers = []
        for layer_index, layer_cache in enumerate(list(layers)):
            try:
                normalized_layers.append(
                    normalize_layer_cache(layer_cache, layer_index)
                )
            except TypeError:
                continue
        if normalized_layers:
            return normalized_layers

    key_cache = getattr(past_key_values, "key_cache", None)
    value_cache = getattr(past_key_values, "value_cache", None)
    if key_cache is not None or value_cache is not None:
        if key_cache is None or value_cache is None:
            raise TypeError(
                "Dynamic cache must expose both key_cache and value_cache. "
                f"Got key_cache={type(key_cache)!r}, value_cache={type(value_cache)!r}"
            )

        key_layers = list(key_cache)
        value_layers = list(value_cache)
        if len(key_layers) != len(value_layers):
            raise RuntimeError(
                "Dynamic cache key/value layer count mismatch. "
                f"len(key_cache)={len(key_layers)}, len(value_cache)={len(value_layers)}"
            )

        normalized_layers: list[tuple[Any, Any]] = []
        for layer_index, (key_tensor, value_tensor) in enumerate(
            zip(key_layers, value_layers)
        ):
            normalized_layers.append(
                normalize_layer_cache((key_tensor, value_tensor), layer_index)
            )
        return normalized_layers

    if hasattr(past_key_values, "__len__") and hasattr(past_key_values, "__getitem__"):
        normalized_layers = []
        for layer_index in range(len(past_key_values)):
            normalized_layers.append(
                normalize_layer_cache(past_key_values[layer_index], layer_index)
            )
        if normalized_layers:
            return normalized_layers

    try:
        iterable_layers = list(iter(past_key_values))
    except TypeError:
        iterable_layers = []
    if iterable_layers:
        normalized_layers = []
        for layer_index, layer_cache in enumerate(iterable_layers):
            try:
                normalized_layers.append(
                    normalize_layer_cache(layer_cache, layer_index)
                )
            except TypeError:
                continue
        if normalized_layers:
            return normalized_layers

    raise TypeError(
        "Unsupported dynamic cache layout. Expected either key_cache/value_cache "
        "attributes, layers[*].keys/values, or iterable per-layer cache entries. "
        f"Got type: {type(past_key_values)!r}"
    )


def normalize_past_key_values(past_key_values: Any) -> list[Any]:
    if past_key_values is None:
        raise RuntimeError("Model forward did not return past_key_values.")

    if hasattr(past_key_values, "to_legacy_cache"):
        legacy_cache = past_key_values.to_legacy_cache()
        if legacy_cache is not None:
            past_key_values = legacy_cache

    cache_utils_module = type(past_key_values).__module__
    if "transformers.cache_utils" in cache_utils_module:
        return normalize_dynamic_cache(past_key_values)

    if isinstance(past_key_values, (list, tuple)):
        normalized_layers = []
        for layer_index, layer_cache in enumerate(past_key_values):
            normalized_layers.append(normalize_layer_cache(layer_cache, layer_index))
        return normalized_layers

    raise TypeError(
        "Unsupported past_key_values format. "
        f"Got type: {type(past_key_values)!r}"
    )


def resolve_layer_index(selected_layer_index: int, num_layers: int) -> int:
    resolved_index = selected_layer_index
    if resolved_index < 0:
        resolved_index = num_layers + resolved_index
    if resolved_index < 0 or resolved_index >= num_layers:
        raise IndexError(
            "selected_layer_index is out of range. "
            f"selected_layer_index={selected_layer_index}, num_layers={num_layers}"
        )
    return resolved_index


def extract_last_layer_value_cache(
    loaded_sender_model: Any,
    sender_source_text: str,
    max_input_length: int,
    selected_layer_index: int = -1,
) -> ExtractedValueCache:
    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            "torch is required for sender-side Vcache extraction."
        ) from exc

    tokenizer = loaded_sender_model.tokenizer
    model = loaded_sender_model.model
    device = loaded_sender_model.device

    encoded = tokenizer(
        sender_source_text,
        return_tensors="pt",
        add_special_tokens=False,
        truncation=False,
    )
    encoded = {key: value.to(device) for key, value in encoded.items()}
    input_token_length = int(encoded["input_ids"].shape[1])
    if input_token_length == 0:
        raise RuntimeError("Sender source text produced zero input tokens.")
    if input_token_length > max_input_length:
        raise RuntimeError(
            "Sender source text exceeds max_input_length before Vcache extraction. "
            f"input_token_length={input_token_length}, "
            f"max_input_length={max_input_length}"
        )

    with torch.no_grad():
        outputs = model(
            **encoded,
            use_cache=True,
            return_dict=True,
        )

    layers = normalize_past_key_values(outputs.past_key_values)
    num_layers = len(layers)
    if num_layers == 0:
        raise RuntimeError("Model returned an empty past_key_values structure.")

    resolved_layer_index = resolve_layer_index(selected_layer_index, num_layers)
    _, value_tensor = normalize_layer_cache(
        layers[resolved_layer_index], resolved_layer_index
    )
    if value_tensor.ndim != 4:
        raise RuntimeError(
            "Expected a 4D value cache tensor with shape "
            "[batch, num_kv_heads, seq_len, head_dim]. "
            f"Got shape: {tuple(value_tensor.shape)}"
        )

    if value_tensor.shape[0] != 1:
        raise RuntimeError(
            "Only batch_size=1 is supported in the current CPMB debug flow. "
            f"Got batch_size={value_tensor.shape[0]}"
        )

    value_tensor = value_tensor[0].permute(1, 0, 2).contiguous()
    sequence_length = int(value_tensor.shape[0])
    num_key_value_heads = int(value_tensor.shape[1])
    head_dim = int(value_tensor.shape[2])
    flattened_values = value_tensor.reshape(sequence_length, num_key_value_heads * head_dim)

    return ExtractedValueCache(
        values=flattened_values,
        input_token_length=input_token_length,
        num_layers=num_layers,
        selected_layer_index=resolved_layer_index,
        sequence_length=sequence_length,
        num_key_value_heads=num_key_value_heads,
        head_dim=head_dim,
    )


def build_sender_prompt(question: str, context: str) -> str:
    return build_cpmb_sender_prompt(question, context)


def compute_sender_prompt_token_spans(
    tokenizer: Any,
    question: str,
    context: str,
) -> SenderPromptTokenSpans:
    question = question.strip()
    context = context.strip()
    prompt = build_sender_prompt(question, context)
    encoded = tokenizer(
        prompt,
        return_tensors="pt",
        add_special_tokens=False,
        truncation=False,
    )
    question_prefix_ids = tokenizer.encode(
        build_cpmb_sender_prompt_prefix(),
        add_special_tokens=False,
    )
    context_prefix_ids = tokenizer.encode(
        (
            f"{build_cpmb_sender_prompt_prefix()}{question}"
            f"{build_cpmb_sender_prompt_middle()}"
        ),
        add_special_tokens=False,
    )
    question_end_ids = tokenizer.encode(
        f"{build_cpmb_sender_prompt_prefix()}{question}",
        add_special_tokens=False,
    )
    input_token_length = int(encoded["input_ids"].shape[1])
    question_token_start = len(question_prefix_ids)
    question_token_length = len(question_end_ids) - question_token_start
    context_token_start = len(context_prefix_ids)
    context_token_length = input_token_length - context_token_start
    return SenderPromptTokenSpans(
        prompt=prompt,
        encoded=encoded,
        question_token_start=question_token_start,
        question_token_length=question_token_length,
        context_token_start=context_token_start,
        context_token_length=context_token_length,
    )


def fit_sender_prompt_to_budget(
    tokenizer: Any,
    question: str,
    context: str,
    max_input_length: int,
) -> PreparedSenderPrompt:
    question = question.strip()
    context = context.strip()

    original_prompt_spans = compute_sender_prompt_token_spans(
        tokenizer=tokenizer,
        question=question,
        context=context,
    )
    original_prompt = original_prompt_spans.prompt
    original_encoded = original_prompt_spans.encoded
    context_token_start = original_prompt_spans.context_token_start
    original_context_token_length = original_prompt_spans.context_token_length
    original_prompt_token_length = int(original_encoded["input_ids"].shape[1])
    if original_prompt_token_length <= max_input_length:
        return PreparedSenderPrompt(
            prompt=original_prompt,
            adjusted_context=context,
            prompt_token_length=original_prompt_token_length,
            original_prompt_token_length=original_prompt_token_length,
            original_context_token_length=original_context_token_length,
            adjusted_context_token_length=original_context_token_length,
            prompt_was_truncated=False,
        )

    empty_prompt = build_sender_prompt(question, "")
    empty_prompt_ids = tokenizer.encode(
        empty_prompt,
        add_special_tokens=False,
    )
    empty_prompt_token_length = len(empty_prompt_ids)
    if empty_prompt_token_length > max_input_length:
        raise RuntimeError(
            "Sender prompt wrapper already exceeds max_input_length before "
            "adding any context tokens. "
            f"prompt_length={empty_prompt_token_length}, "
            f"max_input_length={max_input_length}"
        )

    max_context_tokens = max_input_length - context_token_start
    if max_context_tokens <= 0:
        raise RuntimeError(
            "No token budget remains for sender context after accounting for the "
            "prompt wrapper. "
            f"context_token_start={context_token_start}, "
            f"max_input_length={max_input_length}"
        )

    adjusted_context_ids = original_encoded["input_ids"][0][
        context_token_start : context_token_start + max_context_tokens
    ]
    if int(adjusted_context_ids.shape[0]) == 0:
        adjusted_context = ""
    else:
        adjusted_context = tokenizer.decode(
            adjusted_context_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        ).rstrip()

    while True:
        adjusted_prompt_spans = compute_sender_prompt_token_spans(
            tokenizer=tokenizer,
            question=question,
            context=adjusted_context,
        )
        adjusted_prompt = adjusted_prompt_spans.prompt
        adjusted_encoded = adjusted_prompt_spans.encoded
        adjusted_context_token_length = adjusted_prompt_spans.context_token_length
        adjusted_prompt_token_length = int(adjusted_encoded["input_ids"].shape[1])
        if adjusted_prompt_token_length <= max_input_length:
            return PreparedSenderPrompt(
                prompt=adjusted_prompt,
                adjusted_context=adjusted_context,
                prompt_token_length=adjusted_prompt_token_length,
                original_prompt_token_length=original_prompt_token_length,
                original_context_token_length=original_context_token_length,
                adjusted_context_token_length=adjusted_context_token_length,
                prompt_was_truncated=True,
            )

        if int(adjusted_context_ids.shape[0]) == 0:
            raise RuntimeError(
                "Failed to fit sender prompt within max_input_length after "
                "context truncation. "
                f"prompt_length={adjusted_prompt_token_length}, "
                f"max_input_length={max_input_length}"
            )

        adjusted_context_ids = adjusted_context_ids[:-1]
        adjusted_context = tokenizer.decode(
            adjusted_context_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        ).rstrip()


def extract_context_value_caches(
    loaded_sender_model: Any,
    question: str,
    context: str,
    selected_layer_indices: list[int],
    max_input_length: int,
) -> ExtractedSenderLayerValues:
    tokenizer = loaded_sender_model.tokenizer
    model = loaded_sender_model.model
    device = loaded_sender_model.device

    prepared_prompt = fit_sender_prompt_to_budget(
        tokenizer=tokenizer,
        question=question,
        context=context,
        max_input_length=max_input_length,
    )
    prompt_spans = compute_sender_prompt_token_spans(
        tokenizer=tokenizer,
        question=question,
        context=prepared_prompt.adjusted_context,
    )
    encoded = prompt_spans.encoded
    question_token_start = prompt_spans.question_token_start
    question_token_length = prompt_spans.question_token_length
    context_token_start = prompt_spans.context_token_start
    context_token_length = prompt_spans.context_token_length
    encoded = {key: value.to(device) for key, value in encoded.items()}
    input_token_length = int(encoded["input_ids"].shape[1])
    if input_token_length > max_input_length:
        raise RuntimeError(
            "Sender prompt exceeds max_input_length before Vcache extraction. "
            f"input_token_length={input_token_length}, "
            f"max_input_length={max_input_length}"
        )
    if context_token_length <= 0:
        raise RuntimeError(
            "Failed to locate non-empty context token span in the sender prompt. "
            f"context_token_start={context_token_start}, input_token_length={input_token_length}"
        )

    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            "torch is required for sender-side Vcache extraction."
        ) from exc

    with torch.no_grad():
        outputs = model(
            **encoded,
            use_cache=True,
            return_dict=True,
        )

    layers = normalize_past_key_values(outputs.past_key_values)
    num_layers = len(layers)
    if num_layers == 0:
        raise RuntimeError("Model returned an empty past_key_values structure.")

    extracted_keys_by_layer: dict[int, Any] = {}
    extracted_values_by_layer: dict[int, Any] = {}
    question_key_summaries: dict[int, Any] = {}
    num_key_value_heads = 0
    head_dim = 0
    for layer_index in selected_layer_indices:
        resolved_layer_index = resolve_layer_index(layer_index, num_layers)
        layer_cache = layers[resolved_layer_index]
        if not isinstance(layer_cache, (list, tuple)) or len(layer_cache) < 2:
            raise TypeError(
                "Each layer cache is expected to be a (key, value) pair. "
                f"Got: {type(layer_cache)!r}"
            )

        key_tensor = layer_cache[0]
        value_tensor = layer_cache[1]
        if key_tensor.ndim != 4:
            raise RuntimeError(
                "Expected sender key cache shape "
                "[batch, num_kv_heads, seq_len, head_dim]. "
                f"Got shape: {tuple(key_tensor.shape)}"
            )
        if value_tensor.ndim != 4:
            raise RuntimeError(
                "Expected sender value cache shape "
                "[batch, num_kv_heads, seq_len, head_dim]. "
                f"Got shape: {tuple(value_tensor.shape)}"
            )

        key_tensor = key_tensor[0].permute(1, 0, 2).contiguous()
        value_tensor = value_tensor[0].permute(1, 0, 2).contiguous()
        num_key_value_heads = int(value_tensor.shape[1])
        head_dim = int(value_tensor.shape[2])
        flattened_keys = key_tensor.reshape(
            int(key_tensor.shape[0]),
            num_key_value_heads * head_dim,
        )
        flattened_values = value_tensor.reshape(
            int(value_tensor.shape[0]),
            num_key_value_heads * head_dim,
        )
        context_keys = flattened_keys[
            context_token_start : context_token_start + context_token_length
        ]
        context_values = flattened_values[
            context_token_start : context_token_start + context_token_length
        ]
        question_keys = flattened_keys[
            question_token_start : question_token_start + question_token_length
        ]
        if int(question_keys.shape[0]) > 0:
            question_key_summary = question_keys.mean(dim=0)
        else:
            question_key_summary = torch.zeros(
                flattened_keys.shape[-1],
                device=flattened_keys.device,
                dtype=flattened_keys.dtype,
            )
        extracted_keys_by_layer[resolved_layer_index] = context_keys
        extracted_values_by_layer[resolved_layer_index] = context_values
        question_key_summaries[resolved_layer_index] = question_key_summary

    token_positions = torch.arange(context_token_length, device=encoded["input_ids"].device)
    token_ids = encoded["input_ids"][0][
        context_token_start : context_token_start + context_token_length
    ].detach()

    return ExtractedSenderLayerValues(
        layer_keys=extracted_keys_by_layer,
        layer_values=extracted_values_by_layer,
        question_key_summaries=question_key_summaries,
        token_positions=token_positions,
        token_ids=token_ids,
        input_token_length=input_token_length,
        original_input_token_length=prepared_prompt.original_prompt_token_length,
        question_token_start=question_token_start,
        question_token_length=question_token_length,
        context_token_start=context_token_start,
        context_token_length=context_token_length,
        original_context_token_length=prepared_prompt.original_context_token_length,
        adjusted_context_token_length=prepared_prompt.adjusted_context_token_length,
        prompt_was_truncated=prepared_prompt.prompt_was_truncated,
        num_layers=num_layers,
        num_key_value_heads=num_key_value_heads,
        head_dim=head_dim,
        cache_version="v2",
    )


def compress_value_cache_to_fixed_length(
    values: Any,
    num_packet_tokens: int,
) -> tuple[Any, str]:
    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            "torch is required for Vcache compression."
        ) from exc

    if num_packet_tokens <= 0:
        raise ValueError("num_packet_tokens must be a positive integer.")

    sequence_length, packet_dim = values.shape
    if sequence_length == num_packet_tokens:
        return values, "identity"

    if sequence_length < num_packet_tokens:
        padded = torch.zeros(
            (num_packet_tokens, packet_dim),
            dtype=values.dtype,
            device=values.device,
        )
        padded[:sequence_length] = values
        return padded, "zero_pad"

    boundaries = torch.linspace(
        0,
        sequence_length,
        steps=num_packet_tokens + 1,
        device=values.device,
    )
    pooled_rows = []
    for index in range(num_packet_tokens):
        start = int(boundaries[index].item())
        end = int(boundaries[index + 1].item())
        if end <= start:
            end = min(sequence_length, start + 1)
        pooled_rows.append(values[start:end].mean(dim=0))

    compressed = torch.stack(pooled_rows, dim=0)
    return compressed, "mean_pool"


def tensor_to_nested_list(values: Any, decimals: int = 6) -> list[list[float]]:
    rows = values.detach().cpu().to(dtype=values.dtype).tolist()
    payload: list[list[float]] = []
    for row in rows:
        payload.append([round(float(value), decimals) for value in row])
    return payload


def build_packet_from_sample(
    sample: QASample,
    loaded_sender_model: Any,
    packet_length: int,
    max_input_length: int,
    selected_layer_index: int = -1,
    source_model_name_or_path: str | None = None,
) -> CPMBPacket:
    if packet_length <= 0:
        raise ValueError("packet_length must be a positive integer.")
    if max_input_length <= 0:
        raise ValueError("max_input_length must be a positive integer.")

    sender_source_text = build_sender_source_text(sample)
    extracted = extract_last_layer_value_cache(
        loaded_sender_model=loaded_sender_model,
        sender_source_text=sender_source_text,
        max_input_length=max_input_length,
        selected_layer_index=selected_layer_index,
    )
    compressed_values, compression_strategy = compress_value_cache_to_fixed_length(
        extracted.values,
        num_packet_tokens=packet_length,
    )
    payload = tensor_to_nested_list(compressed_values)
    packet_dim = int(compressed_values.shape[1])

    return CPMBPacket(
        sample_id=sample.id,
        sender_text_preview=preview_text(sender_source_text),
        num_packet_tokens=packet_length,
        packet_dim=packet_dim,
        payload=payload,
        metadata={
            "payload_type": "sender_vcache_values",
            "source_model_name_or_path": source_model_name_or_path or "unknown",
            "sender_input_token_length": extracted.input_token_length,
            "sender_vcache_sequence_length": extracted.sequence_length,
            "sender_vcache_num_layers": extracted.num_layers,
            "sender_vcache_selected_layer": extracted.selected_layer_index,
            "sender_vcache_num_key_value_heads": extracted.num_key_value_heads,
            "sender_vcache_head_dim": extracted.head_dim,
            "sender_vcache_flat_dim": extracted.num_key_value_heads * extracted.head_dim,
            "compression_strategy": compression_strategy,
            "compression_target_packet_tokens": packet_length,
            "tokenizer_add_special_tokens": False,
        },
    )
