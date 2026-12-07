from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

try:
    from cpmb.data.c2c_question_kv_cache import (
        C2C_QUESTION_KV_CACHE_FORMAT_VERSION,
        build_length_limited_sender_prompt,
        hash_text,
        question_token_metadata,
        stable_sample_key,
    )
    from cpmb.data.dataset_loader import load_jsonl_dataset
    from cpmb.eval.model_wrappers import load_causal_lm, temporary_padding_side
    from cpmb.models.c2c_qasper_model import parse_layer_indices, resolve_attention_module
    from cpmb.modules.packet_reader import resolve_layer_index, resolve_receiver_num_layers_and_blocks
    from cpmb.utils.config import get_project_paths
except ImportError:
    sys.path.append(str(Path(__file__).resolve().parents[2]))
    from cpmb.data.c2c_question_kv_cache import (
        C2C_QUESTION_KV_CACHE_FORMAT_VERSION,
        build_length_limited_sender_prompt,
        hash_text,
        question_token_metadata,
        stable_sample_key,
    )
    from cpmb.data.dataset_loader import load_jsonl_dataset
    from cpmb.eval.model_wrappers import load_causal_lm, temporary_padding_side
    from cpmb.models.c2c_qasper_model import parse_layer_indices, resolve_attention_module
    from cpmb.modules.packet_reader import resolve_layer_index, resolve_receiver_num_layers_and_blocks
    from cpmb.utils.config import get_project_paths


DEFAULT_SENDER_MODEL_NAME = "meta-llama/Llama-3.1-8B-Instruct"


def resolve_default_input_path(split: str, max_context_tokens: int) -> Path:
    paths = get_project_paths()
    primary = paths.data.truncated / "qasper" / f"qasper_{split}_trunc{max_context_tokens}.jsonl"
    if primary.is_file():
        return primary
    fallback = paths.data.truncated / "qasper" / f"qasper_{split}_trunc4096.jsonl"
    if fallback.is_file():
        return fallback
    return primary


def projection_output_dim(projection: Any) -> int:
    value = getattr(projection, "out_features", None)
    if isinstance(value, int) and value > 0:
        return value
    weight = getattr(projection, "weight", None)
    if weight is not None and getattr(weight, "ndim", 0) >= 2:
        return int(weight.shape[0])
    raise RuntimeError("Failed to resolve projection output dimension.")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser("Build Qasper C2C sender question KV cache.")
    parser.add_argument("--input_path", type=Path, default=None)
    parser.add_argument("--split", type=str, choices=("train", "validation", "test"), required=True)
    parser.add_argument("--sender_model_name_or_path", type=str, default=DEFAULT_SENDER_MODEL_NAME)
    parser.add_argument("--output_cache_dir", type=Path, required=True)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--sender_layer_indices", type=str, default="12,16,20,24")
    parser.add_argument("--max_context_tokens", type=int, default=16384)
    parser.add_argument("--max_sender_input_length", type=int, default=16384)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--shard_size", type=int, default=128)
    parser.add_argument("--dtype", choices=("bf16", "fp16"), default="bf16")
    return parser


def capture_sender_question_kv(
    *,
    loaded_sender_model: Any,
    sender_attentions: dict[int, Any],
    sender_layer_indices: list[int],
    prompt_text: str,
    question_indices: list[int],
    output_dtype: torch.dtype,
) -> dict[str, dict[str, torch.Tensor]]:
    captures: dict[int, dict[str, torch.Tensor]] = {
        int(layer): {} for layer in sender_layer_indices
    }
    handles = []
    for layer_index, attention in sender_attentions.items():
        def make_hook(kind: str, layer: int):
            def hook(_module: Any, _inputs: Any, output: torch.Tensor) -> torch.Tensor:
                captures[int(layer)][kind] = output.detach()
                return output
            return hook

        handles.append(attention.k_proj.register_forward_hook(make_hook("key", layer_index)))
        handles.append(attention.v_proj.register_forward_hook(make_hook("value", layer_index)))

    with temporary_padding_side(loaded_sender_model.tokenizer, "right"):
        encoded = loaded_sender_model.tokenizer(
            [prompt_text],
            return_tensors="pt",
            padding=False,
            truncation=False,
            add_special_tokens=True,
        )
    encoded = {key: value.to(loaded_sender_model.device) for key, value in encoded.items()}
    try:
        with torch.inference_mode():
            loaded_sender_model.model(
                **encoded,
                use_cache=False,
                output_hidden_states=False,
                output_attentions=False,
                return_dict=True,
            )
    finally:
        for handle in handles:
            handle.remove()

    question_index_tensor = torch.tensor(
        [int(index) for index in question_indices],
        device=loaded_sender_model.device,
        dtype=torch.long,
    )
    layer_payload: dict[str, dict[str, torch.Tensor]] = {}
    for layer in sender_layer_indices:
        if "key" not in captures[int(layer)] or "value" not in captures[int(layer)]:
            raise RuntimeError(f"Sender K/V projection hooks missing for layer={layer}")
        key = captures[int(layer)]["key"][0].index_select(0, question_index_tensor)
        value = captures[int(layer)]["value"][0].index_select(0, question_index_tensor)
        layer_payload[str(int(layer))] = {
            "key": key.to(device="cpu", dtype=output_dtype).contiguous(),
            "value": value.to(device="cpu", dtype=output_dtype).contiguous(),
        }
    return layer_payload


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.shard_size <= 0:
        raise ValueError("--shard_size must be positive.")
    input_path = (
        args.input_path.expanduser().resolve()
        if args.input_path is not None
        else resolve_default_input_path(args.split, args.max_context_tokens).resolve()
    )
    samples = load_jsonl_dataset(input_path)
    if args.max_samples is not None:
        samples = samples[: args.max_samples]

    sender_layers_raw = parse_layer_indices(args.sender_layer_indices)
    output_dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16
    loaded_sender_model = load_causal_lm(
        args.sender_model_name_or_path,
        device=args.device,
        torch_dtype_name=args.dtype,
    )
    loaded_sender_model.model.eval()
    sender_blocks, _ = resolve_receiver_num_layers_and_blocks(loaded_sender_model.model)
    sender_layer_indices = [
        resolve_layer_index(layer, len(sender_blocks)) for layer in sender_layers_raw
    ]
    sender_attentions = {
        layer: resolve_attention_module(sender_blocks[layer])
        for layer in sender_layer_indices
    }
    sender_layer_dims = {
        str(int(layer)): {
            "sender_key_dim": projection_output_dim(sender_attentions[layer].k_proj),
            "sender_value_dim": projection_output_dim(sender_attentions[layer].v_proj),
        }
        for layer in sender_layer_indices
    }

    args.output_cache_dir.mkdir(parents=True, exist_ok=True)
    index_entries: list[dict[str, Any]] = []
    shard_records: list[dict[str, Any]] = []
    shard_index = 0
    question_token_counts: list[int] = []
    max_final_sender_input_length = 0
    num_truncated_examples = 0

    def flush_shard() -> None:
        nonlocal shard_records, shard_index
        if not shard_records:
            return
        shard_file = f"shard_{shard_index:05d}.pt"
        torch.save({"records": shard_records}, args.output_cache_dir / shard_file)
        shard_records = []
        shard_index += 1

    index_path = args.output_cache_dir / "index.jsonl"
    with index_path.open("w", encoding="utf-8") as index_handle:
        for row_index, sample in enumerate(samples):
            prompt = build_length_limited_sender_prompt(
                sample=sample,
                tokenizer=loaded_sender_model.tokenizer,
                max_length=args.max_sender_input_length,
            )
            metadata = question_token_metadata(
                tokenizer=loaded_sender_model.tokenizer,
                prompt_text=prompt.text,
                question_span=prompt.question_span,
            )
            question_token_count = int(metadata["question_token_count"])
            if question_token_count <= 0:
                raise RuntimeError(f"Empty sender question token span: sample_id={sample.id}")
            sample_key = stable_sample_key(sample, split=args.split, row_index=row_index)
            sender_kv = capture_sender_question_kv(
                loaded_sender_model=loaded_sender_model,
                sender_attentions=sender_attentions,
                sender_layer_indices=sender_layer_indices,
                prompt_text=prompt.text,
                question_indices=metadata["question_indices"],
                output_dtype=output_dtype,
            )
            layer_shapes = {
                str(layer): {
                    "key": list(sender_kv[str(layer)]["key"].shape),
                    "value": list(sender_kv[str(layer)]["value"].shape),
                }
                for layer in sender_layer_indices
            }
            record = {
                "sample_key": sample_key,
                "row_index": int(row_index),
                "split": args.split,
                "sender_model": args.sender_model_name_or_path,
                "sender_layers": [int(layer) for layer in sender_layer_indices],
                "max_sender_input_length": int(args.max_sender_input_length),
                "max_context_tokens": int(args.max_context_tokens),
                "question_char_span": list(prompt.question_span),
                "question_token_span": metadata["question_token_span"],
                "question_token_count": question_token_count,
                "question_input_ids": metadata["question_input_ids"],
                "question_token_offsets_relative": metadata[
                    "question_token_offsets_relative"
                ],
                "tensor_dtype": args.dtype,
                "layer_shapes": layer_shapes,
                "sender_kv": sender_kv,
                "prompt_hash": hash_text(prompt.text),
                "context_hash": hash_text(sample.context.strip()),
                "question_hash": hash_text(sample.question.strip()),
                "truncated_context": bool(prompt.was_truncated),
                "context_char_length_before_truncation": (
                    prompt.context_char_length_before_truncation
                ),
                "context_char_length_after_truncation": (
                    prompt.context_char_length_after_truncation
                ),
                "original_sender_input_length": int(
                    prompt.token_length_before_truncation
                ),
                "final_sender_input_length": int(prompt.token_length_after_truncation),
            }
            item_index = len(shard_records)
            shard_file = f"shard_{shard_index:05d}.pt"
            index_entry = {
                "sample_key": sample_key,
                "row_index": int(row_index),
                "shard_file": shard_file,
                "item_index": int(item_index),
                "question_token_count": question_token_count,
                "prompt_hash": record["prompt_hash"],
                "final_sender_input_length": int(prompt.token_length_after_truncation),
                "truncated_context": bool(prompt.was_truncated),
            }
            index_handle.write(json.dumps(index_entry, ensure_ascii=False) + "\n")
            index_entries.append(index_entry)
            shard_records.append(record)
            question_token_counts.append(question_token_count)
            max_final_sender_input_length = max(
                max_final_sender_input_length,
                int(prompt.token_length_after_truncation),
            )
            num_truncated_examples += int(prompt.was_truncated)
            if len(shard_records) >= args.shard_size:
                flush_shard()
    flush_shard()

    shard_files = [args.output_cache_dir / f"shard_{index:05d}.pt" for index in range(shard_index)]
    total_cache_size_mb = sum(path.stat().st_size for path in shard_files) / (1024 * 1024)
    manifest = {
        "cache_format_version": C2C_QUESTION_KV_CACHE_FORMAT_VERSION,
        "dataset": "qasper",
        "split": args.split,
        "sender_model": args.sender_model_name_or_path,
        "sender_layers": [int(layer) for layer in sender_layer_indices],
        "sender_layer_dims": sender_layer_dims,
        "max_context_tokens": int(args.max_context_tokens),
        "max_sender_input_length": int(args.max_sender_input_length),
        "dtype": args.dtype,
        "shard_size": int(args.shard_size),
        "num_samples": len(index_entries),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "prompt_order": "context_then_question",
        "mapped_kv_segment": "question",
    }
    write_json(args.output_cache_dir / "manifest.json", manifest)
    summary = {
        "output_cache_dir": str(args.output_cache_dir),
        "num_samples": len(index_entries),
        "num_shards": len(shard_files),
        "total_cache_size_mb": total_cache_size_mb,
        "avg_question_token_count": (
            sum(question_token_counts) / len(question_token_counts)
            if question_token_counts
            else 0.0
        ),
        "max_question_token_count": max(question_token_counts) if question_token_counts else 0,
        "max_final_sender_input_length": int(max_final_sender_input_length),
        "num_truncated_examples": int(num_truncated_examples),
        "sender_layers": [int(layer) for layer in sender_layer_indices],
        "dtype": args.dtype,
    }
    write_json(args.output_cache_dir / "build_summary.json", summary)
    print(
        "[build_c2c_question_kv_cache] "
        f"samples={summary['num_samples']} shards={summary['num_shards']} "
        f"size_mb={summary['total_cache_size_mb']:.2f} output={args.output_cache_dir}"
    )


if __name__ == "__main__":
    main()
