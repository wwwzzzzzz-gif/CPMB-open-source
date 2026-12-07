from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch

try:
    from cpmb.data.dataset_loader import load_jsonl_dataset
    from cpmb.modules.packet_builder import DEFAULT_SENDER_LAYER_INDICES
    from cpmb.modules.packet_types import CachedSenderState
    from cpmb.modules.sender_packet_builder import extract_context_value_caches
    from cpmb.eval.model_wrappers import load_causal_lm, resolve_device
    from cpmb.utils.config import ensure_project_dirs, get_project_paths
    from cpmb.utils.experiment_config import SenderCacheBuildConfig
except ImportError:
    sys.path.append(str(Path(__file__).resolve().parents[2]))
    from cpmb.data.dataset_loader import load_jsonl_dataset
    from cpmb.modules.packet_builder import DEFAULT_SENDER_LAYER_INDICES
    from cpmb.modules.packet_types import CachedSenderState
    from cpmb.modules.sender_packet_builder import extract_context_value_caches
    from cpmb.eval.model_wrappers import load_causal_lm, resolve_device
    from cpmb.utils.config import ensure_project_dirs, get_project_paths
    from cpmb.utils.experiment_config import SenderCacheBuildConfig


DEFAULT_SENDER_MODEL_NAME = "meta-llama/Llama-3.1-8B-Instruct"


class SenderStateCache:
    def __init__(self, cache_dir: str | Path) -> None:
        self.cache_dir = Path(cache_dir).expanduser().resolve()
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def get_path(self, sample_id: str) -> Path:
        return self.cache_dir / f"{sample_id}.pt"

    def exists(self, sample_id: str) -> bool:
        return self.get_path(sample_id).is_file()

    def save(self, record: CachedSenderState) -> Path:
        path = self.get_path(record.sample_id)
        payload = {
            "sample_id": record.sample_id,
            "cache_version": record.cache_version,
            "sender_layer_indices": record.sender_layer_indices,
            "sender_total_num_layers": record.metadata.get("sender_total_num_layers"),
            "layer_values": {
                str(layer_index): tensor.detach().cpu()
                for layer_index, tensor in record.layer_values.items()
            },
            "layer_keys": {
                str(layer_index): tensor.detach().cpu()
                for layer_index, tensor in record.layer_keys.items()
            },
            "token_positions": (
                record.token_positions.detach().cpu()
                if hasattr(record.token_positions, "detach")
                else record.token_positions
            ),
            "token_ids": (
                record.token_ids.detach().cpu()
                if hasattr(record.token_ids, "detach")
                else record.token_ids
            ),
            "question_key_summaries": {
                str(layer_index): tensor.detach().cpu()
                for layer_index, tensor in record.question_key_summaries.items()
            },
            "metadata": record.metadata,
        }
        torch.save(payload, path)
        return path

    def load(self, sample_id: str) -> CachedSenderState:
        payload = torch.load(self.get_path(sample_id), map_location="cpu")
        metadata = dict(payload.get("metadata", {}))
        metadata.setdefault("cache_version", payload.get("cache_version", "v1"))
        metadata.setdefault(
            "sender_layer_indices",
            payload.get("sender_layer_indices"),
        )
        metadata.setdefault(
            "sender_total_num_layers",
            payload.get("sender_total_num_layers", metadata.get("sender_vcache_num_layers")),
        )
        return CachedSenderState(
            sample_id=str(payload["sample_id"]),
            layer_values={
                int(layer_index): tensor
                for layer_index, tensor in payload["layer_values"].items()
            },
            layer_keys={
                int(layer_index): tensor
                for layer_index, tensor in payload.get("layer_keys", {}).items()
            },
            token_positions=payload.get("token_positions"),
            token_ids=payload.get("token_ids"),
            question_key_summaries={
                int(layer_index): tensor
                for layer_index, tensor in payload.get("question_key_summaries", {}).items()
            },
            metadata=metadata,
        )


def infer_sender_layer_spec_from_cache(
    cache_dir: str | Path,
) -> tuple[list[int], dict[int, int]]:
    cache_path = Path(cache_dir).expanduser().resolve()
    if not cache_path.is_dir():
        raise FileNotFoundError(f"Sender cache directory does not exist: {cache_path}")

    first_cache_file = next(iter(sorted(cache_path.glob("*.pt"))), None)
    if first_cache_file is None:
        raise FileNotFoundError(
            f"No sender cache files were found in: {cache_path}"
        )

    payload = torch.load(first_cache_file, map_location="cpu")
    layer_values = payload.get("layer_values", {})
    if not isinstance(layer_values, dict) or not layer_values:
        raise ValueError(
            "Cached sender state is missing valid layer_values: "
            f"{first_cache_file}"
        )

    payload_layer_indices = payload.get("sender_layer_indices")
    if isinstance(payload_layer_indices, list) and payload_layer_indices:
        layer_indices = sorted(int(layer_index) for layer_index in payload_layer_indices)
    else:
        layer_indices = sorted(int(layer_index) for layer_index in layer_values.keys())
    layer_input_dims = {
        int(layer_index): int(layer_values[str(layer_index)].shape[-1])
        if str(layer_index) in layer_values
        else int(layer_values[layer_index].shape[-1])
        for layer_index in layer_indices
    }
    return layer_indices, layer_input_dims


def parse_layer_indices(raw_value: str | None) -> list[int]:
    if not raw_value:
        return list(DEFAULT_SENDER_LAYER_INDICES)
    return [int(item.strip()) for item in raw_value.split(",") if item.strip()]


def resolve_default_input_path() -> Path:
    paths = get_project_paths()
    candidates = (
        paths.data.truncated / "qasper" / "qasper_train_trunc4096.jsonl",
        paths.data.splits / "qasper_train_small.jsonl",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[0]


def resolve_default_output_dir() -> Path:
    paths = ensure_project_dirs()
    return paths.cache.sender_states / "qasper_train"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build sender-side context V-cache feature cache for CPMB."
    )
    parser.add_argument(
        "--input_path",
        type=Path,
        default=resolve_default_input_path(),
        help="Input truncated JSONL dataset path.",
    )
    parser.add_argument(
        "--sender_model_name_or_path",
        type=str,
        default=DEFAULT_SENDER_MODEL_NAME,
        help="Sender model name or local checkpoint path.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=resolve_default_output_dir(),
        help="Output directory for cached sender states.",
    )
    parser.add_argument(
        "--sender_layer_indices",
        type=str,
        default="18,22,26,30",
        help="Comma-separated sender layer indices to cache.",
    )
    parser.add_argument(
        "--max_sender_input_length",
        type=int,
        default=4096,
        help="Maximum sender prompt token length.",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="Only cache the first N samples.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Execution device: auto, cpu, or cuda.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing cache files if present.",
    )
    return parser


def build_cached_sender_state(
    loaded_sender_model: Any,
    sample: Any,
    sender_layer_indices: list[int],
    max_sender_input_length: int,
) -> CachedSenderState:
    extracted = extract_context_value_caches(
        loaded_sender_model=loaded_sender_model,
        question=sample.question,
        context=sample.context,
        selected_layer_indices=sender_layer_indices,
        max_input_length=max_sender_input_length,
    )
    return CachedSenderState(
        sample_id=sample.id,
        layer_keys={
            layer_index: tensor.detach().cpu()
            for layer_index, tensor in extracted.layer_keys.items()
        },
        layer_values={
            layer_index: tensor.detach().cpu()
            for layer_index, tensor in extracted.layer_values.items()
        },
        token_positions=extracted.token_positions.detach().cpu(),
        token_ids=extracted.token_ids.detach().cpu(),
        question_key_summaries={
            layer_index: tensor.detach().cpu()
            for layer_index, tensor in extracted.question_key_summaries.items()
        },
        metadata={
            "cache_version": extracted.cache_version,
            "question_token_start": extracted.question_token_start,
            "question_token_length": extracted.question_token_length,
            "sender_prompt_token_length": extracted.input_token_length,
            "original_sender_prompt_token_length": extracted.original_input_token_length,
            "sender_input_token_length": extracted.input_token_length,
            "context_token_start": extracted.context_token_start,
            "original_context_token_length": extracted.original_context_token_length,
            "context_token_length": extracted.context_token_length,
            "adjusted_context_token_length": extracted.adjusted_context_token_length,
            "prompt_was_truncated": extracted.prompt_was_truncated,
            "context_selection_mode": extracted.context_selection_mode,
            "sender_total_num_layers": extracted.num_layers,
            "sender_vcache_num_layers": extracted.num_layers,
            "sender_vcache_num_key_value_heads": extracted.num_key_value_heads,
            "sender_vcache_head_dim": extracted.head_dim,
            "sender_layer_indices": sender_layer_indices,
        },
    )


def build_sender_cache_config(args: argparse.Namespace) -> SenderCacheBuildConfig:
    return SenderCacheBuildConfig(
        sender_model_name_or_path=args.sender_model_name_or_path,
        input_path=args.input_path.expanduser().resolve(),
        output_dir=args.output_dir.expanduser().resolve(),
        device=args.device,
        sender_layer_indices=parse_layer_indices(args.sender_layer_indices),
        max_sender_input_length=args.max_sender_input_length,
        max_samples=args.max_samples,
        overwrite=args.overwrite,
    )


def main() -> None:
    args = build_arg_parser().parse_args()
    config = build_sender_cache_config(args)
    input_path = config.input_path
    output_dir = config.output_dir

    if not input_path.is_file():
        raise FileNotFoundError(f"Input file does not exist: {input_path}")
    if config.max_sender_input_length <= 0:
        raise ValueError("--max_sender_input_length must be positive.")
    if config.max_samples is not None and config.max_samples <= 0:
        raise ValueError("--max_samples must be positive when provided.")

    samples = load_jsonl_dataset(input_path)
    if config.max_samples is not None:
        samples = samples[: config.max_samples]

    resolved_device = resolve_device(config.device)
    loaded_sender_model = load_causal_lm(
        model_name_or_path=config.sender_model_name_or_path,
        device=resolved_device,
    )
    cache = SenderStateCache(output_dir)

    print(f"[packet_cache] config: {json.dumps(config.to_dict(), ensure_ascii=False)}")
    print(f"[packet_cache] total_samples: {len(samples)}")

    written = 0
    skipped = 0
    truncated = 0
    for index, sample in enumerate(samples, start=1):
        if cache.exists(sample.id) and not config.overwrite:
            skipped += 1
            continue

        record = build_cached_sender_state(
            loaded_sender_model=loaded_sender_model,
            sample=sample,
            sender_layer_indices=config.sender_layer_indices,
            max_sender_input_length=config.max_sender_input_length,
        )
        cache.save(record)
        written += 1
        truncated += int(bool(record.metadata.get("prompt_was_truncated")))
        if index <= 3:
            print(
                "[packet_cache] sample "
                f"id={sample.id} "
                f"sender_prompt_token_length={record.metadata['sender_prompt_token_length']} "
                f"original_sender_prompt_token_length="
                f"{record.metadata['original_sender_prompt_token_length']} "
                f"original_context_token_length="
                f"{record.metadata['original_context_token_length']} "
                f"adjusted_context_token_length="
                f"{record.metadata['adjusted_context_token_length']} "
                f"prompt_was_truncated={record.metadata['prompt_was_truncated']}"
            )

    summary = {
        "written": written,
        "skipped": skipped,
        "prompt_truncated": truncated,
        "output_dir": str(output_dir),
    }
    print(f"[packet_cache] summary: {json.dumps(summary, ensure_ascii=False)}")


if __name__ == "__main__":
    main()
