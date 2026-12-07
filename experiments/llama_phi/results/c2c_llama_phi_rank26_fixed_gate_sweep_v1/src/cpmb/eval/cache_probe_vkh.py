from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

try:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset
except ImportError:
    torch = None
    nn = None
    DataLoader = None
    TensorDataset = None

try:
    from cpmb.eval.model_wrappers import (
        resolve_device,
        resolve_model_name_or_path,
        should_use_local_files_only,
    )
except ImportError:
    sys.path.append(str(Path(__file__).resolve().parents[2]))
    from cpmb.eval.model_wrappers import (
        resolve_device,
        resolve_model_name_or_path,
        should_use_local_files_only,
    )


REPRESENTATIONS = (
    "k_mean",
    "v_mean",
    "h_mean",
    "k_topk_by_knorm_m",
    "k_topk_by_knorm_dedup_m",
    "v_random_m",
    "v_topk_by_knorm_m",
    "v_topk_by_knorm_dedup_m",
)
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
SINGLE_FILE_SMOKE_WARNING = (
    "single-file dataset_path is used for pipeline smoke test only; "
    "train/val/test share the same source file and probe metrics should not "
    "be reported as valid experimental results."
)
MISSING_TEST_WARNING = "No independent test split found; metrics are not paper-ready."


def require_torch() -> Any:
    if torch is None:
        raise ImportError(
            "torch is required for cache extraction and probe training. "
            "Activate the CPMB ML environment before running extract/train modes."
        )
    return torch


@dataclass(frozen=True)
class MCQASample:
    sample_id: str
    question: str
    choices: list[str]
    label: int
    context: str = ""


@dataclass(frozen=True)
class MCQALoadResult:
    samples: list[MCQASample]
    skipped: dict[str, int]


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def coerce_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def coerce_choices(value: Any, record: dict[str, Any]) -> tuple[list[str], list[str]]:
    if isinstance(value, dict):
        texts = value.get("text") or value.get("texts") or value.get("choices")
        labels = value.get("label") or value.get("labels")
        if isinstance(texts, list):
            if isinstance(labels, list) and len(labels) == len(texts):
                pairs = []
                for label, text in zip(labels, texts):
                    label_text = coerce_text(label).strip().upper()
                    index = LETTERS.find(label_text[:1])
                    if index < 0 and label_text.isdigit():
                        index = int(label_text) - 1
                    pairs.append(
                        (
                            index if index >= 0 else len(pairs),
                            coerce_text(text),
                            coerce_text(label),
                        )
                    )
                ordered = sorted(pairs, key=lambda item: item[0])
                return [text for _, text, _ in ordered], [label for _, _, label in ordered]
            return [coerce_text(item) for item in texts], []
        keys = sorted(value)
        return [coerce_text(value[key]) for key in keys], [coerce_text(key) for key in keys]

    if isinstance(value, list):
        choices: list[str] = []
        labels: list[str] = []
        for item in value:
            if isinstance(item, dict):
                choices.append(
                    coerce_text(
                        item.get("text")
                        or item.get("content")
                        or item.get("choice")
                        or item.get("answer")
                    )
                )
                labels.append(coerce_text(item.get("label") or item.get("key") or ""))
            else:
                choices.append(coerce_text(item))
                labels.append("")
        return choices, labels if any(label.strip() for label in labels) else []

    field_choices = []
    field_labels = []
    for key in ("A", "B", "C", "D", "a", "b", "c", "d"):
        if key in record:
            field_choices.append(coerce_text(record[key]))
            field_labels.append(key)
    return field_choices, field_labels


def coerce_label(value: Any, choices: list[str], choice_labels: list[str]) -> int | None:
    if isinstance(value, int):
        if 0 <= value < 4:
            return value
        if 1 <= value <= 4:
            return value - 1

    text = coerce_text(value).strip()
    if not text:
        return None
    if choice_labels:
        normalized_label = text.casefold().strip()
        for index, choice_label in enumerate(choice_labels[:4]):
            if normalized_label == choice_label.casefold().strip():
                return index
    upper = text.upper()
    if upper[:1] in "ABCD":
        return "ABCD".index(upper[:1])
    if text.isdigit():
        number = int(text)
        if 1 <= number <= 4:
            return number - 1
        if 0 <= number < 4:
            return number

    normalized = text.casefold().strip()
    for index, choice in enumerate(choices[:4]):
        if normalized == choice.casefold().strip():
            return index
    return None


def parse_mcqa_record(record: dict[str, Any], line_number: int) -> tuple[MCQASample | None, str | None]:
    question = coerce_text(
        record.get("question") or record.get("query") or record.get("input")
    ).strip()
    raw_choices, raw_choice_labels = coerce_choices(
        record.get("choices") or record.get("options"), record
    )
    choices = []
    choice_labels = []
    for index, choice in enumerate(raw_choices):
        stripped = choice.strip()
        if not stripped:
            continue
        choices.append(stripped)
        choice_labels.append(raw_choice_labels[index] if index < len(raw_choice_labels) else "")
    if not question:
        return None, "skipped_no_question"
    if len(choices) < 2:
        return None, "skipped_no_choices"
    if len(choices) != 4:
        return None, "skipped_non_4_choices"
    answer = (
        record.get("answer")
        if "answer" in record
        else record.get("label", record.get("answerKey", record.get("gold")))
    )
    label = coerce_label(answer, choices, choice_labels)
    if label is None:
        return None, "skipped_invalid_label"
    if label >= 4:
        return None, "skipped_label_out_of_range"

    context_parts = [
        coerce_text(record.get(key)).strip()
        for key in ("fact", "fact1", "fact2")
        if coerce_text(record.get(key)).strip()
    ]
    if not context_parts:
        context_parts = [
            coerce_text(record.get(key)).strip()
            for key in ("context", "passage", "hint")
            if coerce_text(record.get(key)).strip()
        ][:1]
    context = "\n".join(context_parts)
    sample_id = coerce_text(record.get("id")).strip() or f"line_{line_number}"
    return MCQASample(
        sample_id=sample_id,
        question=question,
        choices=choices[:4],
        label=label,
        context=context,
    ), None


def empty_skip_stats() -> dict[str, int]:
    return {
        "skipped_invalid_json": 0,
        "skipped_invalid_record": 0,
        "skipped_no_question": 0,
        "skipped_no_choices": 0,
        "skipped_invalid_label": 0,
        "skipped_non_4_choices": 0,
        "skipped_label_out_of_range": 0,
    }


def format_skip_stats(skipped: dict[str, int]) -> str:
    return ", ".join(f"{key}={value}" for key, value in skipped.items() if value)


def load_jsonl_mcqa(path: Path, max_samples: int) -> MCQALoadResult:
    if not path.is_file():
        raise FileNotFoundError(f"Dataset file does not exist: {path}")
    samples: list[MCQASample] = []
    skipped = empty_skip_stats()
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                skipped["skipped_invalid_json"] += 1
                continue
            if not isinstance(record, dict):
                skipped["skipped_invalid_record"] += 1
                continue
            sample, skip_reason = parse_mcqa_record(record, line_number)
            if sample is None:
                skipped[skip_reason or "skipped_invalid_record"] += 1
                continue
            samples.append(sample)
            if max_samples > 0 and len(samples) >= max_samples:
                break
    skipped_text = format_skip_stats(skipped)
    print(
        f"[cache_probe_vkh] loaded {len(samples)} samples from {path}"
        + (f" (skipped: {skipped_text})" if skipped_text else "")
    )
    return MCQALoadResult(samples=samples, skipped=skipped)


def resolve_split_path(dataset_path: str, dataset_name: str, split: str) -> Path | None:
    base = Path(dataset_path).expanduser()
    if base.is_file():
        return base.resolve()
    if not base.exists():
        return None

    split_names = [split]
    if split == "validation":
        split_names.append("val")
    elif split == "val":
        split_names.append("validation")

    candidates = []
    for split_name in split_names:
        candidates.extend(
            [
                base / f"{split_name}.jsonl",
                base / f"{dataset_name}_{split_name}.jsonl",
                base / f"{dataset_name}-{split_name}.jsonl",
                base / dataset_name / f"{split_name}.jsonl",
                base / dataset_name / f"{dataset_name}_{split_name}.jsonl",
            ]
        )
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    return None


def is_single_file_dataset_path(dataset_path: str) -> bool:
    return Path(dataset_path).expanduser().is_file()


def build_prompt(sample: MCQASample) -> str:
    lines = [f"Question: {sample.question.strip()}"]
    for index, choice in enumerate(sample.choices):
        lines.append(f"{LETTERS[index]}. {choice.strip()}")
    if sample.context:
        lines.append(f"Context: {sample.context.strip()}")
    return "\n".join(lines).strip()


def parse_layers(raw_layers: str, num_hidden_layers: int | None = None) -> list[int]:
    if raw_layers.strip():
        layers = [int(item.strip()) for item in raw_layers.split(",") if item.strip()]
    elif num_hidden_layers is not None:
        layers = list(range(num_hidden_layers))
    else:
        raise ValueError("--layers is required when the model config is unavailable.")

    if not layers:
        raise ValueError("--layers did not contain any layer ids.")
    if any(layer < 0 for layer in layers):
        raise ValueError("--layers cannot contain negative layer ids.")
    if num_hidden_layers is not None:
        invalid = [layer for layer in layers if layer >= num_hidden_layers]
        if invalid:
            raise ValueError(
                f"Layer ids exceed model depth {num_hidden_layers}: {invalid}"
            )
    return layers


def resolve_torch_dtype(raw_dtype: str, device: str) -> Any:
    if raw_dtype == "auto":
        return "auto" if device == "cuda" else None
    mapping = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    return mapping[raw_dtype]


def load_probe_model(args: argparse.Namespace) -> tuple[Any, Any, str]:
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise ImportError("transformers is required for cache extraction.") from exc

    resolved_device = resolve_device(args.device)
    resolved_model = resolve_model_name_or_path(args.model_name_or_path)
    local_files_only = should_use_local_files_only(args.model_name_or_path)
    if not Path(args.model_name_or_path).expanduser().exists() and not args.allow_remote_model:
        local_files_only = True

    tokenizer = AutoTokenizer.from_pretrained(
        resolved_model,
        use_fast=True,
        trust_remote_code=True,
        local_files_only=local_files_only,
    )
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = resolve_torch_dtype(args.torch_dtype, resolved_device)
    model_kwargs = {
        "trust_remote_code": True,
        "local_files_only": local_files_only,
    }
    if dtype is not None:
        model_kwargs["dtype"] = dtype
    try:
        model = AutoModelForCausalLM.from_pretrained(resolved_model, **model_kwargs)
    except TypeError:
        if "dtype" in model_kwargs:
            model_kwargs["torch_dtype"] = model_kwargs.pop("dtype")
        model = AutoModelForCausalLM.from_pretrained(resolved_model, **model_kwargs)
    model.to(resolved_device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return tokenizer, model, resolved_device


def flatten_kv(kv_tensor: torch.Tensor) -> torch.Tensor:
    # HF KV cache is usually [batch, kv_heads, seq_len, head_dim].
    if kv_tensor.ndim != 4:
        raise ValueError(f"Expected 4D KV tensor, got shape={tuple(kv_tensor.shape)}")
    return kv_tensor.permute(0, 2, 1, 3).contiguous().view(
        kv_tensor.shape[0], kv_tensor.shape[2], -1
    )


def masked_mean(sequence: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask = mask.to(device=sequence.device, dtype=sequence.dtype)
    denom = mask.sum(dim=1, keepdim=True).clamp_min(1.0)
    return (sequence * mask.unsqueeze(-1)).sum(dim=1) / denom


def selected_mean(sequence: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    if indices.numel() == 0:
        return sequence.mean(dim=0)
    return sequence.index_select(0, indices.to(sequence.device)).mean(dim=0)


def random_v_mean(
    v_seq: torch.Tensor,
    valid_indices: torch.Tensor,
    selection_m: int,
    generator: torch.Generator,
) -> torch.Tensor:
    if valid_indices.numel() <= selection_m:
        return selected_mean(v_seq, valid_indices)
    order = torch.randperm(valid_indices.numel(), generator=generator)[:selection_m]
    return selected_mean(v_seq, valid_indices[order])


def topk_by_knorm_indices(
    k_seq: torch.Tensor,
    valid_indices: torch.Tensor,
    selection_m: int,
) -> torch.Tensor:
    if valid_indices.numel() == 0:
        return torch.empty(0, dtype=torch.long)
    k_valid = k_seq.index_select(0, valid_indices.to(k_seq.device)).float()
    scores = torch.linalg.vector_norm(k_valid, dim=-1)
    count = min(selection_m, scores.numel())
    top_local = torch.topk(scores, k=count, largest=True).indices.cpu()
    return valid_indices[top_local]


def topk_by_knorm_mean(
    k_seq: torch.Tensor,
    sequence: torch.Tensor,
    valid_indices: torch.Tensor,
    selection_m: int,
) -> torch.Tensor:
    selected_indices = topk_by_knorm_indices(k_seq, valid_indices, selection_m)
    return selected_mean(sequence, selected_indices)


def topk_by_knorm_dedup_indices(
    k_seq: torch.Tensor,
    valid_indices: torch.Tensor,
    selection_m: int,
    dedup_threshold: float,
) -> torch.Tensor:
    if valid_indices.numel() == 0:
        return torch.empty(0, dtype=torch.long)
    k_valid = k_seq.index_select(0, valid_indices.to(k_seq.device)).float()
    scores = torch.linalg.vector_norm(k_valid, dim=-1)
    order = torch.argsort(scores, descending=True).cpu()
    normalized = torch.nn.functional.normalize(k_valid.cpu(), p=2, dim=-1)

    selected: list[int] = []
    selected_set: set[int] = set()
    for local_index in order.tolist():
        if not selected:
            selected.append(local_index)
            selected_set.add(local_index)
        else:
            sims = normalized[local_index].matmul(normalized[selected].T)
            if float(sims.max().item()) <= dedup_threshold:
                selected.append(local_index)
                selected_set.add(local_index)
        if len(selected) >= selection_m:
            break

    if len(selected) < min(selection_m, valid_indices.numel()):
        for local_index in order.tolist():
            if local_index not in selected_set:
                selected.append(local_index)
                selected_set.add(local_index)
            if len(selected) >= selection_m:
                break

    selected_local = torch.tensor(selected[:selection_m], dtype=torch.long)
    return valid_indices[selected_local]


def topk_by_knorm_dedup_mean(
    k_seq: torch.Tensor,
    sequence: torch.Tensor,
    valid_indices: torch.Tensor,
    selection_m: int,
    dedup_threshold: float,
) -> torch.Tensor:
    selected_indices = topk_by_knorm_dedup_indices(
        k_seq,
        valid_indices,
        selection_m,
        dedup_threshold,
    )
    return selected_mean(sequence, selected_indices)


def normalize_past_key_values(past_key_values: Any) -> Any:
    if hasattr(past_key_values, "to_legacy_cache"):
        return past_key_values.to_legacy_cache()
    if hasattr(past_key_values, "layers"):
        return [
            (layer.keys, layer.values)
            for layer in past_key_values.layers
            if getattr(layer, "keys", None) is not None
            and getattr(layer, "values", None) is not None
        ]
    return past_key_values


def extract_features_for_split(
    *,
    split_name: str,
    samples: list[MCQASample],
    tokenizer: Any,
    model: Any,
    device: str,
    layers: list[int],
    args: argparse.Namespace,
) -> dict[str, Any]:
    labels: list[int] = []
    feature_lists: dict[str, dict[int, list[torch.Tensor]]] = {
        rep: {layer: [] for layer in layers} for rep in REPRESENTATIONS
    }
    generator = torch.Generator(device="cpu")
    generator.manual_seed(args.seed + {"train": 0, "val": 100_000, "test": 200_000}.get(split_name, 300_000))

    prompts = [build_prompt(sample) for sample in samples]
    model_name = args.model_name_or_path
    for start in range(0, len(samples), args.feature_batch_size):
        batch_samples = samples[start : start + args.feature_batch_size]
        batch_prompts = prompts[start : start + args.feature_batch_size]
        encoded = tokenizer(
            batch_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=args.max_length,
        )
        encoded = {
            key: value
            for key, value in encoded.items()
            if key in {"input_ids", "attention_mask", "position_ids"}
        }
        encoded = {key: value.to(device) for key, value in encoded.items()}
        attention_mask = encoded["attention_mask"].bool()

        try:
            with torch.inference_mode():
                outputs = model(
                    **encoded,
                    output_hidden_states=True,
                    use_cache=True,
                    return_dict=True,
                )
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                raise RuntimeError(
                    "CUDA OOM during feature extraction. Try reducing "
                    "--max_length or --feature_batch_size, or use a smaller "
                    "--layers set."
                ) from exc
            raise

        past_key_values = normalize_past_key_values(outputs.past_key_values)
        hidden_states = outputs.hidden_states

        for batch_index, sample in enumerate(batch_samples):
            labels.append(sample.label)
            valid_indices = torch.nonzero(
                attention_mask[batch_index].detach().cpu(), as_tuple=False
            ).flatten()
            for layer in layers:
                key = flatten_kv(past_key_values[layer][0])[batch_index]
                value = flatten_kv(past_key_values[layer][1])[batch_index]
                hidden = hidden_states[layer + 1][batch_index]

                seq_len = min(key.shape[0], value.shape[0], hidden.shape[0])
                clipped_valid = valid_indices[valid_indices < seq_len]
                mask = torch.zeros(1, seq_len, dtype=torch.bool, device=device)
                if clipped_valid.numel() > 0:
                    mask[0, clipped_valid.to(device)] = True
                else:
                    mask[0, :seq_len] = True
                    clipped_valid = torch.arange(seq_len)

                key = key[:seq_len]
                value = value[:seq_len]
                hidden = hidden[:seq_len]

                feature_lists["k_mean"][layer].append(masked_mean(key.unsqueeze(0), mask)[0].float().cpu())
                feature_lists["v_mean"][layer].append(masked_mean(value.unsqueeze(0), mask)[0].float().cpu())
                feature_lists["h_mean"][layer].append(masked_mean(hidden.unsqueeze(0), mask)[0].float().cpu())
                feature_lists["v_random_m"][layer].append(
                    random_v_mean(value, clipped_valid, args.selection_m, generator).float().cpu()
                )
                topk_indices = topk_by_knorm_indices(key, clipped_valid, args.selection_m)
                dedup_indices = topk_by_knorm_dedup_indices(
                    key,
                    clipped_valid,
                    args.selection_m,
                    args.dedup_threshold,
                )
                # Selected-K baselines compare selected K vs selected V under
                # the same K-guided token selection.
                feature_lists["k_topk_by_knorm_m"][layer].append(
                    selected_mean(key, topk_indices).float().cpu()
                )
                feature_lists["v_topk_by_knorm_m"][layer].append(
                    selected_mean(value, topk_indices).float().cpu()
                )
                feature_lists["k_topk_by_knorm_dedup_m"][layer].append(
                    selected_mean(key, dedup_indices).float().cpu()
                )
                feature_lists["v_topk_by_knorm_dedup_m"][layer].append(
                    selected_mean(value, dedup_indices).float().cpu()
                )

        del outputs, past_key_values, hidden_states, encoded
        if device == "cuda":
            torch.cuda.empty_cache()
        processed = min(start + args.feature_batch_size, len(samples))
        if processed == len(samples) or processed % args.progress_interval == 0:
            print(
                f"[cache_probe_vkh] extracted {split_name}: "
                f"{processed}/{len(samples)} samples"
            )

    features = {
        rep: {
            layer: torch.stack(values) if values else torch.empty(0)
            for layer, values in layer_map.items()
        }
        for rep, layer_map in feature_lists.items()
    }
    return {
        "labels": torch.tensor(labels, dtype=torch.long),
        "layers": layers,
        "features": features,
        "meta": {
            "dataset": args.dataset_name,
            "model": model_name,
            "split": split_name,
            "num_samples": len(labels),
            "selection_m": args.selection_m,
            "dedup_threshold": args.dedup_threshold,
            "max_length": args.max_length,
            "feature_batch_size": args.feature_batch_size,
            "seed": args.seed,
        },
    }


def run_extract(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    output_dir = Path(args.output_dir)
    feature_dir = output_dir / "features"
    feature_dir.mkdir(parents=True, exist_ok=True)
    single_file_smoke_only = is_single_file_dataset_path(args.dataset_path)
    if single_file_smoke_only:
        print(f"[cache_probe_vkh] WARNING: {SINGLE_FILE_SMOKE_WARNING}")

    tokenizer, model, device = load_probe_model(args)
    layers = parse_layers(args.layers, getattr(model.config, "num_hidden_layers", None))
    split_specs = [
        ("train", args.split_train, args.max_samples_train),
        ("val", args.split_val, args.max_samples_val),
        ("test", args.split_test, args.max_samples_test),
    ]
    for save_name, split, max_samples in split_specs:
        split_path = resolve_split_path(args.dataset_path, args.dataset_name, split)
        if split_path is None:
            if save_name == "test":
                print(f"[cache_probe_vkh] no test split found for {split}; skipping")
                continue
            raise FileNotFoundError(
                f"Could not resolve {save_name} split '{split}' under {args.dataset_path}"
            )
        load_result = load_jsonl_mcqa(split_path, max_samples)
        samples = load_result.samples
        if not samples:
            raise RuntimeError(f"No usable MCQA samples found in {split_path}")
        payload = extract_features_for_split(
            split_name=save_name,
            samples=samples,
            tokenizer=tokenizer,
            model=model,
            device=device,
            layers=layers,
            args=args,
        )
        payload["meta"]["dataset_path"] = args.dataset_path
        payload["meta"]["split_path"] = str(split_path)
        payload["meta"]["single_file_smoke_only"] = single_file_smoke_only
        payload["meta"]["single_file_smoke_warning"] = (
            SINGLE_FILE_SMOKE_WARNING if single_file_smoke_only else ""
        )
        payload["meta"]["skipped"] = load_result.skipped
        output_path = feature_dir / f"{save_name}_features.pt"
        torch.save(payload, output_path)
        print(f"[cache_probe_vkh] saved {output_path}")


def accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    if labels.numel() == 0:
        return float("nan")
    return float((logits.argmax(dim=-1) == labels).float().mean().item())


def eval_probe(
    model: nn.Module,
    features: torch.Tensor,
    labels: torch.Tensor,
    device: str,
    mean: torch.Tensor,
    std: torch.Tensor,
) -> float:
    if features.numel() == 0:
        return float("nan")
    model.eval()
    with torch.no_grad():
        x = ((features.float() - mean) / std).to(device)
        y = labels.to(device)
        return accuracy(model(x), y)


def train_one_probe(
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    val_x: torch.Tensor | None,
    val_y: torch.Tensor | None,
    test_x: torch.Tensor | None,
    test_y: torch.Tensor | None,
    args: argparse.Namespace,
) -> dict[str, Any]:
    device = resolve_device(args.device)
    train_x = train_x.float()
    mean = train_x.mean(dim=0, keepdim=True)
    std = train_x.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-6)
    train_x_norm = (train_x - mean) / std

    model = nn.Linear(train_x.shape[1], 4).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.probe_lr, weight_decay=args.probe_weight_decay
    )
    criterion = nn.CrossEntropyLoss()
    loader = DataLoader(
        TensorDataset(train_x_norm, train_y),
        batch_size=args.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
    )

    best_state = None
    best_epoch = 0
    best_score = -math.inf
    last_train_acc = float("nan")
    for epoch in range(1, args.probe_epochs + 1):
        model.train()
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(batch_x), batch_y)
            loss.backward()
            optimizer.step()

        last_train_acc = eval_probe(model, train_x, train_y, device, mean, std)
        val_acc = (
            eval_probe(model, val_x, val_y, device, mean, std)
            if val_x is not None and val_y is not None
            else float("nan")
        )
        score = val_acc if not math.isnan(val_acc) else last_train_acc
        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    val_acc = (
        eval_probe(model, val_x, val_y, device, mean, std)
        if val_x is not None and val_y is not None
        else float("nan")
    )
    test_acc = (
        eval_probe(model, test_x, test_y, device, mean, std)
        if test_x is not None and test_y is not None
        else float("nan")
    )
    train_acc = eval_probe(model, train_x, train_y, device, mean, std)
    return {
        "feature_dim": int(train_x.shape[1]),
        "train_acc": train_acc,
        "val_acc": val_acc,
        "test_acc": test_acc,
        "best_epoch": best_epoch,
    }


def load_features(feature_dir: Path, split: str) -> dict[str, Any] | None:
    path = feature_dir / f"{split}_features.pt"
    if not path.is_file():
        return None
    return torch.load(path, map_location="cpu")


def collect_result_meta(
    args: argparse.Namespace,
    train_payload: dict[str, Any],
    val_payload: dict[str, Any] | None,
    test_payload: dict[str, Any] | None,
) -> dict[str, Any]:
    payloads = {
        "train": train_payload,
        "val": val_payload,
        "test": test_payload,
    }
    skipped_by_split: dict[str, dict[str, int]] = {}
    skipped_total = empty_skip_stats()
    single_file_smoke_only = False
    split_paths: dict[str, str] = {}
    sample_counts: dict[str, int] = {"train": 0, "val": 0, "test": 0}
    for split, payload in payloads.items():
        if payload is None:
            continue
        meta = payload.get("meta", {})
        sample_counts[split] = int(meta.get("num_samples", len(payload.get("labels", []))))
        single_file_smoke_only = single_file_smoke_only or bool(
            meta.get("single_file_smoke_only", False)
        )
        if meta.get("split_path"):
            split_paths[split] = str(meta["split_path"])
        skipped = meta.get("skipped", {})
        skipped_by_split[split] = {key: int(skipped.get(key, 0)) for key in empty_skip_stats()}
        for key, value in skipped_by_split[split].items():
            skipped_total[key] += value
    return {
        "dataset": args.dataset_name,
        "dataset_path": args.dataset_path,
        "split_paths": split_paths,
        "sample_counts": sample_counts,
        "single_file_smoke_only": single_file_smoke_only,
        "single_file_smoke_warning": SINGLE_FILE_SMOKE_WARNING if single_file_smoke_only else "",
        "test_split_missing": test_payload is None,
        "missing_test_warning": MISSING_TEST_WARNING if test_payload is None else "",
        "skipped_by_split": skipped_by_split,
        "skipped_total": skipped_total,
    }


def run_train_probe(args: argparse.Namespace) -> list[dict[str, Any]]:
    set_seed(args.seed)
    output_dir = Path(args.output_dir)
    feature_dir = output_dir / "features"
    train_payload = load_features(feature_dir, "train")
    val_payload = load_features(feature_dir, "val")
    test_payload = load_features(feature_dir, "test")
    if train_payload is None:
        raise FileNotFoundError(f"Missing train features in {feature_dir}")
    if val_payload is None:
        print("[cache_probe_vkh] validation features missing; selecting by train accuracy")
    result_meta = collect_result_meta(args, train_payload, val_payload, test_payload)
    if result_meta["single_file_smoke_only"]:
        print(f"[cache_probe_vkh] WARNING: {SINGLE_FILE_SMOKE_WARNING}")
    if result_meta["test_split_missing"]:
        print(f"[cache_probe_vkh] WARNING: {MISSING_TEST_WARNING}")
    for split, skipped in result_meta["skipped_by_split"].items():
        skipped_text = format_skip_stats(skipped)
        if skipped_text:
            print(f"[cache_probe_vkh] skipped samples for {split}: {skipped_text}")

    layers = list(train_payload["layers"])
    rows: list[dict[str, Any]] = []
    for representation in REPRESENTATIONS:
        for layer in layers:
            train_x = train_payload["features"][representation][layer]
            train_y = train_payload["labels"]
            val_x = val_payload["features"][representation][layer] if val_payload else None
            val_y = val_payload["labels"] if val_payload else None
            test_x = test_payload["features"][representation][layer] if test_payload else None
            test_y = test_payload["labels"] if test_payload else None
            metrics = train_one_probe(train_x, train_y, val_x, val_y, test_x, test_y, args)
            row = {
                "dataset": args.dataset_name,
                "model": train_payload.get("meta", {}).get("model", args.model_name_or_path or ""),
                "split": "test" if test_payload is not None else "validation",
                "layer": layer,
                "representation": representation,
                **metrics,
            }
            rows.append(row)
            print(
                "[cache_probe_vkh] probe "
                f"rep={representation} layer={layer} "
                f"val={row['val_acc']:.4f} test={row['test_acc']:.4f}"
            )

    write_results(output_dir, rows, args, result_meta)
    return rows


def format_float(value: Any) -> str:
    if isinstance(value, float):
        if math.isnan(value):
            return ""
        return f"{value:.6f}"
    return str(value)


def write_results(
    output_dir: Path,
    rows: list[dict[str, Any]],
    args: argparse.Namespace,
    result_meta: dict[str, Any],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "probe_results.csv"
    fieldnames = [
        "dataset",
        "model",
        "split",
        "layer",
        "representation",
        "feature_dim",
        "train_acc",
        "val_acc",
        "test_acc",
        "best_epoch",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: format_float(row.get(field, "")) for field in fieldnames})

    json_path = output_dir / "probe_results.json"
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump({"meta": result_meta, "rows": rows}, handle, indent=2)

    write_plots(output_dir, rows)
    write_summary(output_dir, rows, args, result_meta)
    print(f"[cache_probe_vkh] wrote {csv_path}")
    print(f"[cache_probe_vkh] wrote {json_path}")


def metric_value(row: dict[str, Any]) -> float:
    test_acc = float(row.get("test_acc", float("nan")))
    if not math.isnan(test_acc):
        return test_acc
    return float(row.get("val_acc", float("nan")))


def mean_metric(rows: Iterable[dict[str, Any]]) -> float:
    values = [metric_value(row) for row in rows if not math.isnan(metric_value(row))]
    if not values:
        return float("nan")
    return float(sum(values) / len(values))


def test_accuracy(row: dict[str, Any] | None) -> float:
    if row is None:
        return float("nan")
    return float(row.get("test_acc", float("nan")))


def find_result_row(
    rows: list[dict[str, Any]], representation: str, layer: int
) -> dict[str, Any] | None:
    for row in rows:
        if row["representation"] == representation and int(row["layer"]) == layer:
            return row
    return None


def best_test_delta_against_random(
    rows: list[dict[str, Any]], representation: str
) -> dict[str, Any]:
    deltas = []
    for layer in sorted({int(row["layer"]) for row in rows}):
        guided_row = find_result_row(rows, representation, layer)
        random_row = find_result_row(rows, "v_random_m", layer)
        guided_acc = test_accuracy(guided_row)
        random_acc = test_accuracy(random_row)
        if math.isnan(guided_acc) or math.isnan(random_acc):
            continue
        deltas.append(
            {
                "layer": layer,
                "guided_acc": guided_acc,
                "random_acc": random_acc,
                "delta": guided_acc - random_acc,
            }
        )
    if not deltas:
        return {
            "layer": None,
            "guided_acc": float("nan"),
            "random_acc": float("nan"),
            "delta": float("nan"),
            "mean_delta": float("nan"),
        }
    best = max(deltas, key=lambda item: item["delta"])
    best["mean_delta"] = float(sum(item["delta"] for item in deltas) / len(deltas))
    return best


def write_plots(output_dir: Path, rows: list[dict[str, Any]]) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[cache_probe_vkh] matplotlib is unavailable; using simple PIL plots")
        write_simple_plots(output_dir, rows)
        return

    def plot(path: Path, reps: tuple[str, ...], title: str) -> None:
        plt.figure(figsize=(8, 5))
        layers = sorted({int(row["layer"]) for row in rows})
        for rep in reps:
            y_values = []
            x_values = []
            for layer in layers:
                matches = [
                    row
                    for row in rows
                    if row["representation"] == rep and int(row["layer"]) == layer
                ]
                if not matches:
                    continue
                x_values.append(layer)
                y_values.append(metric_value(matches[0]))
            if x_values:
                plt.plot(x_values, y_values, marker="o", label=rep)
        plt.xlabel("layer")
        plt.ylabel("probe accuracy")
        plt.title(title)
        plt.grid(True, alpha=0.25)
        plt.legend()
        plt.tight_layout()
        plt.savefig(path, dpi=160)
        plt.close()

    plot(output_dir / "layerwise_probe_acc.png", ("k_mean", "v_mean", "h_mean"), "K/V/H mean probe accuracy")
    plot(
        output_dir / "selection_probe_acc.png",
        (
            "v_mean",
            "v_random_m",
            "k_topk_by_knorm_m",
            "v_topk_by_knorm_m",
            "k_topk_by_knorm_dedup_m",
            "v_topk_by_knorm_dedup_m",
        ),
        "K-guided selection probe accuracy",
    )


def write_simple_plots(output_dir: Path, rows: list[dict[str, Any]]) -> None:
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        print("[cache_probe_vkh] PIL is unavailable; skipping plots")
        return

    colors = {
        "k_mean": (31, 119, 180),
        "v_mean": (44, 160, 44),
        "h_mean": (214, 39, 40),
        "v_random_m": (148, 103, 189),
        "k_topk_by_knorm_m": (140, 86, 75),
        "v_topk_by_knorm_m": (255, 127, 14),
        "k_topk_by_knorm_dedup_m": (127, 127, 127),
        "v_topk_by_knorm_dedup_m": (23, 190, 207),
    }

    def draw(path: Path, reps: tuple[str, ...]) -> None:
        width, height = 900, 560
        margin_left, margin_right = 80, 210
        margin_top, margin_bottom = 45, 70
        image = Image.new("RGB", (width, height), "white")
        draw_ctx = ImageDraw.Draw(image)
        plot_left = margin_left
        plot_top = margin_top
        plot_right = width - margin_right
        plot_bottom = height - margin_bottom
        draw_ctx.rectangle(
            (plot_left, plot_top, plot_right, plot_bottom),
            outline=(190, 190, 190),
            width=1,
        )
        layers = sorted({int(row["layer"]) for row in rows})
        if not layers:
            image.save(path)
            return
        x_min, x_max = min(layers), max(layers)
        if x_min == x_max:
            x_max = x_min + 1

        y_values_all = [
            metric_value(row)
            for row in rows
            if row["representation"] in reps and not math.isnan(metric_value(row))
        ]
        y_max = max(y_values_all) if y_values_all else 1.0
        y_min = min(y_values_all) if y_values_all else 0.0
        y_min = min(0.0, y_min)
        y_max = max(1.0 if y_max <= 1.0 else y_max, y_min + 1e-6)

        for tick in range(6):
            y = plot_bottom - tick * (plot_bottom - plot_top) / 5
            value = y_min + tick * (y_max - y_min) / 5
            draw_ctx.line((plot_left, y, plot_right, y), fill=(235, 235, 235))
            draw_ctx.text((15, y - 8), f"{value:.2f}", fill=(80, 80, 80))

        def to_xy(layer: int, value: float) -> tuple[int, int]:
            x = plot_left + int((layer - x_min) / (x_max - x_min) * (plot_right - plot_left))
            y = plot_bottom - int((value - y_min) / (y_max - y_min) * (plot_bottom - plot_top))
            return x, y

        for rep_index, rep in enumerate(reps):
            points = []
            for layer in layers:
                matches = [
                    row
                    for row in rows
                    if row["representation"] == rep and int(row["layer"]) == layer
                ]
                if matches and not math.isnan(metric_value(matches[0])):
                    points.append(to_xy(layer, metric_value(matches[0])))
            color = colors.get(rep, (50, 50, 50))
            if len(points) >= 2:
                draw_ctx.line(points, fill=color, width=3)
            for x, y in points:
                draw_ctx.ellipse((x - 4, y - 4, x + 4, y + 4), fill=color)
            legend_y = plot_top + rep_index * 24
            draw_ctx.line((plot_right + 25, legend_y + 8, plot_right + 55, legend_y + 8), fill=color, width=3)
            draw_ctx.text((plot_right + 62, legend_y), rep, fill=(30, 30, 30))

        draw_ctx.text((plot_left, height - 35), "layer", fill=(50, 50, 50))
        draw_ctx.text((15, 15), "probe accuracy", fill=(50, 50, 50))
        image.save(path)

    draw(output_dir / "layerwise_probe_acc.png", ("k_mean", "v_mean", "h_mean"))
    draw(
        output_dir / "selection_probe_acc.png",
        (
            "v_mean",
            "v_random_m",
            "k_topk_by_knorm_m",
            "v_topk_by_knorm_m",
            "k_topk_by_knorm_dedup_m",
            "v_topk_by_knorm_dedup_m",
        ),
    )


def write_summary(
    output_dir: Path,
    rows: list[dict[str, Any]],
    args: argparse.Namespace,
    result_meta: dict[str, Any],
) -> None:
    if not rows:
        return
    best = max(rows, key=metric_value)
    rep_means = {
        rep: mean_metric(row for row in rows if row["representation"] == rep)
        for rep in REPRESENTATIONS
    }
    layer_means = {
        layer: mean_metric(row for row in rows if int(row["layer"]) == layer)
        for layer in sorted({int(row["layer"]) for row in rows})
    }
    metric_name = "test_acc" if not math.isnan(float(best.get("test_acc", float("nan")))) else "val_acc"
    lines = [
        "# Cache Probe VKH Summary",
        "",
        f"- dataset: `{args.dataset_name}`",
        f"- model: `{best.get('model', '')}`",
        f"- metric used for ranking: `{metric_name}`",
        f"- best: `{best['representation']}` at layer `{best['layer']}` with accuracy `{metric_value(best):.4f}`",
        f"- selection_m: `{args.selection_m}`",
        f"- dedup_threshold: `{args.dedup_threshold}`",
        "",
        "## Dataset Notes",
        "",
    ]
    sample_counts = result_meta.get("sample_counts", {})
    if sample_counts:
        lines.append(
            "- sample counts: "
            + ", ".join(
                f"`{split}`={count}"
                for split, count in sample_counts.items()
            )
        )
    if result_meta.get("single_file_smoke_only"):
        lines.append(
            "- SMOKE-ONLY: dataset_path is a single JSONL file; train/val/test "
            "share the same source file, so these metrics cannot be used as "
            "paper results."
        )
    if result_meta.get("test_split_missing"):
        lines.append(f"- WARNING: {MISSING_TEST_WARNING}")
    skipped_by_split = result_meta.get("skipped_by_split", {})
    if skipped_by_split:
        lines.append("- skipped samples:")
        for split, skipped in skipped_by_split.items():
            skipped_text = format_skip_stats(skipped)
            lines.append(f"  - `{split}`: {skipped_text or 'none'}")
    lines.extend([
        "",
        "## Representation Means",
        "",
    ])
    for rep, value in sorted(rep_means.items(), key=lambda item: (math.isnan(item[1]), -item[1] if not math.isnan(item[1]) else 0)):
        lines.append(f"- `{rep}`: `{value:.4f}`" if not math.isnan(value) else f"- `{rep}`: N/A")
    lines.extend(["", "## Layer Means", ""])
    for layer, value in layer_means.items():
        lines.append(f"- layer `{layer}`: `{value:.4f}`" if not math.isnan(value) else f"- layer `{layer}`: N/A")

    v_mean = rep_means.get("v_mean", float("nan"))
    topk = rep_means.get("v_topk_by_knorm_m", float("nan"))
    dedup = rep_means.get("v_topk_by_knorm_dedup_m", float("nan"))
    selection_comparisons = {
        "v_topk_by_knorm_m": best_test_delta_against_random(rows, "v_topk_by_knorm_m"),
        "v_topk_by_knorm_dedup_m": best_test_delta_against_random(rows, "v_topk_by_knorm_dedup_m"),
    }
    lines.extend(["", "## K-Guided Selection vs Random", ""])
    for rep, comparison in selection_comparisons.items():
        if math.isnan(comparison["delta"]):
            lines.append(f"- `{rep}` vs `v_random_m`: N/A; test accuracy is unavailable.")
            continue
        lines.append(
            f"- `{rep}` vs `v_random_m`: best layer `{comparison['layer']}`, "
            f"guided test_acc `{comparison['guided_acc']:.4f}`, "
            f"random test_acc `{comparison['random_acc']:.4f}`, "
            f"test accuracy delta `{comparison['delta']:+.4f}`, "
            f"mean layer delta `{comparison['mean_delta']:+.4f}`"
        )
    available_deltas = [
        comparison["delta"]
        for comparison in selection_comparisons.values()
        if not math.isnan(comparison["delta"])
    ]
    if available_deltas:
        guided_better = any(delta > 0.0 for delta in available_deltas)
        lines.append(
            "- K-guided selected V is "
            + ("better than random selected V on at least one best-layer comparison." if guided_better else "not better than random selected V by best-layer test accuracy delta.")
        )
    else:
        lines.append(
            "- K-guided selected V vs random selected V cannot be judged without an independent test split."
        )

    lines.extend(["", "## Automatic Notes", ""])
    if not math.isnan(topk) and not math.isnan(v_mean):
        lines.append(f"- `v_topk_by_knorm_m - v_mean`: `{topk - v_mean:+.4f}`")
    if not math.isnan(dedup) and not math.isnan(v_mean):
        lines.append(f"- `v_topk_by_knorm_dedup_m - v_mean`: `{dedup - v_mean:+.4f}`")
    lines.append(
        "- Interpret these numbers as probe evidence only: the sender model is frozen, "
        "and each row is a linear classifier trained on pooled cache/hidden features."
    )

    (output_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extract sender K/V/H cache features and train MCQA linear probes."
    )
    parser.add_argument("--mode", choices=("extract", "train_probe", "all"), default="all")
    parser.add_argument("--model_name_or_path", default="", help="Local sender model path.")
    parser.add_argument("--allow_remote_model", action="store_true", help="Allow transformers to download a model id.")
    parser.add_argument("--dataset_name", default="openbookqa")
    parser.add_argument("--dataset_path", required=True, help="JSONL file or directory containing split JSONL files.")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--split_train", default="train")
    parser.add_argument("--split_val", default="validation")
    parser.add_argument("--split_test", default="test")
    parser.add_argument("--max_length", type=int, default=2048)
    parser.add_argument("--max_samples_train", type=int, default=-1)
    parser.add_argument("--max_samples_val", type=int, default=-1)
    parser.add_argument("--max_samples_test", type=int, default=-1)
    parser.add_argument("--layers", default="", help="Comma-separated layer ids. Empty means all layers.")
    parser.add_argument("--selection_m", type=int, default=32)
    parser.add_argument("--dedup_threshold", type=float, default=0.85)
    parser.add_argument("--probe_epochs", type=int, default=50)
    parser.add_argument("--probe_lr", type=float, default=1e-3)
    parser.add_argument("--probe_weight_decay", type=float, default=1e-4)
    parser.add_argument("--batch_size", type=int, default=32, help="Linear probe batch size.")
    parser.add_argument("--feature_batch_size", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--torch_dtype",
        choices=("auto", "float16", "bfloat16", "float32"),
        default="auto",
    )
    parser.add_argument("--progress_interval", type=int, default=25)
    return parser


def validate_args(args: argparse.Namespace) -> None:
    if args.mode in {"extract", "all"} and not args.model_name_or_path:
        raise ValueError("--model_name_or_path is required for extract/all modes.")
    if args.max_length <= 0:
        raise ValueError("--max_length must be positive.")
    if args.selection_m <= 0:
        raise ValueError("--selection_m must be positive.")
    if args.batch_size <= 0 or args.feature_batch_size <= 0:
        raise ValueError("--batch_size and --feature_batch_size must be positive.")
    if args.probe_epochs <= 0:
        raise ValueError("--probe_epochs must be positive.")


def main() -> None:
    args = build_arg_parser().parse_args()
    validate_args(args)
    if args.mode in {"extract", "all"}:
        run_extract(args)
    if args.mode in {"train_probe", "all"}:
        run_train_probe(args)


if __name__ == "__main__":
    main()
