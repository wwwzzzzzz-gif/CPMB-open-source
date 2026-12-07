from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

try:
    from cpmb.data.train_dataset import CPMBTrainDataset, cpmb_collate_fn
    from cpmb.eval.metrics import score_prediction
    from cpmb.models.cpmb_model import CPMBModel
    from cpmb.utils.config import ensure_project_dirs, get_project_paths
    from cpmb.utils.experiment_config import (
        EvalExperimentConfig,
        resolve_default_test_cache_dir,
        resolve_default_test_results_dir,
        resolve_default_test_teacher_cache_dir,
    )
except ImportError:
    sys.path.append(str(Path(__file__).resolve().parents[2]))
    from cpmb.data.train_dataset import CPMBTrainDataset, cpmb_collate_fn
    from cpmb.eval.metrics import score_prediction
    from cpmb.models.cpmb_model import CPMBModel
    from cpmb.utils.config import ensure_project_dirs, get_project_paths
    from cpmb.utils.experiment_config import (
        EvalExperimentConfig,
        resolve_default_test_cache_dir,
        resolve_default_test_results_dir,
        resolve_default_test_teacher_cache_dir,
    )


DEFAULT_SENDER_MODEL_NAME = "meta-llama/Llama-3.1-8B-Instruct"
DEFAULT_RECEIVER_MODEL_NAME = "REPLACE_WITH_MPT_MODEL_NAME"
DEFAULT_SENDER_LAYER_INDICES = "18,22,26,30"
DEFAULT_RECEIVER_INJECT_LAYER_INDICES = "8,12,16,20"
DEFAULT_SENDER_PATH = "simplified"
DEFAULT_READER_PATH = "legacy"
PACKET_PERTURBATION_MODES = (
    "normal",
    "shuffle",
    "zero",
    "random",
    "mismatched",
    "same_label_mismatched",
    "hard_negative",
)


def parse_layer_indices(raw_value: str) -> list[int]:
    layer_indices = [int(item.strip()) for item in raw_value.split(",") if item.strip()]
    if not layer_indices:
        raise ValueError("Layer index list must not be empty.")
    return layer_indices


def resolve_default_input_path() -> Path:
    paths = get_project_paths()
    test_path = paths.data.truncated / "qasper" / "qasper_test_trunc4096.jsonl"
    if test_path.is_file():
        return test_path
    return paths.data.truncated / "qasper" / "qasper_validation_trunc4096.jsonl"


def resolve_default_output_path() -> Path:
    return resolve_default_test_results_dir("cpmb") / "cpmb_eval_predictions.jsonl"


def resolve_default_summary_output_path(output_path: Path) -> Path:
    return output_path.with_name(f"{output_path.stem}_summary.json")


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)




def safe_mean(values: list[float]) -> float:
    if not values:
        return 0.0
    return float(sum(values) / len(values))


def safe_ratio(numerator: float, denominator: float) -> float | None:
    if denominator == 0:
        return None
    return float(numerator / denominator)


def mask_packet_tensor_for_budget(
    packet: torch.Tensor,
    *,
    packet_slots: int | None,
    packet_dim: int | None,
    mask_mode: str,
) -> tuple[torch.Tensor, dict[str, Any]]:
    if packet.ndim != 2:
        raise ValueError(f"Expected a 2D packet tensor, got shape={tuple(packet.shape)}.")
    if mask_mode not in {"none", "prefix"}:
        raise ValueError("budget_mask_mode must be one of: none, prefix")

    original_slots = int(packet.shape[0])
    original_dim = int(packet.shape[1])
    requested_slots = packet_slots if packet_slots is not None else original_slots
    requested_dim = packet_dim if packet_dim is not None else original_dim
    effective_slots = max(0, min(int(requested_slots), original_slots))
    effective_dim = max(0, min(int(requested_dim), original_dim))

    if mask_mode == "none" or (effective_slots == original_slots and effective_dim == original_dim):
        return packet, {
            "budget_mask_applied": False,
            "budget_mask_mode": mask_mode,
            "requested_packet_slots_M": int(requested_slots),
            "requested_packet_dim_dz": int(requested_dim),
            "effective_packet_slots_M": original_slots,
            "effective_packet_dim_dz": original_dim,
            "original_packet_slots_M": original_slots,
            "original_packet_dim_dz": original_dim,
        }

    masked = torch.zeros_like(packet)
    if effective_slots > 0 and effective_dim > 0:
        masked[:effective_slots, :effective_dim] = packet[:effective_slots, :effective_dim]
    return masked, {
        "budget_mask_applied": True,
        "budget_mask_mode": mask_mode,
        "requested_packet_slots_M": int(requested_slots),
        "requested_packet_dim_dz": int(requested_dim),
        "effective_packet_slots_M": int(effective_slots),
        "effective_packet_dim_dz": int(effective_dim),
        "original_packet_slots_M": original_slots,
        "original_packet_dim_dz": original_dim,
    }


def apply_budget_mask_to_packet_output(
    packet_output: Any,
    *,
    packet_slots: int | None,
    packet_dim: int | None,
    mask_mode: str,
) -> Any:
    if mask_mode == "none" and packet_slots is None and packet_dim is None:
        return packet_output

    masked_packets = []
    for packet in packet_output.packets:
        masked_tensor, mask_metadata = mask_packet_tensor_for_budget(
            packet.packet,
            packet_slots=packet_slots,
            packet_dim=packet_dim,
            mask_mode=mask_mode,
        )
        masked_packets.append(
            replace(
                packet,
                packet=masked_tensor,
                packet_length=int(mask_metadata["effective_packet_slots_M"]),
                packet_dim=int(mask_metadata["effective_packet_dim_dz"]),
                metadata={**packet.metadata, **mask_metadata},
            )
        )

    return replace(
        packet_output,
        packets=masked_packets,
        stacked_packet_tensor=torch.stack([packet.packet for packet in masked_packets], dim=0),
    )

def write_ablation_row(path: Path, row: dict[str, Any]) -> None:
    fieldnames = [
        "method",
        "metric",
        "score",
        "drop_from_full",
        "num_samples",
        "fallback_count",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow({key: row.get(key, "") for key in fieldnames})


def compute_budget_proxy_summary(
    *,
    avg_gate_value: float,
    avg_packet_norm: float,
    budget_mode: str,
    budget_gate_target: float,
    budget_packet_rms_target: float,
) -> dict[str, float]:
    gate_penalty = max(avg_gate_value - budget_gate_target, 0.0)
    packet_rms_penalty = max(avg_packet_norm - budget_packet_rms_target, 0.0)
    budget_loss = 0.0
    if budget_mode == "gate_mean":
        budget_loss = gate_penalty
    elif budget_mode == "gate_mean_packet_rms":
        budget_loss = gate_penalty + packet_rms_penalty
    return {
        "budget_proxy_loss": float(budget_loss),
        "budget_gate_penalty": float(gate_penalty),
        "budget_packet_rms_penalty": float(packet_rms_penalty),
    }


def build_packet_shuffle_source_indices(
    *,
    sample_count: int,
    shuffle_seed: int,
) -> list[int]:
    source_indices = list(range(sample_count))
    if sample_count <= 1:
        return source_indices

    rng = random.Random(shuffle_seed)
    rng.shuffle(source_indices)
    for index in range(sample_count):
        if source_indices[index] == index:
            swap_index = (index + 1) % sample_count
            source_indices[index], source_indices[swap_index] = (
                source_indices[swap_index],
                source_indices[index],
            )
    return source_indices


def _normalize_answer_label(answer: str) -> str:
    return re.sub(r"\s+", " ", str(answer).strip().lower())


def _tokenize_for_similarity(text: str) -> set[str]:
    stopwords = {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "the",
        "to",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "whom",
        "why",
        "with",
    }
    return {
        token
        for token in re.findall(r"[a-z0-9]+", str(text).lower())
        if len(token) > 1 and token not in stopwords
    }


def _jaccard_similarity(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    return float(len(left & right) / len(left | right))


def build_packet_replacement_plan(
    *,
    samples: list[Any],
    mode: str,
    mismatch_offset: int,
) -> list[dict[str, Any]]:
    sample_count = len(samples)
    if sample_count == 0:
        return []
    if sample_count == 1:
        return [
            {
                "source_index": 0,
                "fallback_type": "single_sample_self_fallback",
                "hard_negative_similarity": None,
            }
        ]

    normalized_answers = [
        _normalize_answer_label(getattr(sample, "answer", "")) for sample in samples
    ]
    question_tokens = [
        _tokenize_for_similarity(getattr(sample, "question", "")) for sample in samples
    ]
    plan: list[dict[str, Any]] = []
    offset = int(mismatch_offset) % sample_count
    if offset == 0:
        offset = 1

    for index, sample in enumerate(samples):
        fallback_type = None
        similarity = None
        source_index = (index + offset) % sample_count

        if mode == "same_label_mismatched":
            source_index = -1
            for candidate_index, answer in enumerate(normalized_answers):
                if candidate_index != index and answer == normalized_answers[index]:
                    source_index = candidate_index
                    break
            if source_index < 0:
                source_index = (index + offset) % sample_count
                fallback_type = "same_label_not_found_mismatched"
        elif mode == "hard_negative":
            best_score = -1.0
            best_index = -1
            for candidate_index in range(sample_count):
                if candidate_index == index:
                    continue
                if normalized_answers[candidate_index] == normalized_answers[index]:
                    continue
                score = _jaccard_similarity(
                    question_tokens[index],
                    question_tokens[candidate_index],
                )
                if score > best_score or (
                    score == best_score and candidate_index < best_index
                ):
                    best_score = score
                    best_index = candidate_index
            if best_index >= 0:
                source_index = best_index
                similarity = float(best_score)
            else:
                source_index = (index + offset) % sample_count
                similarity = _jaccard_similarity(
                    question_tokens[index],
                    question_tokens[source_index],
                )
                fallback_type = "hard_negative_not_found_mismatched"
        elif mode == "mismatched":
            source_index = (index + offset) % sample_count

        source_sample = samples[source_index]
        plan.append(
            {
                "source_index": int(source_index),
                "source_id": getattr(source_sample, "id", None),
                "source_gold": getattr(source_sample, "answer", None),
                "source_question": getattr(source_sample, "question", None),
                "fallback_type": fallback_type,
                "hard_negative_similarity": similarity,
            }
        )
    return plan


def packet_tensor_stats(packet: torch.Tensor) -> dict[str, float]:
    packet_float = packet.detach().float()
    slot_similarity = 0.0
    if packet_float.ndim == 2 and packet_float.shape[0] > 1:
        normalized_slots = torch.nn.functional.normalize(packet_float, dim=-1)
        similarity_matrix = normalized_slots @ normalized_slots.transpose(0, 1)
        mask = ~torch.eye(
            packet_float.shape[0],
            device=packet_float.device,
            dtype=torch.bool,
        )
        slot_similarity = float(similarity_matrix[mask].mean().cpu().item())
    return {
        "norm": float(packet_float.pow(2).mean().sqrt().cpu().item()),
        "mean": float(packet_float.mean().cpu().item()),
        "std": float(packet_float.std(unbiased=False).cpu().item()),
        "slot_pairwise_cosine_mean": slot_similarity,
    }


def clean_generated_answer(prediction: str) -> str:
    text = str(prediction).strip()
    for marker in ("\nQuestion:", "\nContext:", "\nAnswer:", "Question:", "Context:"):
        marker_index = text.find(marker)
        if marker_index > 0:
            text = text[:marker_index].strip()
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return ""
    first = lines[0]
    if first.lower().startswith("answer:"):
        first = first.split(":", 1)[1].strip()
    return first


def perturb_packet_tensor(
    packet: torch.Tensor,
    *,
    mode: str,
    random_packet_std: float,
    random_packet_mode: str,
    random_generator: torch.Generator | None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    if mode == "zero":
        return torch.zeros_like(packet), {}

    if mode != "random":
        return packet, {}

    noise = torch.randn(
        packet.shape,
        device=packet.device,
        dtype=torch.float32,
        generator=random_generator,
    )
    metadata: dict[str, Any] = {}
    if random_packet_mode == "gaussian":
        noise = noise * float(random_packet_std)
    elif random_packet_mode == "match_rms":
        centered_noise = noise - noise.mean()
        noise_rms = centered_noise.pow(2).mean().sqrt().clamp_min(1e-12)
        target_rms = packet.float().pow(2).mean().sqrt()
        noise = centered_noise / noise_rms * target_rms
        metadata["normal_packet_rms"] = float(target_rms.detach().cpu().item())
    else:
        raise ValueError(
            "random_packet_mode must be one of: gaussian, match_rms"
        )
    return noise.to(dtype=packet.dtype), metadata


def perturb_packet_output(
    *,
    packet_output: Any,
    mode: str,
    random_packet_std: float,
    random_packet_mode: str,
    random_generator: torch.Generator | None,
    receiver_sample_indices: list[int],
    packet_source_indices: list[int],
) -> Any:
    if mode == "normal":
        return packet_output

    perturbed_packets = []
    for packet_index, packet in enumerate(packet_output.packets):
        perturbed_tensor, perturb_metadata = perturb_packet_tensor(
            packet.packet,
            mode=mode,
            random_packet_std=random_packet_std,
            random_packet_mode=random_packet_mode,
            random_generator=random_generator,
        )
        packet_source_index = packet_source_indices[packet_index]
        metadata = {
            **packet.metadata,
            "packet_perturbation_mode": mode,
            "receiver_sample_index": receiver_sample_indices[packet_index],
            "packet_source_index": packet_source_index,
            "packet_source_sample_id": packet.sample_id,
            "random_packet_std": float(random_packet_std),
            "random_packet_mode": random_packet_mode,
            **perturb_metadata,
        }
        if mode == "shuffle":
            metadata["shuffled_packet_source_index"] = packet_source_index
            metadata["shuffled_packet_source_sample_id"] = packet.sample_id
        perturbed_packets.append(
            replace(
                packet,
                packet=perturbed_tensor,
                metadata=metadata,
            )
        )

    return replace(
        packet_output,
        packets=perturbed_packets,
        stacked_packet_tensor=torch.stack(
            [packet.packet for packet in perturbed_packets],
            dim=0,
        ),
    )


def run_validation(
    model: CPMBModel,
    input_path: str | Path,
    packet_cache_dir: str | Path | None,
    max_samples: int | None,
    max_receiver_input_length: int,
    max_new_tokens: int,
    output_path: str | Path,
    checkpoint_path: str | Path | None = None,
    summary_output_path: str | Path | None = None,
    budget_mode: str = "off",
    budget_gate_target: float = 0.30,
    budget_packet_rms_target: float = 1.0,
    packet_perturbation_mode: str = "normal",
    shuffle_seed: int = 42,
    random_packet_std: float = 1.0,
    random_packet_mode: str = "match_rms",
    mismatch_offset: int = 1,
    dataset_name: str | None = None,
    split: str | None = None,
    seed: int = 42,
    run_name: str | None = None,
    ablation_name: str | None = None,
    is_eval_only: bool = True,
    is_retrain: bool = False,
    communication_budget_mode: str = "none",
    budget_mask_mode: str = "none",
    eval_packet_slots: int | None = None,
    eval_packet_dim: int | None = None,
    budget_bytes_per_element: int = 2,
    text_baseline_score: float | None = None,
    full_budget_score: float | None = None,
    no_comm_score: float | None = None,
    full_kv_num_layers: int = 32,
    full_kv_num_kv_heads: int = 8,
    full_kv_head_dim: int = 128,
) -> dict[str, Any]:
    eval_start_time = time.perf_counter()
    dataset = CPMBTrainDataset(
        input_path=input_path,
        packet_cache_dir=packet_cache_dir,
        require_sender_cache=model.use_sender_cache_only,
        max_samples=max_samples,
    )
    loader = DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=cpmb_collate_fn)
    shuffle_source_indices = build_packet_shuffle_source_indices(
        sample_count=len(dataset),
        shuffle_seed=shuffle_seed,
    )
    replacement_plan = build_packet_replacement_plan(
        samples=dataset.samples,
        mode=packet_perturbation_mode,
        mismatch_offset=mismatch_offset,
    )
    random_generator = None
    if packet_perturbation_mode == "random":
        random_generator = torch.Generator(device=model.loaded_receiver_model.device)
        random_generator.manual_seed(int(seed) * 1_000_003 + int(shuffle_seed))

    output_path = Path(output_path).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    total = 0
    exact_match_sum = 0.0
    f1_sum = 0.0
    cleaned_exact_match_sum = 0.0
    cleaned_f1_sum = 0.0
    runtime_info = model.get_runtime_info()
    parameter_summary = model.get_trainable_parameter_summary()
    selected_token_counts = []
    candidate_token_counts = []
    candidate_layer_counts = []
    selected_candidate_ratios = []
    gate_values = []
    gate_activation_ratios = []
    attention_entropies = []
    attention_max_weights = []
    injection_norms = []
    hidden_norms = []
    injection_hidden_ratios = []
    gate_values_by_layer: dict[int, list[float]] = {}
    attention_entropy_by_layer: dict[int, list[float]] = {}
    attention_max_by_layer: dict[int, list[float]] = {}
    injection_ratio_by_layer: dict[int, list[float]] = {}
    packet_norms = []
    packet_stds = []
    packet_slot_similarities = []
    packet_slot_counts = []
    selected_token_records = []
    selected_layer_counts_by_layer: dict[int, int] = {}
    selected_token_position_values = []
    selected_v_scores = []
    selected_q_scores = []
    selected_redundancy_scores = []
    selected_final_scores = []
    fallback_count = 0
    hard_negative_similarities = []
    requested_packet_slot_values: list[float] = []
    requested_packet_dim_values: list[float] = []
    effective_packet_slot_values: list[float] = []
    effective_packet_dim_values: list[float] = []
    packet_element_values: list[float] = []
    packet_byte_values: list[float] = []
    text_message_token_values: list[float] = []
    text_message_byte_values: list[float] = []
    full_kv_byte_values: list[float] = []
    budget_mask_applied_count = 0
    with output_path.open("w", encoding="utf-8") as handle:
        for sample_index, batch in enumerate(loader):
            packet_output_override = None
            packet_source_index = sample_index
            replacement_metadata: dict[str, Any] = {
                "packet_source_idx": sample_index,
                "packet_source_id": batch.sample_ids[0],
                "packet_source_gold": batch.answers[0],
                "packet_source_question": batch.questions[0],
                "fallback_type": None,
                "hard_negative_similarity": None,
            }
            original_packet_stats: dict[str, float] | None = None
            if packet_perturbation_mode != "normal":
                if packet_perturbation_mode == "shuffle":
                    packet_source_index = shuffle_source_indices[sample_index]
                    source_batch = cpmb_collate_fn([dataset[packet_source_index]])
                    packet_output_override = model.build_packet_batch(source_batch)
                    replacement_metadata.update(
                        {
                            "packet_source_idx": packet_source_index,
                            "packet_source_id": source_batch.sample_ids[0],
                            "packet_source_gold": source_batch.answers[0],
                            "packet_source_question": source_batch.questions[0],
                        }
                    )
                elif packet_perturbation_mode in {
                    "mismatched",
                    "same_label_mismatched",
                    "hard_negative",
                }:
                    original_packet_output = model.build_packet_batch(batch)
                    original_packet_stats = packet_tensor_stats(
                        original_packet_output.packets[0].packet
                    )
                    source_info = replacement_plan[sample_index]
                    packet_source_index = int(source_info["source_index"])
                    source_batch = cpmb_collate_fn([dataset[packet_source_index]])
                    packet_output_override = model.build_packet_batch(source_batch)
                    replacement_metadata.update(
                        {
                            "packet_source_idx": packet_source_index,
                            "packet_source_id": source_info.get("source_id")
                            or source_batch.sample_ids[0],
                            "packet_source_gold": source_info.get("source_gold")
                            or source_batch.answers[0],
                            "packet_source_question": source_info.get("source_question")
                            or source_batch.questions[0],
                            "fallback_type": source_info.get("fallback_type"),
                            "hard_negative_similarity": source_info.get(
                                "hard_negative_similarity"
                            ),
                        }
                    )
                    if replacement_metadata["fallback_type"]:
                        fallback_count += 1
                    if replacement_metadata["hard_negative_similarity"] is not None:
                        hard_negative_similarities.append(
                            float(replacement_metadata["hard_negative_similarity"])
                        )
                else:
                    packet_output_override = model.build_packet_batch(batch)
                    original_packet_stats = packet_tensor_stats(
                        packet_output_override.packets[0].packet
                    )
                packet_output_override = perturb_packet_output(
                    packet_output=packet_output_override,
                    mode=packet_perturbation_mode,
                    random_packet_std=random_packet_std,
                    random_packet_mode=random_packet_mode,
                    random_generator=random_generator,
                    receiver_sample_indices=[sample_index],
                    packet_source_indices=[packet_source_index],
                )
                if packet_perturbation_mode in {
                    "mismatched",
                    "same_label_mismatched",
                    "hard_negative",
                }:
                    updated_packets = []
                    for packet in packet_output_override.packets:
                        updated_packets.append(
                            replace(
                                packet,
                                metadata={
                                    **packet.metadata,
                                    "packet_source_index": packet_source_index,
                                    "packet_source_sample_id": replacement_metadata[
                                        "packet_source_id"
                                    ],
                                    "packet_source_gold": replacement_metadata[
                                        "packet_source_gold"
                                    ],
                                    "packet_source_question": replacement_metadata[
                                        "packet_source_question"
                                    ],
                                    "fallback_type": replacement_metadata["fallback_type"],
                                    "hard_negative_similarity": replacement_metadata[
                                        "hard_negative_similarity"
                                    ],
                                },
                            )
                        )
                    packet_output_override = replace(
                        packet_output_override,
                        packets=updated_packets,
                        stacked_packet_tensor=torch.stack(
                            [packet.packet for packet in updated_packets],
                            dim=0,
                        ),
                    )
            budget_mask_requested = (
                budget_mask_mode != "none"
                or eval_packet_slots is not None
                or eval_packet_dim is not None
            )
            if budget_mask_requested:
                if packet_output_override is None:
                    packet_output_override = model.build_packet_batch(batch)
                packet_output_override = apply_budget_mask_to_packet_output(
                    packet_output_override,
                    packet_slots=eval_packet_slots,
                    packet_dim=eval_packet_dim,
                    mask_mode=budget_mask_mode if budget_mask_mode != "none" else "prefix",
                )
            predictions, packet_output, receiver_output = model.generate(
                batch=batch,
                max_receiver_input_length=max_receiver_input_length,
                max_new_tokens=max_new_tokens,
                packet_output=packet_output_override,
            )
            mean_gate_value = 0.0
            mean_gate_activation_ratio = 0.0
            if receiver_output.injection_state:
                per_layer_gate_values = [
                    float(layer_state["gate_value"])
                    for layer_state in receiver_output.injection_state.values()
                    if layer_state.get("gate_value") is not None
                ]
                per_layer_gate_activation_ratios = [
                    float(layer_state["gate_activation_ratio"])
                    for layer_state in receiver_output.injection_state.values()
                    if layer_state.get("gate_activation_ratio") is not None
                ]
                if per_layer_gate_values:
                    mean_gate_value = float(
                        sum(per_layer_gate_values) / len(per_layer_gate_values)
                    )
                    gate_values.append(mean_gate_value)
                if per_layer_gate_activation_ratios:
                    mean_gate_activation_ratio = float(
                        sum(per_layer_gate_activation_ratios)
                        / len(per_layer_gate_activation_ratios)
                    )
                    gate_activation_ratios.append(mean_gate_activation_ratio)
                for layer_index, layer_state in receiver_output.injection_state.items():
                    if layer_state.get("gate_value") is not None:
                        gate_values_by_layer.setdefault(int(layer_index), []).append(
                            float(layer_state["gate_value"])
                        )
                    if layer_state.get("packet_attention_entropy") is not None:
                        value = float(layer_state["packet_attention_entropy"])
                        attention_entropies.append(value)
                        attention_entropy_by_layer.setdefault(int(layer_index), []).append(value)
                    if layer_state.get("packet_attention_max_weight") is not None:
                        value = float(layer_state["packet_attention_max_weight"])
                        attention_max_weights.append(value)
                        attention_max_by_layer.setdefault(int(layer_index), []).append(value)
                    if layer_state.get("injection_norm") is not None:
                        injection_norms.append(float(layer_state["injection_norm"]))
                    if layer_state.get("hidden_norm") is not None:
                        hidden_norms.append(float(layer_state["hidden_norm"]))
                    if layer_state.get("injection_hidden_ratio") is not None:
                        value = float(layer_state["injection_hidden_ratio"])
                        injection_hidden_ratios.append(value)
                        injection_ratio_by_layer.setdefault(int(layer_index), []).append(value)
            for sample_id, question, prediction, gold_answer, packet in zip(
                batch.sample_ids,
                batch.questions,
                predictions,
                batch.answers,
                packet_output.packets,
            ):
                selected_token_count = packet.metadata.get("selected_token_count")
                candidate_token_count = packet.metadata.get("candidate_token_count")
                selected_candidate_ratio = 0.0
                if selected_token_count is not None:
                    selected_token_counts.append(float(selected_token_count))
                if candidate_token_count is not None:
                    candidate_token_counts.append(float(candidate_token_count))
                candidate_layer_indices = packet.metadata.get("candidate_layer_indices") or []
                if candidate_layer_indices:
                    candidate_layer_counts.append(float(len(candidate_layer_indices)))
                if selected_token_count is not None and candidate_token_count not in (None, 0):
                    selected_candidate_ratio = float(selected_token_count) / float(
                        candidate_token_count
                    )
                    selected_candidate_ratios.append(selected_candidate_ratio)
                packet_norm = float(packet.packet.float().pow(2).mean().sqrt().item())
                replaced_packet_stats = packet_tensor_stats(packet.packet)
                if original_packet_stats is None:
                    original_packet_stats = replaced_packet_stats
                packet_norms.append(packet_norm)
                packet_stds.append(float(replaced_packet_stats["std"]))
                packet_slot_similarities.append(
                    float(replaced_packet_stats["slot_pairwise_cosine_mean"])
                )
                packet_slot_counts.append(float(packet.packet_length))
                requested_slots = int(packet.metadata.get("requested_packet_slots_M", packet.packet.shape[0]))
                requested_dim = int(packet.metadata.get("requested_packet_dim_dz", packet.packet.shape[1]))
                effective_slots = int(packet.metadata.get("effective_packet_slots_M", packet.packet_length))
                effective_dim = int(packet.metadata.get("effective_packet_dim_dz", packet.packet_dim))
                packet_elements = int(effective_slots * effective_dim)
                packet_bytes = int(packet_elements * budget_bytes_per_element)
                context_text = batch.contexts[0] if batch.contexts else ""
                text_message_bytes = len(str(context_text).encode("utf-8"))
                context_token_length_for_cost = packet.metadata.get("context_token_length")
                if context_token_length_for_cost is None:
                    context_token_length_for_cost = len(
                        model.loaded_receiver_model.tokenizer(
                            str(context_text),
                            add_special_tokens=False,
                        ).get("input_ids", [])
                    )
                context_token_length_for_cost = int(context_token_length_for_cost or 0)
                full_kv_bytes = int(
                    context_token_length_for_cost
                    * int(full_kv_num_layers)
                    * 2
                    * int(full_kv_num_kv_heads)
                    * int(full_kv_head_dim)
                    * int(budget_bytes_per_element)
                )
                requested_packet_slot_values.append(float(requested_slots))
                requested_packet_dim_values.append(float(requested_dim))
                effective_packet_slot_values.append(float(effective_slots))
                effective_packet_dim_values.append(float(effective_dim))
                packet_element_values.append(float(packet_elements))
                packet_byte_values.append(float(packet_bytes))
                text_message_token_values.append(float(context_token_length_for_cost))
                text_message_byte_values.append(float(text_message_bytes))
                full_kv_byte_values.append(float(full_kv_bytes))
                if packet.metadata.get("budget_mask_applied"):
                    budget_mask_applied_count += 1
                for layer_index in candidate_layer_indices:
                    selected_layer_counts_by_layer[int(layer_index)] = (
                        selected_layer_counts_by_layer.get(int(layer_index), 0) + 1
                    )
                selection_metadata = packet.metadata.get("selection_metadata") or {}
                selected_positions = packet.metadata.get("selected_token_positions") or []
                v_score_values = selection_metadata.get("v_score") or []
                q_score_values = selection_metadata.get("q_score") or []
                redundancy_values = selection_metadata.get("redundancy_penalty") or []
                final_score_values = selection_metadata.get("final_score") or []
                selected_v_scores.extend(float(value) for value in v_score_values)
                selected_q_scores.extend(float(value) for value in q_score_values)
                selected_redundancy_scores.extend(float(value) for value in redundancy_values)
                selected_final_scores.extend(float(value) for value in final_score_values)
                context_token_length = packet.metadata.get("context_token_length")
                for token_rank, token_position in enumerate(selected_positions):
                    relative_position = None
                    if context_token_length not in (None, 0):
                        relative_position = float(token_position) / float(context_token_length)
                        selected_token_position_values.append(relative_position)
                    selected_token_records.append(
                        {
                            "sample_id": sample_id,
                            "idx": sample_index,
                            "token_rank": token_rank,
                            "token_position": token_position,
                            "relative_position": relative_position,
                            "v_score": v_score_values[token_rank]
                            if token_rank < len(v_score_values)
                            else None,
                            "q_score": q_score_values[token_rank]
                            if token_rank < len(q_score_values)
                            else None,
                            "redundancy_score": redundancy_values[token_rank]
                            if token_rank < len(redundancy_values)
                            else None,
                            "final_score": final_score_values[token_rank]
                            if token_rank < len(final_score_values)
                            else None,
                            "sender_ablation_mode": packet.metadata.get(
                                "sender_ablation_mode"
                            ),
                        }
                    )
                metrics = score_prediction(prediction, gold_answer)
                cleaned_prediction = clean_generated_answer(prediction)
                cleaned_metrics = score_prediction(cleaned_prediction, gold_answer)
                total += 1
                exact_match_sum += metrics.exact_match
                f1_sum += metrics.f1
                cleaned_exact_match_sum += cleaned_metrics.exact_match
                cleaned_f1_sum += cleaned_metrics.f1
                record = {
                    "id": sample_id,
                    "sample_id": sample_id,
                    "idx": sample_index,
                    "question_id": sample_id,
                    "question": question,
                    "prediction": prediction,
                    "cleaned_prediction": cleaned_prediction,
                    "gold_answer": gold_answer,
                    "gold": gold_answer,
                    "exact_match": metrics.exact_match,
                    "f1": metrics.f1,
                    "cleaned_exact_match": cleaned_metrics.exact_match,
                    "cleaned_f1": cleaned_metrics.f1,
                    "is_correct": bool(cleaned_metrics.exact_match >= 1.0),
                    "sender_path": packet.metadata.get("sender_path"),
                    "sender_ablation_mode": packet.metadata.get("sender_ablation_mode"),
                    "sender_ablation_seed": packet.metadata.get("sender_ablation_seed"),
                    "reader_path": runtime_info.reader_path,
                    "cache_version": packet.metadata.get("cache_version"),
                    "candidate_layer_indices": packet.metadata.get(
                        "candidate_layer_indices"
                    ),
                    "candidate_pool_mode": packet.metadata.get("candidate_pool_mode"),
                    "packet_pooling_mode": packet.metadata.get("packet_pooling_mode"),
                    "packet_space": packet.metadata.get("packet_space"),
                    "packet_latent_dim": packet.metadata.get("packet_latent_dim"),
                    "packet_perturbation_mode": packet_perturbation_mode,
                    "packet_perturbation": packet_perturbation_mode,
                    "packet_source_sample_id": packet.metadata.get(
                        "packet_source_sample_id",
                        packet.sample_id,
                    ),
                    "packet_source_id": packet.metadata.get(
                        "packet_source_sample_id",
                        packet.sample_id,
                    ),
                    "packet_source_index": packet.metadata.get(
                        "packet_source_index",
                        sample_index,
                    ),
                    "packet_source_idx": packet.metadata.get(
                        "packet_source_index",
                        sample_index,
                    ),
                    "packet_source_gold": packet.metadata.get(
                        "packet_source_gold",
                        replacement_metadata.get("packet_source_gold"),
                    ),
                    "packet_source_question": packet.metadata.get(
                        "packet_source_question",
                        replacement_metadata.get("packet_source_question"),
                    ),
                    "fallback_type": packet.metadata.get(
                        "fallback_type",
                        replacement_metadata.get("fallback_type"),
                    ),
                    "hard_negative_similarity": packet.metadata.get(
                        "hard_negative_similarity",
                        replacement_metadata.get("hard_negative_similarity"),
                    ),
                    "shuffled_packet_source_index": packet.metadata.get(
                        "shuffled_packet_source_index"
                    ),
                    "shuffled_packet_source_sample_id": packet.metadata.get(
                        "shuffled_packet_source_sample_id"
                    ),
                    "receiver_projection_rank": runtime_info.receiver_projection_rank,
                    "receiver_use_token_gate": runtime_info.receiver_use_token_gate,
                    "receiver_ablation_mode": runtime_info.receiver_ablation_mode,
                    "receiver_gate_mode": runtime_info.receiver_gate_mode,
                    "receiver_kv_mapping": runtime_info.receiver_kv_mapping,
                    "receiver_adapter_sharing": runtime_info.receiver_adapter_sharing,
                    "receiver_inject_layer_indices": runtime_info.receiver_inject_layer_indices,
                    "selected_token_count": selected_token_count,
                    "candidate_token_count": candidate_token_count,
                    "selected_candidate_ratio": selected_candidate_ratio,
                    "mean_gate_value": mean_gate_value,
                    "mean_gate_activation_ratio": mean_gate_activation_ratio,
                    "packet_norm": packet_norm,
                    "packet_slot_pairwise_cosine_mean": replaced_packet_stats[
                        "slot_pairwise_cosine_mean"
                    ],
                    "original_packet_norm": original_packet_stats["norm"],
                    "original_packet_mean": original_packet_stats["mean"],
                    "original_packet_std": original_packet_stats["std"],
                    "replaced_packet_norm": replaced_packet_stats["norm"],
                    "replaced_packet_mean": replaced_packet_stats["mean"],
                    "replaced_packet_std": replaced_packet_stats["std"],
                    "candidate_layer_count": len(candidate_layer_indices),
                    "selected_token_positions": packet.metadata.get(
                        "selected_token_positions"
                    ),
                    "communication_budget_mode": communication_budget_mode,
                    "budget_mask_mode": packet.metadata.get("budget_mask_mode", budget_mask_mode),
                    "requested_packet_slots_M": packet.metadata.get("requested_packet_slots_M"),
                    "requested_packet_dim_dz": packet.metadata.get("requested_packet_dim_dz"),
                    "effective_packet_slots_M": packet.metadata.get("effective_packet_slots_M", packet.packet_length),
                    "effective_packet_dim_dz": packet.metadata.get("effective_packet_dim_dz", packet.packet_dim),
                    "total_packet_elements": packet_elements,
                    "packet_bytes": packet_bytes,
                    "text_message_tokens": context_token_length_for_cost,
                    "text_message_bytes": text_message_bytes,
                    "full_kv_bytes_estimated": full_kv_bytes,
                    "packet_length": packet.packet_length,
                    "packet_dim": packet.packet_dim,
                }
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    eval_time = time.perf_counter() - eval_start_time
    memory_bus_enabled = runtime_info.receiver_ablation_mode not in {
        "no_receiver_injection",
        "gate_zero",
        "mean_packet_read",
        "linear_add",
        "no_memory_bus",
    }
    cross_attention_enabled = runtime_info.receiver_ablation_mode not in {
        "mean_packet_read",
        "linear_add",
        "no_memory_bus",
    }
    gate_enabled = (
        runtime_info.receiver_gate_mode == "learned"
        and runtime_info.receiver_ablation_mode
        not in {
            "no_gate",
            "gate_zero",
            "gate_one",
            "fixed_gate",
            "no_receiver_injection",
        }
    )

    summary = {
        "dataset": dataset_name,
        "split": split,
        "count": total,
        "num_samples": total,
        "exact_match": exact_match_sum / total if total else 0.0,
        "f1": f1_sum / total if total else 0.0,
        "cleaned_exact_match": cleaned_exact_match_sum / total if total else 0.0,
        "cleaned_f1": cleaned_f1_sum / total if total else 0.0,
        "avg_selected_token_count": (
            sum(selected_token_counts) / len(selected_token_counts)
            if selected_token_counts
            else 0.0
        ),
        "avg_candidate_token_count": (
            sum(candidate_token_counts) / len(candidate_token_counts)
            if candidate_token_counts
            else 0.0
        ),
        "avg_selected_candidate_ratio": (
            sum(selected_candidate_ratios) / len(selected_candidate_ratios)
            if selected_candidate_ratios
            else 0.0
        ),
        "avg_candidate_layer_count": (
            sum(candidate_layer_counts) / len(candidate_layer_counts)
            if candidate_layer_counts
            else 0.0
        ),
        "avg_gate_value": sum(gate_values) / len(gate_values) if gate_values else 0.0,
        "avg_gate_activation_ratio": (
            sum(gate_activation_ratios) / len(gate_activation_ratios)
            if gate_activation_ratios
            else 0.0
        ),
        "avg_packet_attention_entropy": (
            sum(attention_entropies) / len(attention_entropies)
            if attention_entropies
            else 0.0
        ),
        "avg_packet_attention_max_weight": (
            sum(attention_max_weights) / len(attention_max_weights)
            if attention_max_weights
            else 0.0
        ),
        "avg_injection_norm": (
            sum(injection_norms) / len(injection_norms) if injection_norms else 0.0
        ),
        "avg_hidden_norm": (
            sum(hidden_norms) / len(hidden_norms) if hidden_norms else 0.0
        ),
        "avg_injection_hidden_ratio": (
            sum(injection_hidden_ratios) / len(injection_hidden_ratios)
            if injection_hidden_ratios
            else 0.0
        ),
        "avg_packet_norm": sum(packet_norms) / len(packet_norms) if packet_norms else 0.0,
        "avg_packet_std": sum(packet_stds) / len(packet_stds) if packet_stds else 0.0,
        "avg_packet_slot_pairwise_cosine": (
            sum(packet_slot_similarities) / len(packet_slot_similarities)
            if packet_slot_similarities
            else 0.0
        ),
        "avg_packet_slot_count": (
            sum(packet_slot_counts) / len(packet_slot_counts)
            if packet_slot_counts
            else 0.0
        ),
        "output_path": str(output_path),
        "run_name": run_name,
        "packet_perturbation_mode": packet_perturbation_mode,
        "perturbation": packet_perturbation_mode,
        "ablation_name": ablation_name or runtime_info.receiver_ablation_mode,
        "ablation_type": (
            "communication_budget"
            if communication_budget_mode != "none"
            or budget_mask_mode != "none"
            or eval_packet_slots is not None
            or eval_packet_dim is not None
            else "receiver_memory_bus"
        ),
        "is_eval_only": bool(is_eval_only),
        "is_retrain": bool(is_retrain),
        "receiver_ablation_mode": runtime_info.receiver_ablation_mode,
        "receiver_inject_layer_indices": runtime_info.receiver_inject_layer_indices,
        "receiver_projection_rank": runtime_info.receiver_projection_rank,
        "receiver_use_token_gate": runtime_info.receiver_use_token_gate,
        "receiver_gate_mode": runtime_info.receiver_gate_mode,
        "receiver_kv_mapping": runtime_info.receiver_kv_mapping,
        "receiver_adapter_sharing": runtime_info.receiver_adapter_sharing,
        "injection_layers": runtime_info.receiver_inject_layer_indices,
        "injection_mode": runtime_info.receiver_ablation_mode,
        "memory_bus_enabled": memory_bus_enabled,
        "cross_attention_enabled": cross_attention_enabled,
        "gate_enabled": gate_enabled,
        "gate_mode": runtime_info.receiver_gate_mode,
        "adapter_type": runtime_info.reader_path,
        "adapter_shared_or_per_layer": runtime_info.receiver_adapter_sharing,
        "projection_rank": runtime_info.receiver_projection_rank,
        "packet_to_kv_mapping": runtime_info.receiver_kv_mapping,
        "receiver_config": {
            "reader_path": runtime_info.reader_path,
            "injection_layers": runtime_info.receiver_inject_layer_indices,
            "injection_mode": runtime_info.receiver_ablation_mode,
            "memory_bus_enabled": memory_bus_enabled,
            "cross_attention_enabled": cross_attention_enabled,
            "gate_enabled": gate_enabled,
            "gate_mode": runtime_info.receiver_gate_mode,
            "adapter_type": runtime_info.reader_path,
            "adapter_shared_or_per_layer": runtime_info.receiver_adapter_sharing,
            "projection_rank": runtime_info.receiver_projection_rank,
            "packet_to_kv_mapping": runtime_info.receiver_kv_mapping,
            "parameter_summary": parameter_summary.__dict__,
        },
        "sender_ablation_mode": runtime_info.sender_ablation_mode,
        "sender_ablation_seed": runtime_info.sender_ablation_seed,
        "sender_extractor_config": {
            "sender_path": runtime_info.sender_path,
            "sender_ablation_mode": runtime_info.sender_ablation_mode,
            "sender_ablation_seed": runtime_info.sender_ablation_seed,
            "sender_layer_indices": runtime_info.sender_layer_indices,
            "candidate_pool_mode": runtime_info.candidate_pool_mode,
            "packet_pooling_mode": runtime_info.packet_pooling_mode,
        },
        "selected_layers": sorted(selected_layer_counts_by_layer.keys()),
        "selected_layer_distribution": {
            str(layer): count
            for layer, count in sorted(selected_layer_counts_by_layer.items())
        },
        "selected_token_budget": (
            sum(selected_token_counts) / len(selected_token_counts)
            if selected_token_counts
            else 0.0
        ),
        "packet_slots": (
            sum(packet_slot_counts) / len(packet_slot_counts)
            if packet_slot_counts
            else 0.0
        ),
        "packet_dim": runtime_info.packet_input_dim,
        "communication_budget_mode": communication_budget_mode,
        "budget_mask_mode": budget_mask_mode,
        "requested_packet_slots_M": safe_mean(requested_packet_slot_values),
        "requested_packet_dim_dz": safe_mean(requested_packet_dim_values),
        "packet_slots_M": safe_mean(effective_packet_slot_values),
        "packet_dim_dz": safe_mean(effective_packet_dim_values),
        "total_packet_elements": safe_mean(packet_element_values),
        "packet_bytes": safe_mean(packet_byte_values),
        "budget_bytes_per_element": int(budget_bytes_per_element),
        "selected_token_count": safe_mean(selected_token_counts),
        "selected_layer_count": safe_mean(candidate_layer_counts),
        "text_message_tokens_avg": safe_mean(text_message_token_values),
        "text_message_bytes_avg": safe_mean(text_message_byte_values),
        "full_kv_bytes_estimated": safe_mean(full_kv_byte_values),
        "compression_ratio_text": safe_ratio(safe_mean(text_message_byte_values), safe_mean(packet_byte_values)),
        "compression_ratio_kv": safe_ratio(safe_mean(full_kv_byte_values), safe_mean(packet_byte_values)),
        "relative_cost_vs_text": safe_ratio(safe_mean(packet_byte_values), safe_mean(text_message_byte_values)),
        "relative_cost_vs_full_kv": safe_ratio(safe_mean(packet_byte_values), safe_mean(full_kv_byte_values)),
        "budget_mask_applied_count": int(budget_mask_applied_count),
        "text_baseline_score": text_baseline_score,
        "full_budget_score": full_budget_score,
        "no_comm_score": no_comm_score,
        "drop_from_text_comm": (text_baseline_score - (cleaned_f1_sum / total) if total and text_baseline_score is not None else None),
        "drop_from_full_budget": (full_budget_score - (cleaned_f1_sum / total) if total and full_budget_score is not None else None),
        "full_kv_cost_config": {
            "num_layers": int(full_kv_num_layers),
            "num_kv_heads": int(full_kv_num_kv_heads),
            "head_dim": int(full_kv_head_dim),
            "bytes_per_element": int(budget_bytes_per_element),
        },
        "shuffle_seed": int(shuffle_seed),
        "random_packet_std": float(random_packet_std),
        "random_packet_mode": random_packet_mode,
        "mismatch_offset": int(mismatch_offset),
        "fallback_count": int(fallback_count),
        "seed": int(seed),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "command_args": list(sys.argv),
        "drop_from_full": None,
        "eval_time": float(eval_time),
        "main_metric": "cleaned_f1",
        "metric": "cleaned_f1",
        "accuracy": cleaned_exact_match_sum / total if total else 0.0,
        "em": cleaned_exact_match_sum / total if total else 0.0,
        "checkpoint": (
            str(Path(checkpoint_path).expanduser().resolve())
            if checkpoint_path is not None
            else None
        ),
        "checkpoint_path": (
            str(Path(checkpoint_path).expanduser().resolve())
            if checkpoint_path is not None
            else None
        ),
        "summary_output_path": (
            str(Path(summary_output_path).expanduser().resolve())
            if summary_output_path is not None
            else None
        ),
        "test_input_path": str(Path(input_path).expanduser().resolve()),
        "test_packet_cache_dir": (
            str(Path(packet_cache_dir).expanduser().resolve())
            if packet_cache_dir is not None
            else None
        ),
    }
    if hard_negative_similarities:
        summary["avg_hard_negative_similarity"] = float(
            sum(hard_negative_similarities) / len(hard_negative_similarities)
        )
    else:
        summary["avg_hard_negative_similarity"] = None
    summary.update(
        compute_budget_proxy_summary(
            avg_gate_value=float(summary["avg_gate_value"]),
            avg_packet_norm=float(summary["avg_packet_norm"]),
            budget_mode=budget_mode,
            budget_gate_target=budget_gate_target,
            budget_packet_rms_target=budget_packet_rms_target,
        )
    )
    write_ablation_row(
        output_path.parent / "ablation_table.csv",
        {
            "method": summary["ablation_name"]
            if packet_perturbation_mode == "normal"
            else packet_perturbation_mode,
            "metric": summary["main_metric"],
            "score": summary["cleaned_f1"],
            "drop_from_full": "",
            "num_samples": total,
            "fallback_count": fallback_count,
        },
    )
    stats_dir = output_path.parent
    write_json(
        stats_dir / "metrics.json",
        {
            "main_metric": summary["main_metric"],
            "accuracy": summary["accuracy"],
            "em": summary["em"],
            "f1": summary["f1"],
            "cleaned_f1": summary["cleaned_f1"],
            "cleaned_exact_match": summary["cleaned_exact_match"],
            "num_samples": summary["num_samples"],
        },
    )
    write_json(
        stats_dir / "packet_stats.json",
        {
            "avg_packet_norm": summary["avg_packet_norm"],
            "avg_packet_std": summary["avg_packet_std"],
            "avg_packet_slot_pairwise_cosine": summary[
                "avg_packet_slot_pairwise_cosine"
            ],
            "avg_selected_token_count": summary["avg_selected_token_count"],
            "avg_candidate_token_count": summary["avg_candidate_token_count"],
            "avg_selected_candidate_ratio": summary["avg_selected_candidate_ratio"],
            "selected_token_relative_position_mean": (
                sum(selected_token_position_values) / len(selected_token_position_values)
                if selected_token_position_values
                else 0.0
            ),
            "selected_v_score_mean": (
                sum(selected_v_scores) / len(selected_v_scores)
                if selected_v_scores
                else 0.0
            ),
            "selected_q_score_mean": (
                sum(selected_q_scores) / len(selected_q_scores)
                if selected_q_scores
                else 0.0
            ),
            "selected_redundancy_score_mean": (
                sum(selected_redundancy_scores) / len(selected_redundancy_scores)
                if selected_redundancy_scores
                else 0.0
            ),
            "selected_final_score_mean": (
                sum(selected_final_scores) / len(selected_final_scores)
                if selected_final_scores
                else 0.0
            ),
        },
    )
    def _mean_by_layer(values_by_layer: dict[int, list[float]]) -> dict[str, float]:
        return {
            str(layer): float(sum(values) / len(values))
            for layer, values in sorted(values_by_layer.items())
            if values
        }

    write_json(
        stats_dir / "receiver_stats.json",
        {
            "receiver_config": summary["receiver_config"],
            "receiver_parameter_count": parameter_summary.receiver_adapter_trainable_parameters,
            "total_trainable_parameters": parameter_summary.total_trainable_parameters,
            "avg_injection_norm": summary["avg_injection_norm"],
            "avg_hidden_norm": summary["avg_hidden_norm"],
            "avg_injection_hidden_ratio": summary["avg_injection_hidden_ratio"],
            "injection_hidden_ratio_by_layer": _mean_by_layer(injection_ratio_by_layer),
        },
    )
    write_json(
        stats_dir / "gate_stats.json",
        {
            "avg_gate_value": summary["avg_gate_value"],
            "avg_gate_activation_ratio": summary["avg_gate_activation_ratio"],
            "gate_value_by_layer": _mean_by_layer(gate_values_by_layer),
        },
    )
    write_json(
        stats_dir / "attention_stats.json",
        {
            "avg_packet_attention_entropy": summary["avg_packet_attention_entropy"],
            "avg_packet_attention_max_weight": summary["avg_packet_attention_max_weight"],
            "packet_attention_entropy_by_layer": _mean_by_layer(attention_entropy_by_layer),
            "packet_attention_max_weight_by_layer": _mean_by_layer(attention_max_by_layer),
        },
    )
    write_json(
        stats_dir / "budget_metrics.json",
        {
            "communication_budget_mode": summary["communication_budget_mode"],
            "budget_mask_mode": summary["budget_mask_mode"],
            "requested_packet_slots_M": summary["requested_packet_slots_M"],
            "requested_packet_dim_dz": summary["requested_packet_dim_dz"],
            "packet_slots_M": summary["packet_slots_M"],
            "packet_dim_dz": summary["packet_dim_dz"],
            "total_packet_elements": summary["total_packet_elements"],
            "packet_bytes": summary["packet_bytes"],
            "budget_bytes_per_element": summary["budget_bytes_per_element"],
            "selected_token_count": summary["selected_token_count"],
            "selected_layer_count": summary["selected_layer_count"],
            "text_message_tokens_avg": summary["text_message_tokens_avg"],
            "text_message_bytes_avg": summary["text_message_bytes_avg"],
            "full_kv_bytes_estimated": summary["full_kv_bytes_estimated"],
            "compression_ratio_text": summary["compression_ratio_text"],
            "compression_ratio_kv": summary["compression_ratio_kv"],
            "relative_cost_vs_text": summary["relative_cost_vs_text"],
            "relative_cost_vs_full_kv": summary["relative_cost_vs_full_kv"],
            "drop_from_text_comm": summary["drop_from_text_comm"],
            "drop_from_full_budget": summary["drop_from_full_budget"],
            "full_kv_cost_config": summary["full_kv_cost_config"],
        },
    )
    write_json(
        stats_dir / "timing_metrics.json",
        {
            "eval_time": summary["eval_time"],
            "num_samples": summary["num_samples"],
            "seconds_per_sample": (
                summary["eval_time"] / summary["num_samples"]
                if summary["num_samples"]
                else 0.0
            ),
        },
    )
    write_json(
        stats_dir / "selected_layers.json",
        {
            "selected_layers": summary["selected_layers"],
            "selected_layer_distribution": summary["selected_layer_distribution"],
        },
    )
    with (stats_dir / "selected_tokens.jsonl").open("w", encoding="utf-8") as handle:
        for record in selected_token_records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate the CPMB CE student model.")
    parser.add_argument("--experiment_name", type=str, default="cpmb")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--test_input_path",
        "--input_path",
        dest="test_input_path",
        type=Path,
        default=resolve_default_input_path(),
    )
    parser.add_argument(
        "--sender_model_name_or_path",
        type=str,
        default=DEFAULT_SENDER_MODEL_NAME,
    )
    parser.add_argument(
        "--receiver_model_name_or_path",
        type=str,
        default=DEFAULT_RECEIVER_MODEL_NAME,
    )
    parser.add_argument("--checkpoint_path", type=Path, default=None)
    parser.add_argument(
        "--test_packet_cache_dir",
        "--packet_cache_dir",
        dest="test_packet_cache_dir",
        type=Path,
        default=resolve_default_test_cache_dir(),
    )
    parser.add_argument(
        "--test_teacher_cache_dir",
        type=Path,
        default=resolve_default_test_teacher_cache_dir(),
    )
    parser.add_argument("--use_sender_cache_only", action="store_true")
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument(
        "--sender_path",
        type=str,
        choices=("simplified", "final_v2"),
        default=DEFAULT_SENDER_PATH,
    )
    parser.add_argument(
        "--reader_path",
        type=str,
        choices=("legacy", "final_v2"),
        default=DEFAULT_READER_PATH,
    )
    parser.add_argument(
        "--sender_layer_indices",
        type=str,
        default=DEFAULT_SENDER_LAYER_INDICES,
    )
    parser.add_argument(
        "--receiver_inject_layer_indices",
        type=str,
        default=DEFAULT_RECEIVER_INJECT_LAYER_INDICES,
    )
    parser.add_argument("--packet_length", type=int, default=32)
    parser.add_argument("--packet_proj_dim", type=int, default=1024)
    parser.add_argument("--t_sel", type=int, default=192)
    parser.add_argument("--t_cand", type=int, default=288)
    parser.add_argument(
        "--candidate_pool_mode",
        type=str,
        choices=("manual", "auto_band"),
        default="manual",
    )
    parser.add_argument(
        "--candidate_pool_start_ratio",
        type=float,
        default=0.35,
    )
    parser.add_argument(
        "--candidate_pool_end_ratio",
        type=float,
        default=0.80,
    )
    parser.add_argument(
        "--selection_window_size",
        "--w",
        dest="selection_window_size",
        type=int,
        default=256,
    )
    parser.add_argument(
        "--selection_per_window_quota",
        "--k_b",
        dest="selection_per_window_quota",
        type=int,
        default=1,
    )
    parser.add_argument(
        "--redundancy_radius",
        "--r",
        dest="redundancy_radius",
        type=int,
        default=6,
    )
    parser.add_argument("--tau_red", type=float, default=0.90)
    parser.add_argument("--lambda_v", type=float, default=0.55)
    parser.add_argument("--lambda_q", type=float, default=0.30)
    parser.add_argument("--lambda_r", type=float, default=0.15)
    parser.add_argument("--eta_v", type=float, default=0.45)
    parser.add_argument("--eta_k", type=float, default=0.20)
    parser.add_argument("--eta_d", type=float, default=0.35)
    parser.add_argument(
        "--sender_projection_rank",
        "--r_f",
        dest="sender_projection_rank",
        type=int,
        default=64,
    )
    parser.add_argument(
        "--packet_pooling_mode",
        type=str,
        choices=("simple", "low_rank_v1"),
        default="simple",
    )
    parser.add_argument(
        "--sender_ablation_mode",
        type=str,
        choices=(
            "full",
            "random_token",
            "v_norm_only",
            "k_relevance_only",
            "no_k_guided",
            "no_redundancy_removal",
            "no_cross_layer_fusion",
            "mean_pooling",
        ),
        default="full",
        help="Sender-side extractor ablation applied before receiver injection.",
    )
    parser.add_argument("--sender_ablation_seed", type=int, default=42)
    parser.add_argument(
        "--receiver_projection_rank",
        type=int,
        default=64,
    )
    parser.add_argument(
        "--receiver_use_token_gate",
        type=int,
        choices=(0, 1),
        default=1,
    )
    parser.add_argument(
        "--receiver_ablation_mode",
        type=str,
        choices=(
            "full",
            "no_receiver_injection",
            "gate_zero",
            "gate_one",
            "fixed_gate",
            "no_gate",
            "mean_packet_read",
            "linear_add",
            "no_memory_bus",
            "no_packet_to_k_projection",
            "no_packet_to_v_projection",
            "kv_shared_projection",
            "only_k_memory",
            "only_v_memory",
        ),
        default="full",
    )
    parser.add_argument(
        "--receiver_gate_mode",
        type=str,
        choices=("learned", "zero", "one", "fixed"),
        default="learned",
    )
    parser.add_argument(
        "--receiver_kv_mapping",
        type=str,
        choices=("separate", "shared", "only_k", "only_v"),
        default="separate",
    )
    parser.add_argument(
        "--receiver_adapter_sharing",
        type=str,
        choices=("per_layer", "shared"),
        default="per_layer",
    )
    parser.add_argument("--ablation_name", type=str, default=None)
    parser.add_argument("--is_eval_only", type=int, choices=(0, 1), default=1)
    parser.add_argument("--is_retrain", type=int, choices=(0, 1), default=0)
    parser.add_argument("--max_sender_input_length", type=int, default=4096)
    parser.add_argument("--max_receiver_input_length", type=int, default=4096)
    parser.add_argument("--max_new_tokens", type=int, default=64)
    parser.add_argument(
        "--kd_schedule_type",
        type=str,
        choices=("static", "linear_warmup"),
        default="static",
    )
    parser.add_argument("--kd_weight", type=float, default=0.0)
    parser.add_argument("--kd_lambda_start", type=float, default=None)
    parser.add_argument("--kd_lambda_end", type=float, default=None)
    parser.add_argument("--kd_warmup_steps", type=int, default=0)
    parser.add_argument(
        "--kd_invalid_index_policy",
        type=str,
        choices=("skip", "clamp"),
        default="skip",
    )
    parser.add_argument("--budget_weight", type=float, default=0.0)
    parser.add_argument(
        "--budget_mode",
        type=str,
        choices=("off", "gate_mean", "gate_mean_packet_rms"),
        default="off",
    )
    parser.add_argument("--budget_gate_target", type=float, default=0.30)
    parser.add_argument("--budget_packet_rms_target", type=float, default=1.0)
    parser.add_argument(
        "--packet_perturbation_mode",
        type=str,
        choices=PACKET_PERTURBATION_MODES,
        default="normal",
        help="Packet perturbation to apply during eval before receiver injection.",
    )
    parser.add_argument("--shuffle_seed", type=int, default=42)
    parser.add_argument("--random_packet_std", type=float, default=1.0)
    parser.add_argument(
        "--random_packet_mode",
        type=str,
        choices=("gaussian", "match_rms"),
        default="match_rms",
    )
    parser.add_argument(
        "--mismatch_offset",
        type=int,
        default=1,
        help="Deterministic source offset for mismatched packet replacements.",
    )
    parser.add_argument(
        "--communication_budget_mode",
        type=str,
        choices=("none", "eval_mask", "fixed_budget", "budget_aware"),
        default="none",
        help="Communication-budget ablation mode recorded in eval summaries.",
    )
    parser.add_argument(
        "--budget_mask_mode",
        type=str,
        choices=("none", "prefix"),
        default="none",
        help="Eval-only packet mask. prefix keeps the first M slots and first d_z dims.",
    )
    parser.add_argument("--eval_packet_slots", type=int, default=None)
    parser.add_argument("--eval_packet_dim", type=int, default=None)
    parser.add_argument("--budget_bytes_per_element", type=int, default=2)
    parser.add_argument("--text_baseline_score", type=float, default=None)
    parser.add_argument("--full_budget_score", type=float, default=None)
    parser.add_argument("--no_comm_score", type=float, default=None)
    parser.add_argument("--full_kv_num_layers", type=int, default=32)
    parser.add_argument("--full_kv_num_kv_heads", type=int, default=8)
    parser.add_argument("--full_kv_head_dim", type=int, default=128)
    parser.add_argument("--dataset_name", type=str, default=None)
    parser.add_argument("--split", type=str, default=None)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--output_path", type=Path, default=resolve_default_output_path())
    parser.add_argument("--summary_output_path", type=Path, default=None)
    return parser


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.receiver_model_name_or_path == DEFAULT_RECEIVER_MODEL_NAME:
        raise ValueError("--receiver_model_name_or_path is required.")
    set_global_seed(args.seed)
    if args.seed < 0:
        raise ValueError("--seed must be >= 0.")

    output_path = args.output_path.expanduser().resolve()
    summary_output_path = (
        args.summary_output_path.expanduser().resolve()
        if args.summary_output_path is not None
        else resolve_default_summary_output_path(output_path)
    )
    config = EvalExperimentConfig(
        experiment_name=args.experiment_name,
        seed=args.seed,
        sender_model_name_or_path=args.sender_model_name_or_path,
        receiver_model_name_or_path=args.receiver_model_name_or_path,
        test_input_path=args.test_input_path.expanduser().resolve(),
        test_packet_cache_dir=(
            args.test_packet_cache_dir.expanduser().resolve()
            if args.test_packet_cache_dir is not None
            else None
        ),
        test_teacher_cache_dir=(
            args.test_teacher_cache_dir.expanduser().resolve()
            if args.test_teacher_cache_dir is not None
            else None
        ),
        checkpoint_path=(
            args.checkpoint_path.expanduser().resolve()
            if args.checkpoint_path is not None
            else None
        ),
        output_path=output_path,
        summary_output_path=summary_output_path,
        device=args.device,
        use_sender_cache_only=args.use_sender_cache_only,
        max_samples=args.max_samples,
        sender_path=args.sender_path,
        reader_path=args.reader_path,
        sender_layer_indices=parse_layer_indices(args.sender_layer_indices),
        receiver_inject_layer_indices=parse_layer_indices(
            args.receiver_inject_layer_indices
        ),
        packet_length=args.packet_length,
        packet_proj_dim=args.packet_proj_dim,
        t_sel=args.t_sel,
        t_cand=args.t_cand,
        candidate_pool_mode=args.candidate_pool_mode,
        candidate_pool_start_ratio=args.candidate_pool_start_ratio,
        candidate_pool_end_ratio=args.candidate_pool_end_ratio,
        selection_window_size=args.selection_window_size,
        selection_per_window_quota=args.selection_per_window_quota,
        redundancy_radius=args.redundancy_radius,
        tau_red=args.tau_red,
        lambda_v=args.lambda_v,
        lambda_q=args.lambda_q,
        lambda_r=args.lambda_r,
        eta_v=args.eta_v,
        eta_k=args.eta_k,
        eta_d=args.eta_d,
        sender_projection_rank=args.sender_projection_rank,
        packet_pooling_mode=args.packet_pooling_mode,
        sender_ablation_mode=args.sender_ablation_mode,
        sender_ablation_seed=args.sender_ablation_seed,
        receiver_projection_rank=args.receiver_projection_rank,
        receiver_use_token_gate=bool(args.receiver_use_token_gate),
        receiver_ablation_mode=args.receiver_ablation_mode,
        receiver_gate_mode=args.receiver_gate_mode,
        receiver_kv_mapping=args.receiver_kv_mapping,
        receiver_adapter_sharing=args.receiver_adapter_sharing,
        max_sender_input_length=args.max_sender_input_length,
        max_receiver_input_length=args.max_receiver_input_length,
        max_new_tokens=args.max_new_tokens,
        kd_weight=args.kd_weight,
        kd_schedule_type=args.kd_schedule_type,
        kd_lambda_start=(
            args.kd_lambda_start
            if args.kd_lambda_start is not None
            else args.kd_weight
            if args.kd_schedule_type == "static"
            else 0.0
        ),
        kd_lambda_end=(
            args.kd_lambda_end if args.kd_lambda_end is not None else args.kd_weight
        ),
        kd_warmup_steps=args.kd_warmup_steps,
        kd_invalid_index_policy=args.kd_invalid_index_policy,
        budget_weight=args.budget_weight,
        budget_mode=args.budget_mode,
        budget_gate_target=args.budget_gate_target,
        budget_packet_rms_target=args.budget_packet_rms_target,
        packet_perturbation_mode=args.packet_perturbation_mode,
        shuffle_seed=args.shuffle_seed,
        random_packet_std=args.random_packet_std,
        random_packet_mode=args.random_packet_mode,
        mismatch_offset=args.mismatch_offset,
        communication_budget_mode=args.communication_budget_mode,
        budget_mask_mode=args.budget_mask_mode,
        eval_packet_slots=args.eval_packet_slots,
        eval_packet_dim=args.eval_packet_dim,
        budget_bytes_per_element=args.budget_bytes_per_element,
        text_baseline_score=args.text_baseline_score,
        full_budget_score=args.full_budget_score,
        no_comm_score=args.no_comm_score,
        full_kv_num_layers=args.full_kv_num_layers,
        full_kv_num_kv_heads=args.full_kv_num_kv_heads,
        full_kv_head_dim=args.full_kv_head_dim,
        dataset_name=args.dataset_name,
        split=args.split,
    )
    if not config.test_input_path.is_file():
        raise FileNotFoundError(f"Test input file does not exist: {config.test_input_path}")
    if config.checkpoint_path is not None and not config.checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {config.checkpoint_path}")
    if config.max_sender_input_length <= 0 or config.max_receiver_input_length <= 0:
        raise ValueError("max_sender_input_length and max_receiver_input_length must be positive.")
    if config.receiver_projection_rank <= 0:
        raise ValueError("receiver_projection_rank must be positive.")
    if config.kd_lambda_start < 0 or config.kd_lambda_end < 0:
        raise ValueError("kd_lambda_start and kd_lambda_end must be >= 0.")
    if config.kd_warmup_steps < 0:
        raise ValueError("kd_warmup_steps must be >= 0.")
    if config.kd_invalid_index_policy not in {"skip", "clamp"}:
        raise ValueError("kd_invalid_index_policy must be one of: skip, clamp.")
    if config.budget_weight < 0:
        raise ValueError("budget_weight must be >= 0.")
    if config.budget_gate_target < 0 or config.budget_packet_rms_target < 0:
        raise ValueError(
            "budget_gate_target and budget_packet_rms_target must be >= 0."
        )
    if config.shuffle_seed < 0:
        raise ValueError("shuffle_seed must be >= 0.")
    if config.random_packet_std < 0:
        raise ValueError("random_packet_std must be >= 0.")
    if config.sender_ablation_seed < 0:
        raise ValueError("sender_ablation_seed must be >= 0.")
    if config.mismatch_offset < 0:
        raise ValueError("mismatch_offset must be >= 0.")
    if config.eval_packet_slots is not None and config.eval_packet_slots < 0:
        raise ValueError("eval_packet_slots must be >= 0 when provided.")
    if config.eval_packet_dim is not None and config.eval_packet_dim < 0:
        raise ValueError("eval_packet_dim must be >= 0 when provided.")
    if config.budget_bytes_per_element <= 0:
        raise ValueError("budget_bytes_per_element must be positive.")
    if config.full_kv_num_layers <= 0 or config.full_kv_num_kv_heads <= 0 or config.full_kv_head_dim <= 0:
        raise ValueError("full KV cost dimensions must be positive.")
    if not 0.0 <= config.candidate_pool_start_ratio <= 1.0:
        raise ValueError("candidate_pool_start_ratio must be in [0, 1].")
    if not 0.0 <= config.candidate_pool_end_ratio <= 1.0:
        raise ValueError("candidate_pool_end_ratio must be in [0, 1].")
    if config.candidate_pool_end_ratio < config.candidate_pool_start_ratio:
        raise ValueError(
            "candidate_pool_end_ratio must be >= candidate_pool_start_ratio."
        )
    if config.use_sender_cache_only:
        if config.test_packet_cache_dir is None:
            raise ValueError("--use_sender_cache_only requires --test_packet_cache_dir.")
        if not config.test_packet_cache_dir.is_dir():
            raise FileNotFoundError(
                f"Test packet cache dir does not exist: {config.test_packet_cache_dir}"
            )

    model = CPMBModel(
        sender_model_name_or_path=config.sender_model_name_or_path,
        receiver_model_name_or_path=config.receiver_model_name_or_path,
        device=config.device,
        packet_cache_dir=(
            str(config.test_packet_cache_dir)
            if config.test_packet_cache_dir is not None
            else None
        ),
        use_sender_cache_only=config.use_sender_cache_only,
        sender_path=config.sender_path,
        reader_path=config.reader_path,
        sender_layer_indices=config.sender_layer_indices,
        receiver_inject_layer_indices=config.receiver_inject_layer_indices,
        packet_length=config.packet_length,
        packet_proj_dim=config.packet_proj_dim,
        t_sel=config.t_sel,
        t_cand=config.t_cand,
        candidate_pool_mode=config.candidate_pool_mode,
        candidate_pool_start_ratio=config.candidate_pool_start_ratio,
        candidate_pool_end_ratio=config.candidate_pool_end_ratio,
        selection_window_size=config.selection_window_size,
        selection_per_window_quota=config.selection_per_window_quota,
        redundancy_radius=config.redundancy_radius,
        tau_red=config.tau_red,
        lambda_v=config.lambda_v,
        lambda_q=config.lambda_q,
        lambda_r=config.lambda_r,
        eta_v=config.eta_v,
        eta_k=config.eta_k,
        eta_d=config.eta_d,
        sender_projection_rank=config.sender_projection_rank,
        packet_pooling_mode=config.packet_pooling_mode,
        sender_ablation_mode=config.sender_ablation_mode,
        sender_ablation_seed=config.sender_ablation_seed,
        receiver_projection_rank=config.receiver_projection_rank,
        receiver_use_token_gate=config.receiver_use_token_gate,
        receiver_ablation_mode=config.receiver_ablation_mode,
        receiver_gate_mode=config.receiver_gate_mode,
        receiver_kv_mapping=config.receiver_kv_mapping,
        receiver_adapter_sharing=config.receiver_adapter_sharing,
        max_sender_input_length=config.max_sender_input_length,
    )
    if config.checkpoint_path is not None:
        model.load_trainable_checkpoint(str(config.checkpoint_path))

    print(f"[eval_cpmb] config: {json.dumps(config.to_dict(), ensure_ascii=False)}")
    summary = run_validation(
        model=model,
        input_path=config.test_input_path,
        packet_cache_dir=config.test_packet_cache_dir,
        checkpoint_path=config.checkpoint_path,
        max_samples=config.max_samples,
        max_receiver_input_length=config.max_receiver_input_length,
        max_new_tokens=config.max_new_tokens,
        output_path=config.output_path,
        summary_output_path=config.summary_output_path,
        budget_mode=config.budget_mode,
        budget_gate_target=config.budget_gate_target,
        budget_packet_rms_target=config.budget_packet_rms_target,
        packet_perturbation_mode=config.packet_perturbation_mode,
        shuffle_seed=config.shuffle_seed,
        random_packet_std=config.random_packet_std,
        random_packet_mode=config.random_packet_mode,
        mismatch_offset=config.mismatch_offset,
        dataset_name=config.dataset_name,
        split=config.split,
        seed=config.seed,
        run_name=config.experiment_name,
        ablation_name=args.ablation_name,
        is_eval_only=bool(args.is_eval_only),
        is_retrain=bool(args.is_retrain),
        communication_budget_mode=config.communication_budget_mode,
        budget_mask_mode=config.budget_mask_mode,
        eval_packet_slots=config.eval_packet_slots,
        eval_packet_dim=config.eval_packet_dim,
        budget_bytes_per_element=config.budget_bytes_per_element,
        text_baseline_score=config.text_baseline_score,
        full_budget_score=config.full_budget_score,
        no_comm_score=config.no_comm_score,
        full_kv_num_layers=config.full_kv_num_layers,
        full_kv_num_kv_heads=config.full_kv_num_kv_heads,
        full_kv_head_dim=config.full_kv_head_dim,
    )
    write_json(
        config.output_path.parent / "config.json",
        config.to_dict(),
    )
    write_json(
        config.summary_output_path,
        {
            "config": config.to_dict(),
            "run_name": config.experiment_name,
            "runtime_info": model.get_runtime_info().__dict__,
            "summary": summary,
        },
    )
    print(f"[eval_cpmb] summary: {json.dumps(summary, ensure_ascii=False)}")
    print(f"[eval_cpmb] results written to: {config.output_path}")
    print(f"[eval_cpmb] summary written to: {config.summary_output_path}")


if __name__ == "__main__":
    main()
