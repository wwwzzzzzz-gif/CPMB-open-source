from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

from cpmb.data.packet_cache import infer_sender_layer_spec_from_cache
from cpmb.data.train_dataset import TrainBatch
from cpmb.eval.model_wrappers import load_causal_lm
from cpmb.modules.packet_builder import (
    DEFAULT_SENDER_LAYER_INDICES,
    PacketBuilderBatchOutput,
    SenderPacketBuilder,
)
from cpmb.modules.packet_reader import ReceiverBatchOutput, ReceiverPacketReader


DEFAULT_RECEIVER_INJECT_LAYERS = [8, 12, 16, 20]


@dataclass(frozen=True)
class CPMBForwardOutput:
    loss: torch.Tensor
    ce_loss: torch.Tensor
    kd_loss: torch.Tensor | None
    budget_loss: torch.Tensor | None
    kd_weight_current: float
    packet_batch: torch.Tensor
    packet_metadata: list[dict[str, Any]]
    receiver_output: ReceiverBatchOutput
    metrics: dict[str, Any]


@dataclass(frozen=True)
class CPMBRuntimeInfo:
    use_sender_cache_only: bool
    sender_model_loaded: bool
    receiver_model_loaded: bool
    sender_path: str
    reader_path: str
    required_cache_version: str
    candidate_pool_mode: str
    packet_pooling_mode: str
    sender_ablation_mode: str
    sender_ablation_seed: int
    packet_space: str
    packet_input_dim: int
    receiver_projection_rank: int
    receiver_use_token_gate: bool
    receiver_ablation_mode: str
    receiver_gate_mode: str
    receiver_kv_mapping: str
    receiver_adapter_sharing: str
    sender_layer_indices: list[int]
    receiver_inject_layer_indices: list[int]
    packet_cache_dir: str | None


@dataclass(frozen=True)
class CPMBTrainableParameterSummary:
    total_trainable_parameters: int
    sender_backbone_trainable_parameters: int
    receiver_backbone_trainable_parameters: int
    packet_encoder_trainable_parameters: int
    receiver_adapter_trainable_parameters: int


@dataclass(frozen=True)
class TopKKDLossResult:
    loss: torch.Tensor
    metrics: dict[str, float]


def freeze_module(module: nn.Module) -> None:
    for parameter in module.parameters():
        parameter.requires_grad = False


def count_trainable_parameters(parameters: list[nn.Parameter]) -> int:
    return sum(parameter.numel() for parameter in parameters if parameter.requires_grad)


def compute_topk_kd_loss(
    student_logits: torch.Tensor,
    student_prompt_token_lengths: list[int],
    teacher_topk_batch: list[dict[str, Any]],
    temperature: float,
    invalid_index_policy: str = "skip",
) -> TopKKDLossResult:
    if invalid_index_policy not in {"skip", "clamp"}:
        raise ValueError(
            "kd_invalid_index_policy must be one of: skip, clamp"
        )

    student_vocab_size = int(student_logits.shape[-1])
    loss_terms = []
    kd_total_token_count = 0
    kd_valid_token_count = 0
    kd_invalid_token_count = 0
    kd_skipped_positions = 0
    kd_effective_positions = 0
    kd_out_of_range_positions = 0

    for batch_index, teacher_entry in enumerate(teacher_topk_batch):
        if teacher_entry is None:
            continue
        if hasattr(teacher_entry, "positions"):
            positions = teacher_entry.positions
            token_ids = teacher_entry.token_ids
            teacher_logits = teacher_entry.logits
        else:
            positions = teacher_entry.get("positions", [])
            token_ids = teacher_entry.get("token_ids", [])
            teacher_logits = teacher_entry.get("logits", [])

        prompt_token_length = int(student_prompt_token_lengths[batch_index])
        positions_tensor = torch.as_tensor(
            positions,
            device=student_logits.device,
            dtype=torch.long,
        )
        token_ids_tensor = torch.as_tensor(
            token_ids,
            device=student_logits.device,
            dtype=torch.long,
        )
        teacher_logits_tensor = torch.as_tensor(
            teacher_logits,
            device=student_logits.device,
            dtype=torch.float32,
        )

        for answer_relative_pos, vocab_ids, vocab_logits in zip(
            positions_tensor.tolist(),
            token_ids_tensor,
            teacher_logits_tensor,
        ):
            seq_index = prompt_token_length - 1 + int(answer_relative_pos)
            row_token_count = int(vocab_ids.numel())
            kd_total_token_count += row_token_count
            if seq_index < 0 or seq_index >= student_logits.shape[1]:
                kd_skipped_positions += 1
                kd_out_of_range_positions += 1
                continue

            finite_mask = torch.isfinite(vocab_logits)
            if invalid_index_policy == "skip":
                valid_id_mask = (vocab_ids >= 0) & (vocab_ids < student_vocab_size)
                valid_mask = finite_mask & valid_id_mask
                valid_token_count = int(valid_mask.sum().item())
                kd_invalid_token_count += row_token_count - valid_token_count
                if valid_token_count == 0:
                    kd_skipped_positions += 1
                    continue
                selected_ids = vocab_ids[valid_mask]
                selected_teacher_logits = vocab_logits[valid_mask]
            else:
                valid_id_mask = (vocab_ids >= 0) & (vocab_ids < student_vocab_size)
                kd_invalid_token_count += int((~valid_id_mask).sum().item())
                selected_mask = finite_mask
                selected_token_count = int(selected_mask.sum().item())
                if selected_token_count == 0:
                    kd_skipped_positions += 1
                    continue
                selected_ids = vocab_ids.clamp(min=0, max=student_vocab_size - 1)[
                    selected_mask
                ]
                selected_teacher_logits = vocab_logits[selected_mask]
                valid_token_count = selected_token_count

            kd_valid_token_count += valid_token_count
            kd_effective_positions += 1

            student_slice = (
                student_logits[batch_index, seq_index, selected_ids].float() / temperature
            )
            teacher_slice = selected_teacher_logits.float() / temperature
            teacher_probs = torch.softmax(teacher_slice, dim=-1)
            student_log_probs = torch.log_softmax(student_slice, dim=-1)
            loss_term = torch.sum(
                teacher_probs * (torch.log(teacher_probs + 1e-8) - student_log_probs)
            )
            if not torch.isfinite(loss_term):
                kd_effective_positions -= 1
                kd_skipped_positions += 1
                kd_valid_token_count -= valid_token_count
                continue
            loss_terms.append(loss_term)

    metrics = {
        "kd_total_token_count": float(kd_total_token_count),
        "kd_valid_token_count": float(kd_valid_token_count),
        "kd_invalid_token_count": float(kd_invalid_token_count),
        "kd_valid_ratio": (
            float(kd_valid_token_count) / float(kd_total_token_count)
            if kd_total_token_count > 0
            else 0.0
        ),
        "kd_skipped_positions": float(kd_skipped_positions),
        "kd_effective_positions": float(kd_effective_positions),
        "kd_out_of_range_positions": float(kd_out_of_range_positions),
    }
    if not loss_terms:
        return TopKKDLossResult(
            loss=torch.zeros((), device=student_logits.device, dtype=student_logits.dtype),
            metrics=metrics,
        )
    return TopKKDLossResult(
        loss=torch.stack(loss_terms).mean() * (temperature**2),
        metrics=metrics,
    )


def _safe_mean(values: list[float]) -> float:
    if not values:
        return 0.0
    return float(sum(values) / len(values))


def _resolve_packet_length_from_metadata(
    metadata: dict[str, Any],
    packet_batch: torch.Tensor,
) -> float:
    packet_shape = metadata.get("packet_shape")
    if isinstance(packet_shape, list):
        if len(packet_shape) == 3:
            return float(packet_shape[1])
        if len(packet_shape) == 2:
            return float(packet_shape[0])
        if len(packet_shape) == 1:
            return float(packet_shape[0])
    return float(packet_batch.shape[1])


def summarize_packet_and_reader_metrics(
    packet_metadata: list[dict[str, Any]],
    injection_state: dict[int, dict[str, Any]],
    packet_batch: torch.Tensor,
) -> dict[str, Any]:
    selected_token_counts = []
    candidate_token_counts = []
    candidate_layer_counts = []
    selected_candidate_ratios = []
    packet_lengths = []
    packet_dims = []
    layer_weight_values = []
    for metadata in packet_metadata:
        selected_token_count = metadata.get("selected_token_count")
        candidate_token_count = metadata.get("candidate_token_count")
        candidate_layer_indices = metadata.get("candidate_layer_indices") or []
        layer_weights = metadata.get("layer_fusion_weights") or []
        if selected_token_count is not None:
            selected_token_counts.append(float(selected_token_count))
        if candidate_token_count is not None:
            candidate_token_counts.append(float(candidate_token_count))
        if selected_token_count is not None and candidate_token_count not in (None, 0):
            selected_candidate_ratios.append(
                float(selected_token_count) / float(candidate_token_count)
            )
        if candidate_layer_indices:
            candidate_layer_counts.append(float(len(candidate_layer_indices)))
        if layer_weights:
            layer_weight_values.extend(float(value) for value in layer_weights)
        packet_lengths.append(_resolve_packet_length_from_metadata(metadata, packet_batch))
        packet_dims.append(float(metadata.get("packet_latent_dim") or metadata.get("packet_dim") or packet_batch.shape[-1]))

    gate_values = []
    gate_activation_ratios = []
    token_gate_enabled_flags = []
    for layer_state in injection_state.values():
        gate_value = layer_state.get("gate_value")
        if gate_value is not None:
            gate_values.append(float(gate_value))
        gate_activation_ratio = layer_state.get("gate_activation_ratio")
        if gate_activation_ratio is not None:
            gate_activation_ratios.append(float(gate_activation_ratio))
        token_gate_enabled_flags.append(1.0 if layer_state.get("token_gate_enabled") else 0.0)

    packet_rms = float(packet_batch.float().pow(2).mean().sqrt().detach().cpu().item())
    return {
        "selected_token_count_mean": _safe_mean(selected_token_counts),
        "candidate_token_count_mean": _safe_mean(candidate_token_counts),
        "selected_candidate_ratio_mean": _safe_mean(selected_candidate_ratios),
        "candidate_layer_count_mean": _safe_mean(candidate_layer_counts),
        "packet_length_mean": _safe_mean(packet_lengths),
        "packet_slot_count_mean": _safe_mean(packet_lengths),
        "packet_dim_mean": _safe_mean(packet_dims),
        "layer_weight_mean": _safe_mean(layer_weight_values),
        "gate_mean": _safe_mean(gate_values),
        "gate_activation_ratio_mean": _safe_mean(gate_activation_ratios),
        "token_gate_enabled_ratio": _safe_mean(token_gate_enabled_flags),
        "packet_rms": packet_rms,
    }




def apply_training_budget_mask(
    packet_batch: torch.Tensor,
    *,
    enabled: bool,
    min_slots: int,
    slot_dropout_prob: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    if not enabled:
        return packet_batch, {
            "budget_aware_training": 0.0,
            "budget_mask_min_slots": float(min_slots),
            "budget_slot_dropout_prob": float(slot_dropout_prob),
            "budget_effective_slots_mean": float(packet_batch.shape[1]),
            "budget_slot_keep_ratio_mean": 1.0,
        }
    if packet_batch.ndim != 3:
        raise ValueError(f"Expected packet_batch shape [B, M, D], got {tuple(packet_batch.shape)}.")
    batch_size, max_slots, _ = packet_batch.shape
    min_slots = max(1, min(int(min_slots), int(max_slots)))
    slot_dropout_prob = min(max(float(slot_dropout_prob), 0.0), 1.0)

    masked = torch.zeros_like(packet_batch)
    effective_slots: list[float] = []
    keep_ratios: list[float] = []
    for batch_index in range(batch_size):
        if min_slots == max_slots:
            prefix_slots = max_slots
        else:
            prefix_slots = int(
                torch.randint(
                    low=min_slots,
                    high=max_slots + 1,
                    size=(1,),
                    device=packet_batch.device,
                ).item()
            )
        keep_mask = torch.ones(prefix_slots, device=packet_batch.device, dtype=packet_batch.dtype)
        if slot_dropout_prob > 0.0 and prefix_slots > min_slots:
            sampled = torch.rand(prefix_slots, device=packet_batch.device) >= slot_dropout_prob
            sampled[:min_slots] = True
            keep_mask = sampled.to(dtype=packet_batch.dtype)
        masked[batch_index, :prefix_slots, :] = packet_batch[batch_index, :prefix_slots, :] * keep_mask[:, None]
        kept_slots = float(keep_mask.sum().detach().cpu().item())
        effective_slots.append(kept_slots)
        keep_ratios.append(kept_slots / float(max_slots))

    return masked, {
        "budget_aware_training": 1.0,
        "budget_mask_min_slots": float(min_slots),
        "budget_slot_dropout_prob": float(slot_dropout_prob),
        "budget_effective_slots_mean": _safe_mean(effective_slots),
        "budget_slot_keep_ratio_mean": _safe_mean(keep_ratios),
    }

def compute_budget_loss(
    receiver_training_metrics: dict[str, torch.Tensor],
    *,
    budget_mode: str,
    budget_gate_target: float,
    budget_packet_rms_target: float,
) -> tuple[torch.Tensor | None, dict[str, float]]:
    gate_mean_metric = receiver_training_metrics.get("gate_mean")
    gate_activation_ratio_metric = receiver_training_metrics.get("gate_activation_ratio")
    packet_rms_metric = receiver_training_metrics.get("packet_rms")
    budget_stats = {
        "budget_gate_mean": float(gate_mean_metric.detach().cpu().item())
        if gate_mean_metric is not None
        else 0.0,
        "budget_gate_activation_ratio": float(
            gate_activation_ratio_metric.detach().cpu().item()
        )
        if gate_activation_ratio_metric is not None
        else 0.0,
        "budget_packet_rms": float(packet_rms_metric.detach().cpu().item())
        if packet_rms_metric is not None
        else 0.0,
        "budget_gate_penalty": 0.0,
        "budget_packet_rms_penalty": 0.0,
    }
    if budget_mode == "off":
        return None, budget_stats

    if budget_mode not in {"gate_mean", "gate_mean_packet_rms"}:
        raise ValueError(
            "budget_mode must be one of: off, gate_mean, gate_mean_packet_rms"
        )

    if not receiver_training_metrics:
        return None, budget_stats

    device = next(iter(receiver_training_metrics.values())).device
    dtype = next(iter(receiver_training_metrics.values())).dtype
    gate_mean = receiver_training_metrics.get(
        "gate_mean",
        torch.zeros((), device=device, dtype=dtype),
    )
    gate_activation_ratio = receiver_training_metrics.get(
        "gate_activation_ratio",
        torch.zeros((), device=device, dtype=dtype),
    )
    packet_rms = receiver_training_metrics.get(
        "packet_rms",
        torch.zeros((), device=device, dtype=dtype),
    )
    gate_penalty = torch.relu(
        gate_mean - torch.as_tensor(budget_gate_target, device=device, dtype=dtype)
    )
    packet_rms_penalty = torch.relu(
        packet_rms
        - torch.as_tensor(budget_packet_rms_target, device=device, dtype=dtype)
    )
    budget_loss = gate_penalty
    if budget_mode == "gate_mean_packet_rms":
        budget_loss = budget_loss + packet_rms_penalty

    budget_stats["budget_gate_mean"] = float(gate_mean.detach().cpu().item())
    budget_stats["budget_gate_activation_ratio"] = float(
        gate_activation_ratio.detach().cpu().item()
    )
    budget_stats["budget_packet_rms"] = float(packet_rms.detach().cpu().item())
    budget_stats["budget_gate_penalty"] = float(gate_penalty.detach().cpu().item())
    budget_stats["budget_packet_rms_penalty"] = float(
        packet_rms_penalty.detach().cpu().item()
    )
    return budget_loss, budget_stats


def compose_training_loss(
    *,
    ce_loss: torch.Tensor,
    ce_weight: float,
    kd_loss: torch.Tensor | None,
    kd_weight: float,
    budget_loss: torch.Tensor | None,
    budget_weight: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    total_loss = ce_weight * ce_loss
    if kd_loss is not None and kd_weight > 0.0:
        total_loss = total_loss + kd_weight * kd_loss
    if budget_loss is not None and budget_weight > 0.0:
        total_loss = total_loss + budget_weight * budget_loss
    return total_loss, {
        "loss_total": float(total_loss.detach().cpu().item()),
        "loss_ce": float(ce_loss.detach().cpu().item()),
        "loss_kd": float(kd_loss.detach().cpu().item()) if kd_loss is not None else 0.0,
        "loss_budget": (
            float(budget_loss.detach().cpu().item())
            if budget_loss is not None
            else 0.0
        ),
    }


class CPMBModel(nn.Module):
    def __init__(
        self,
        sender_model_name_or_path: str,
        receiver_model_name_or_path: str,
        device: str,
        packet_cache_dir: str | None = None,
        use_sender_cache_only: bool = False,
        sender_path: str = "simplified",
        sender_layer_indices: list[int] | None = None,
        receiver_inject_layer_indices: list[int] | None = None,
        packet_length: int = 32,
        packet_proj_dim: int = 1024,
        t_sel: int = 192,
        t_cand: int = 288,
        selection_window_size: int = 256,
        selection_per_window_quota: int = 1,
        redundancy_radius: int = 6,
        tau_red: float = 0.90,
        lambda_v: float = 0.55,
        lambda_q: float = 0.30,
        lambda_r: float = 0.15,
        eta_v: float = 0.45,
        eta_k: float = 0.20,
        eta_d: float = 0.35,
        sender_projection_rank: int = 64,
        candidate_pool_mode: str = "manual",
        candidate_pool_start_ratio: float = 0.35,
        candidate_pool_end_ratio: float = 0.80,
        packet_pooling_mode: str = "simple",
        sender_ablation_mode: str = "full",
        sender_ablation_seed: int = 42,
        reader_path: str = "legacy",
        receiver_projection_rank: int = 64,
        receiver_use_token_gate: bool = True,
        receiver_ablation_mode: str = "full",
        receiver_gate_mode: str = "learned",
        receiver_kv_mapping: str = "separate",
        receiver_adapter_sharing: str = "per_layer",
        max_sender_input_length: int = 4096,
    ) -> None:
        super().__init__()
        self.sender_model_name_or_path = sender_model_name_or_path
        self.receiver_model_name_or_path = receiver_model_name_or_path
        self.device_name = device
        self.packet_cache_dir = packet_cache_dir
        self.use_sender_cache_only = use_sender_cache_only

        resolved_sender_layer_indices = (
            sender_layer_indices or list(DEFAULT_SENDER_LAYER_INDICES)
        )
        sender_layer_input_dims = None
        self.loaded_sender_model = None
        if self.use_sender_cache_only:
            if packet_cache_dir is None:
                raise ValueError(
                    "use_sender_cache_only=True requires packet_cache_dir."
                )
            cached_layer_indices, sender_layer_input_dims = infer_sender_layer_spec_from_cache(
                packet_cache_dir
            )
            if sender_layer_indices is None:
                resolved_sender_layer_indices = cached_layer_indices
        else:
            self.loaded_sender_model = load_causal_lm(
                sender_model_name_or_path,
                device=device,
            )
        self.loaded_receiver_model = load_causal_lm(
            receiver_model_name_or_path,
            device=device,
        )
        if self.loaded_sender_model is not None:
            freeze_module(self.loaded_sender_model.model)
        freeze_module(self.loaded_receiver_model.model)

        receiver_hidden_size = self.loaded_receiver_model.model.get_input_embeddings().weight.shape[1]
        self.sender_packet_builder = SenderPacketBuilder(
            loaded_sender_model=self.loaded_sender_model,
            sender_model_name_or_path=sender_model_name_or_path,
            receiver_hidden_size=int(receiver_hidden_size),
            sender_layer_indices=resolved_sender_layer_indices,
            sender_layer_input_dims=sender_layer_input_dims,
            sender_path=sender_path,
            packet_length=packet_length,
            packet_proj_dim=packet_proj_dim,
            t_sel=t_sel,
            t_cand=t_cand,
            selection_window_size=selection_window_size,
            selection_per_window_quota=selection_per_window_quota,
            redundancy_radius=redundancy_radius,
            tau_red=tau_red,
            lambda_v=lambda_v,
            lambda_q=lambda_q,
            lambda_r=lambda_r,
            eta_v=eta_v,
            eta_k=eta_k,
            eta_d=eta_d,
            sender_projection_rank=sender_projection_rank,
            candidate_pool_mode=candidate_pool_mode,
            candidate_pool_start_ratio=candidate_pool_start_ratio,
            candidate_pool_end_ratio=candidate_pool_end_ratio,
            packet_pooling_mode=packet_pooling_mode,
            sender_ablation_mode=sender_ablation_mode,
            sender_ablation_seed=sender_ablation_seed,
            max_sender_input_length=max_sender_input_length,
        )
        self.receiver_packet_reader = ReceiverPacketReader(
            receiver_model=self.loaded_receiver_model.model,
            inject_layer_indices=receiver_inject_layer_indices
            or list(DEFAULT_RECEIVER_INJECT_LAYERS),
            packet_input_dim=self.sender_packet_builder.output_packet_dim,
            reader_path=reader_path,
            receiver_projection_rank=receiver_projection_rank,
            receiver_use_token_gate=receiver_use_token_gate,
            receiver_ablation_mode=receiver_ablation_mode,
            receiver_gate_mode=receiver_gate_mode,
            receiver_kv_mapping=receiver_kv_mapping,
            receiver_adapter_sharing=receiver_adapter_sharing,
        )
        target_device = self.loaded_receiver_model.device
        self.sender_packet_builder.to(target_device)
        self.receiver_packet_reader.to(target_device)
        self.runtime_info = CPMBRuntimeInfo(
            use_sender_cache_only=self.use_sender_cache_only,
            sender_model_loaded=self.loaded_sender_model is not None,
            receiver_model_loaded=True,
            sender_path=self.sender_packet_builder.sender_path,
            reader_path=self.receiver_packet_reader.reader_path,
            required_cache_version=(
                "v2" if self.sender_packet_builder.sender_path == "final_v2" else "v1_or_v2"
            ),
            candidate_pool_mode=self.sender_packet_builder.candidate_pool_mode,
            packet_pooling_mode=self.sender_packet_builder.packet_pooling_mode,
            sender_ablation_mode=self.sender_packet_builder.sender_ablation_mode,
            sender_ablation_seed=self.sender_packet_builder.sender_ablation_seed,
            packet_space=self.sender_packet_builder.packet_space,
            packet_input_dim=self.sender_packet_builder.output_packet_dim,
            receiver_projection_rank=self.receiver_packet_reader.receiver_projection_rank,
            receiver_use_token_gate=self.receiver_packet_reader.receiver_use_token_gate,
            receiver_ablation_mode=self.receiver_packet_reader.receiver_ablation_mode,
            receiver_gate_mode=self.receiver_packet_reader.receiver_gate_mode,
            receiver_kv_mapping=self.receiver_packet_reader.receiver_kv_mapping,
            receiver_adapter_sharing=self.receiver_packet_reader.receiver_adapter_sharing,
            sender_layer_indices=list(self.sender_packet_builder.sender_layer_indices),
            receiver_inject_layer_indices=list(
                self.receiver_packet_reader.inject_layer_indices
            ),
            packet_cache_dir=str(packet_cache_dir) if packet_cache_dir is not None else None,
        )

    def trainable_parameters(self):
        return (
            self.sender_packet_builder.trainable_parameters()
            + self.receiver_packet_reader.trainable_parameters()
        )

    def get_runtime_info(self) -> CPMBRuntimeInfo:
        return self.runtime_info

    def get_trainable_parameter_summary(self) -> CPMBTrainableParameterSummary:
        sender_backbone_params: list[nn.Parameter] = []
        if self.loaded_sender_model is not None:
            sender_backbone_params = list(self.loaded_sender_model.model.parameters())

        receiver_backbone_params = list(self.loaded_receiver_model.model.parameters())
        packet_encoder_params = self.sender_packet_builder.trainable_parameters()
        receiver_adapter_params = self.receiver_packet_reader.trainable_parameters()

        sender_backbone_trainable = count_trainable_parameters(sender_backbone_params)
        receiver_backbone_trainable = count_trainable_parameters(receiver_backbone_params)
        packet_encoder_trainable = count_trainable_parameters(packet_encoder_params)
        receiver_adapter_trainable = count_trainable_parameters(receiver_adapter_params)

        return CPMBTrainableParameterSummary(
            total_trainable_parameters=packet_encoder_trainable
            + receiver_adapter_trainable,
            sender_backbone_trainable_parameters=sender_backbone_trainable,
            receiver_backbone_trainable_parameters=receiver_backbone_trainable,
            packet_encoder_trainable_parameters=packet_encoder_trainable,
            receiver_adapter_trainable_parameters=receiver_adapter_trainable,
        )

    def build_packet_batch(
        self,
        batch: TrainBatch,
    ) -> PacketBuilderBatchOutput:
        from cpmb.data.sample_formats import QASample

        samples = [
            QASample(
                sample_id=sample_id,
                question=question,
                context=context,
                answer=answer,
            )
            for sample_id, question, context, answer in zip(
                batch.sample_ids,
                batch.questions,
                batch.contexts,
                batch.answers,
            )
        ]
        return self.sender_packet_builder.build_packets(
            samples=samples,
            cached_sender_states=batch.cached_sender_states,
        )

    def forward(
        self,
        batch: TrainBatch,
        max_receiver_input_length: int,
        teacher_topk_batch: list[dict[str, Any]] | None = None,
        kd_temperature: float = 2.0,
        kd_weight: float = 1.0,
        kd_invalid_index_policy: str = "skip",
        ce_weight: float = 0.5,
        budget_weight: float = 0.0,
        budget_mode: str = "off",
        budget_gate_target: float = 0.30,
        budget_packet_rms_target: float = 1.0,
        budget_aware_training: bool = False,
        budget_mask_min_slots: int = 1,
        budget_slot_dropout_prob: float = 0.0,
    ) -> CPMBForwardOutput:
        packet_output = self.build_packet_batch(batch)
        packet_batch, communication_budget_metrics = apply_training_budget_mask(
            packet_output.stacked_packet_tensor,
            enabled=bool(budget_aware_training and self.training),
            min_slots=budget_mask_min_slots,
            slot_dropout_prob=budget_slot_dropout_prob,
        )
        receiver_output = self.receiver_packet_reader.forward_train_batch(
            tokenizer=self.loaded_receiver_model.tokenizer,
            device=self.loaded_receiver_model.device,
            questions=batch.questions,
            answers=batch.answers,
            packet_batch=packet_batch,
            max_input_length=max_receiver_input_length,
        )
        ce_loss = receiver_output.loss
        kd_loss = None
        budget_loss = None
        kd_metrics = {
            "kd_total_token_count": 0.0,
            "kd_valid_token_count": 0.0,
            "kd_invalid_token_count": 0.0,
            "kd_valid_ratio": 0.0,
            "kd_skipped_positions": 0.0,
            "kd_effective_positions": 0.0,
            "kd_out_of_range_positions": 0.0,
            "kd_invalid_index_policy": kd_invalid_index_policy,
        }

        if teacher_topk_batch is not None and kd_weight > 0.0:
            kd_result = compute_topk_kd_loss(
                student_logits=receiver_output.logits,
                student_prompt_token_lengths=receiver_output.prompt_token_lengths,
                teacher_topk_batch=teacher_topk_batch,
                temperature=kd_temperature,
                invalid_index_policy=kd_invalid_index_policy,
            )
            kd_loss = kd_result.loss
            kd_metrics.update(kd_result.metrics)

        budget_loss, budget_metrics = compute_budget_loss(
            receiver_training_metrics=receiver_output.training_metrics,
            budget_mode=budget_mode if budget_weight > 0.0 else "off",
            budget_gate_target=budget_gate_target,
            budget_packet_rms_target=budget_packet_rms_target,
        )
        total_loss, loss_metrics = compose_training_loss(
            ce_loss=ce_loss,
            ce_weight=ce_weight,
            kd_loss=kd_loss,
            kd_weight=kd_weight,
            budget_loss=budget_loss,
            budget_weight=budget_weight,
        )

        metrics = summarize_packet_and_reader_metrics(
            packet_metadata=[packet.metadata for packet in packet_output.packets],
            injection_state=receiver_output.injection_state,
            packet_batch=packet_batch,
        )
        metrics.update(
            {
                **loss_metrics,
                **communication_budget_metrics,
                "lambda_kd_current": float(kd_weight),
                **kd_metrics,
                "budget_weight": float(budget_weight),
                "budget_mode": budget_mode,
                **budget_metrics,
            }
        )

        return CPMBForwardOutput(
            loss=total_loss,
            ce_loss=ce_loss,
            kd_loss=kd_loss,
            budget_loss=budget_loss,
            kd_weight_current=float(kd_weight),
            packet_batch=packet_batch,
            packet_metadata=[packet.metadata for packet in packet_output.packets],
            receiver_output=receiver_output,
            metrics=metrics,
        )

    @torch.no_grad()
    def generate(
        self,
        batch: TrainBatch,
        max_receiver_input_length: int,
        max_new_tokens: int,
        packet_output: PacketBuilderBatchOutput | None = None,
    ) -> tuple[list[str], PacketBuilderBatchOutput, ReceiverBatchOutput]:
        if packet_output is None:
            packet_output = self.build_packet_batch(batch)
        predictions, receiver_output = self.receiver_packet_reader.generate_batch(
            tokenizer=self.loaded_receiver_model.tokenizer,
            device=self.loaded_receiver_model.device,
            questions=batch.questions,
            packet_batch=packet_output.stacked_packet_tensor,
            max_input_length=max_receiver_input_length,
            max_new_tokens=max_new_tokens,
        )
        return predictions, packet_output, receiver_output

    def save_trainable_checkpoint(
        self,
        output_path: str,
        optimizer: torch.optim.Optimizer | None,
        step: int,
        epoch: int,
        save_optimizer_state: bool = False,
        extra_state: dict[str, Any] | None = None,
    ) -> None:
        checkpoint = {
            "step": step,
            "epoch": epoch,
            "sender_packet_encoder": self.sender_packet_builder.lightweight_state_dict(),
            "receiver_packet_adapters": self.receiver_packet_reader.lightweight_state_dict(),
            "sender_model_name_or_path": self.sender_model_name_or_path,
            "receiver_model_name_or_path": self.receiver_model_name_or_path,
            "use_sender_cache_only": self.use_sender_cache_only,
            "packet_cache_dir": self.packet_cache_dir,
            "sender_path": self.sender_packet_builder.sender_path,
            "reader_path": self.receiver_packet_reader.reader_path,
            "cache_version": self.runtime_info.required_cache_version,
            "required_cache_version": self.runtime_info.required_cache_version,
            "packet_pooling_mode": self.sender_packet_builder.packet_pooling_mode,
            "sender_ablation_mode": self.sender_packet_builder.sender_ablation_mode,
            "sender_ablation_seed": self.sender_packet_builder.sender_ablation_seed,
            "packet_space": self.sender_packet_builder.packet_space,
            "packet_input_dim": self.sender_packet_builder.output_packet_dim,
            "receiver_projection_rank": self.receiver_packet_reader.receiver_projection_rank,
            "receiver_use_token_gate": self.receiver_packet_reader.receiver_use_token_gate,
            "receiver_ablation_mode": self.receiver_packet_reader.receiver_ablation_mode,
            "receiver_gate_mode": self.receiver_packet_reader.receiver_gate_mode,
            "receiver_kv_mapping": self.receiver_packet_reader.receiver_kv_mapping,
            "receiver_adapter_sharing": self.receiver_packet_reader.receiver_adapter_sharing,
            "sender_layer_indices": list(self.sender_packet_builder.sender_layer_indices),
            "receiver_inject_layer_indices": list(
                self.receiver_packet_reader.inject_layer_indices
            ),
            "runtime_info": self.runtime_info.__dict__,
            "trainable_parameter_summary": self.get_trainable_parameter_summary().__dict__,
        }
        if save_optimizer_state and optimizer is not None:
            checkpoint["optimizer"] = optimizer.state_dict()
        if extra_state:
            checkpoint.update(extra_state)
        torch.save(checkpoint, output_path)

    def load_trainable_checkpoint(self, checkpoint_path: str) -> dict[str, Any]:
        checkpoint = torch.load(checkpoint_path, map_location=self.loaded_receiver_model.device)
        sender_state = checkpoint.get("sender_packet_encoder")
        if sender_state is None:
            sender_state = checkpoint["sender_packet_builder"]
        receiver_state = checkpoint.get("receiver_packet_adapters")
        if receiver_state is None:
            receiver_state = checkpoint["receiver_packet_reader"]
        self.sender_packet_builder.load_lightweight_state_dict(sender_state)
        self.receiver_packet_reader.load_lightweight_state_dict(receiver_state)
        return checkpoint
