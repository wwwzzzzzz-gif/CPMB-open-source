from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from cpmb.data.input_builders import (
    build_cpmb_receiver_prompt,
    build_openbookqa_receiver_text,
    build_openbookqa_sender_text,
)
from cpmb.data.sample_formats import QASample
from cpmb.eval.model_wrappers import load_causal_lm, temporary_padding_side
from cpmb.modules.c2c_fuser import C2CFuser
from cpmb.modules.c2c_token_alignment import TokenAlignment
from cpmb.modules.c2c_factprefix_alignment import build_factprefix_alignment
from cpmb.modules.packet_reader import resolve_layer_index, resolve_receiver_num_layers_and_blocks
from cpmb.train.mcqa_objectives import OPTION_LABELS


DEFAULT_C2C_SENDER_LAYERS = [16, 20, 24, 28]
DEFAULT_C2C_RECEIVER_LAYERS = [16, 20, 24, 28]


@dataclass(frozen=True)
class C2CParameterSummary:
    sender_frozen_parameters: int
    receiver_frozen_parameters: int
    c2c_trainable_parameters: int


@dataclass(frozen=True)
class C2COptionOutput:
    option_scores: torch.Tensor
    prompt_token_lengths: list[int]
    metrics: dict[str, Any]


@dataclass(frozen=True)
class C2CLossOutput:
    loss: torch.Tensor
    option_scores: torch.Tensor
    metrics: dict[str, Any]


@dataclass
class C2CFusionContext:
    key: torch.Tensor
    value: torch.Tensor
    mask: torch.Tensor
    selected_count_by_sample: dict[int, int]
    available_count_by_sample: dict[int, int]
    selected_count_by_sender_layer: dict[int, dict[int, int]]
    available_count_by_sender_layer: dict[int, dict[int, int]]
    estimated_comm_bytes_by_sample: dict[int, int]
    sender_layers: list[int]
    stream_budget: dict[int, int]


def freeze_module(module: nn.Module) -> None:
    for parameter in module.parameters():
        parameter.requires_grad = False


def count_parameters(parameters: list[nn.Parameter]) -> int:
    return sum(parameter.numel() for parameter in parameters)


def count_trainable_parameters(parameters: list[nn.Parameter]) -> int:
    return sum(parameter.numel() for parameter in parameters if parameter.requires_grad)


def parse_layer_indices(raw_value: str | list[int] | tuple[int, ...]) -> list[int]:
    if isinstance(raw_value, str):
        values = [int(item.strip()) for item in raw_value.split(",") if item.strip()]
    else:
        values = [int(item) for item in raw_value]
    if not values:
        raise ValueError("Layer index list must not be empty.")
    return values


def resolve_attention_module(block: Any) -> Any:
    for attr_name in ("self_attn", "attention", "attn"):
        module = getattr(block, attr_name, None)
        if module is not None and hasattr(module, "k_proj") and hasattr(module, "v_proj"):
            return module
    raise RuntimeError("Failed to locate a self-attention module with k_proj/v_proj.")


def projection_output_dim(projection: Any) -> int:
    value = getattr(projection, "out_features", None)
    if isinstance(value, int) and value > 0:
        return value
    weight = getattr(projection, "weight", None)
    if weight is not None and getattr(weight, "ndim", 0) >= 2:
        return int(weight.shape[0])
    raise RuntimeError("Failed to resolve projection output dimension.")


def sample_fact_text(sample: QASample) -> str:
    sender_text = build_openbookqa_sender_text(sample)
    if sender_text.strip():
        return sender_text.strip()
    if isinstance(sample.meta, dict):
        fact = sample.meta.get("fact1")
        if fact is not None:
            return f"Fact:\n{str(fact).strip()}"
    return "Fact:"


def build_c2c_receiver_prompt(sample: QASample) -> str:
    return build_cpmb_receiver_prompt(build_openbookqa_receiver_text(sample))


def allocate_total_budget(total_budget: int, layer_indices: list[int]) -> dict[int, int]:
    if total_budget <= 0:
        return {}
    if not layer_indices:
        return {}
    base, remainder = divmod(int(total_budget), len(layer_indices))
    return {
        int(layer): base + (1 if index < remainder else 0)
        for index, layer in enumerate(layer_indices)
    }


def build_receiver_to_sender_layer_map(
    *,
    sender_layer_indices: list[int],
    receiver_layer_indices: list[int],
) -> dict[int, list[int]]:
    if not sender_layer_indices:
        raise ValueError("sender_layer_indices must not be empty.")
    if not receiver_layer_indices:
        raise ValueError("receiver_layer_indices must not be empty.")
    if len(sender_layer_indices) == len(receiver_layer_indices):
        return {
            int(receiver_layer): [int(sender_layer)]
            for receiver_layer, sender_layer in zip(receiver_layer_indices, sender_layer_indices)
        }
    if len(sender_layer_indices) > len(receiver_layer_indices):
        base, remainder = divmod(len(sender_layer_indices), len(receiver_layer_indices))
        layer_map: dict[int, list[int]] = {}
        cursor = 0
        for index, receiver_layer in enumerate(receiver_layer_indices):
            stream_count = base + (1 if index < remainder else 0)
            layer_map[int(receiver_layer)] = [
                int(layer) for layer in sender_layer_indices[cursor : cursor + stream_count]
            ]
            cursor += stream_count
        return layer_map

    if len(receiver_layer_indices) == 1:
        return {int(receiver_layer_indices[0]): [int(sender_layer_indices[0])]}
    last_sender_index = len(sender_layer_indices) - 1
    last_receiver_index = len(receiver_layer_indices) - 1
    return {
        int(receiver_layer): [
            int(sender_layer_indices[round(index * last_sender_index / last_receiver_index)])
        ]
        for index, receiver_layer in enumerate(receiver_layer_indices)
    }


def allocate_stream_budgets(
    *,
    total_budget: int,
    receiver_layer_indices: list[int],
    layer_map: dict[int, list[int]],
) -> tuple[dict[int, int], dict[int, dict[int, int]]]:
    if int(total_budget) == 0:
        return (
            {int(layer): 0 for layer in receiver_layer_indices},
            {
                int(receiver_layer): {int(sender_layer): 0 for sender_layer in layer_map[int(receiver_layer)]}
                for receiver_layer in receiver_layer_indices
            },
        )
    if int(total_budget) < 0:
        return (
            {},
            {
                int(receiver_layer): {int(sender_layer): -1 for sender_layer in layer_map[int(receiver_layer)]}
                for receiver_layer in receiver_layer_indices
            },
        )
    per_layer_budget = allocate_total_budget(total_budget, receiver_layer_indices)
    per_layer_stream_budget: dict[int, dict[int, int]] = {}
    for receiver_layer in receiver_layer_indices:
        layer_budget = per_layer_budget.get(int(receiver_layer), -1)
        sender_layers = layer_map[int(receiver_layer)]
        if layer_budget <= 0:
            per_layer_stream_budget[int(receiver_layer)] = {
                int(sender_layer): layer_budget for sender_layer in sender_layers
            }
            continue
        base, remainder = divmod(int(layer_budget), len(sender_layers))
        per_layer_stream_budget[int(receiver_layer)] = {
            int(sender_layer): base + (1 if index < remainder else 0)
            for index, sender_layer in enumerate(sender_layers)
        }
    return per_layer_budget, per_layer_stream_budget


class C2CFactPrefixModel(nn.Module):
    """
    C2C-FactPrefix-Slice-L4 for OpenBookQA MCQA.

    The sender sees Fact + receiver prompt. Sender selected-layer K/V
    projections for the receiver prompt suffix are aligned token-by-token to
    the receiver prompt. During receiver forward, selected attention layers
    fuse those aligned sender K/V projections into the receiver's own k_proj
    and v_proj outputs before attention weights are computed.
    """

    def __init__(
        self,
        *,
        sender_model_name_or_path: str,
        receiver_model_name_or_path: str,
        device: str = "auto",
        sender_layer_indices: list[int] | None = None,
        receiver_layer_indices: list[int] | None = None,
        gate_init: float = -3.0,
        max_seq_len: int = 512,
        disable_fusion: bool = False,
        force_gate: float | None = None,
        rope_align: bool = False,
        fuser_rank: int | None = None,
        c2c_total_kv_pairs: int | None = None,
        c2c_target_comm_bytes_bf16: int | None = None,
        c2c_comm_ratio_to_cpmb: float | None = None,
        cpmb_slots: int = 64,
        cpmb_latent_dim: int = 256,
        c2c_token_selection_strategy: str = "uniform_stride",
        sender_sees_receiver_text: bool = True,
        packet_ablation_mode: str = "normal",
        packet_ablation_seed: int = 42,
        random_packet_scale: float = 1.0,
        torch_dtype_name: str | None = None,
    ) -> None:
        super().__init__()
        if rope_align:
            raise NotImplementedError(
                "C2C_ROPE_ALIGN=1 is reserved for a later de-rotation/re-rotation implementation."
            )
        self.sender_model_name_or_path = sender_model_name_or_path
        self.receiver_model_name_or_path = receiver_model_name_or_path
        self.max_seq_len = int(max_seq_len)
        self.disable_fusion = bool(disable_fusion)
        self.force_gate = force_gate
        self.rope_align = bool(rope_align)
        self.fuser_rank = int(fuser_rank) if fuser_rank is not None and int(fuser_rank) > 0 else -1
        legacy_total_kv_pairs = (
            int(c2c_total_kv_pairs)
            if c2c_total_kv_pairs is not None and int(c2c_total_kv_pairs) > 0
            else -1
        )
        explicit_target_comm_bytes = (
            int(c2c_target_comm_bytes_bf16)
            if c2c_target_comm_bytes_bf16 is not None and int(c2c_target_comm_bytes_bf16) > 0
            else -1
        )
        self.c2c_comm_ratio_to_cpmb = (
            float(c2c_comm_ratio_to_cpmb)
            if c2c_comm_ratio_to_cpmb is not None and float(c2c_comm_ratio_to_cpmb) > 0
            else -1.0
        )
        self.cpmb_slots = int(cpmb_slots)
        self.cpmb_latent_dim = int(cpmb_latent_dim)
        if explicit_target_comm_bytes > 0:
            self.c2c_target_comm_bytes_bf16 = explicit_target_comm_bytes
        elif self.c2c_comm_ratio_to_cpmb > 0:
            self.c2c_target_comm_bytes_bf16 = int(
                self.c2c_comm_ratio_to_cpmb * self.cpmb_slots * self.cpmb_latent_dim * 2
            )
        else:
            self.c2c_target_comm_bytes_bf16 = -1
        self.c2c_token_selection_strategy = c2c_token_selection_strategy
        if self.c2c_token_selection_strategy not in {"uniform_stride", "first"}:
            raise ValueError(
                "c2c_token_selection_strategy must be one of: uniform_stride, first"
            )
        self.sender_sees_receiver_text = bool(sender_sees_receiver_text)
        if packet_ablation_mode not in {"normal", "zero", "random"}:
            raise ValueError("packet_ablation_mode must be one of: normal, zero, random")
        if random_packet_scale < 0:
            raise ValueError("random_packet_scale must be >= 0.")
        self.packet_ablation_mode = packet_ablation_mode
        self.packet_ablation_seed = int(packet_ablation_seed)
        self.random_packet_scale = float(random_packet_scale)
        self._ablation_call_index = 0

        self.loaded_sender_model = load_causal_lm(
            sender_model_name_or_path,
            device=device,
            torch_dtype_name=torch_dtype_name,
        )
        self.loaded_receiver_model = load_causal_lm(
            receiver_model_name_or_path,
            device=device,
            torch_dtype_name=torch_dtype_name,
        )
        freeze_module(self.loaded_sender_model.model)
        freeze_module(self.loaded_receiver_model.model)
        self.loaded_sender_model.model.eval()
        self.loaded_receiver_model.model.eval()

        sender_blocks, _ = resolve_receiver_num_layers_and_blocks(self.loaded_sender_model.model)
        receiver_blocks, _ = resolve_receiver_num_layers_and_blocks(self.loaded_receiver_model.model)
        self.sender_layer_indices = [
            resolve_layer_index(layer, len(sender_blocks))
            for layer in (sender_layer_indices or DEFAULT_C2C_SENDER_LAYERS)
        ]
        self.receiver_layer_indices = [
            resolve_layer_index(layer, len(receiver_blocks))
            for layer in (receiver_layer_indices or DEFAULT_C2C_RECEIVER_LAYERS)
        ]
        self.layer_map = build_receiver_to_sender_layer_map(
            sender_layer_indices=self.sender_layer_indices,
            receiver_layer_indices=self.receiver_layer_indices,
        )
        self.sender_attentions = {
            layer: resolve_attention_module(sender_blocks[layer])
            for layer in self.sender_layer_indices
        }
        self.receiver_attentions = {
            layer: resolve_attention_module(receiver_blocks[layer])
            for layer in self.receiver_layer_indices
        }

        self.layer_stream_specs: dict[int, dict[int, dict[str, int]]] = {}
        layer_specs: dict[int, dict[str, int]] = {}
        for receiver_layer, sender_layers in self.layer_map.items():
            receiver_attention = self.receiver_attentions[receiver_layer]
            stream_specs: dict[int, dict[str, int]] = {}
            for sender_layer in sender_layers:
                sender_attention = self.sender_attentions[sender_layer]
                stream_specs[int(sender_layer)] = {
                    "sender_key_dim": projection_output_dim(sender_attention.k_proj),
                    "sender_value_dim": projection_output_dim(sender_attention.v_proj),
                }
            first_stream = stream_specs[int(sender_layers[0])]
            for sender_layer, stream_spec in stream_specs.items():
                if (
                    stream_spec["sender_key_dim"] != first_stream["sender_key_dim"]
                    or stream_spec["sender_value_dim"] != first_stream["sender_value_dim"]
                ):
                    raise ValueError(
                        "Mapped C2C sender streams for a receiver layer must share K/V dims. "
                        f"receiver_layer={receiver_layer}, sender_layers={sender_layers}"
                    )
            self.layer_stream_specs[int(receiver_layer)] = stream_specs
            layer_specs[receiver_layer] = {
                "sender_key_dim": first_stream["sender_key_dim"],
                "sender_value_dim": first_stream["sender_value_dim"],
                "receiver_key_dim": projection_output_dim(receiver_attention.k_proj),
                "receiver_value_dim": projection_output_dim(receiver_attention.v_proj),
            }
        self.layer_specs = layer_specs
        if self.c2c_target_comm_bytes_bf16 > 0:
            self.c2c_total_kv_pairs = self._max_total_pairs_for_target_bytes(
                self.c2c_target_comm_bytes_bf16
            )
        else:
            self.c2c_total_kv_pairs = legacy_total_kv_pairs
        self.per_layer_budget, self.per_layer_stream_budget = allocate_stream_budgets(
            total_budget=self.c2c_total_kv_pairs,
            receiver_layer_indices=self.receiver_layer_indices,
            layer_map=self.layer_map,
        )
        self.c2c_fuser = C2CFuser(layer_specs, gate_init=gate_init, fuser_rank=self.fuser_rank)
        self.c2c_fuser.to(self.loaded_receiver_model.device)
        self._last_alignment_debug: list[dict[str, Any]] = []
        self._last_hook_metrics: dict[int, dict[str, torch.Tensor]] = {}

    @property
    def device(self) -> str:
        return self.loaded_receiver_model.device

    def trainable_parameters(self) -> list[nn.Parameter]:
        return self.c2c_fuser.trainable_parameters()

    def get_parameter_summary(self) -> C2CParameterSummary:
        sender_params = list(self.loaded_sender_model.model.parameters())
        receiver_params = list(self.loaded_receiver_model.model.parameters())
        return C2CParameterSummary(
            sender_frozen_parameters=count_parameters(sender_params)
            - count_trainable_parameters(sender_params),
            receiver_frozen_parameters=count_parameters(receiver_params)
            - count_trainable_parameters(receiver_params),
            c2c_trainable_parameters=count_trainable_parameters(
                list(self.c2c_fuser.parameters())
            ),
        )

    def get_budget_config(self) -> dict[str, Any]:
        actual_estimated_comm_bytes = self._estimate_budget_comm_bytes()
        total_selected = self.c2c_total_kv_pairs if self.c2c_total_kv_pairs >= 0 else None
        return {
            "c2c_total_kv_pairs": self.c2c_total_kv_pairs,
            "c2c_target_comm_bytes_bf16": self.c2c_target_comm_bytes_bf16,
            "cpmb_slots": self.cpmb_slots,
            "cpmb_latent_dim": self.cpmb_latent_dim,
            "c2c_comm_ratio_to_cpmb": self.c2c_comm_ratio_to_cpmb,
            "c2c_token_selection_strategy": self.c2c_token_selection_strategy,
            "token_selection_strategy": self.c2c_token_selection_strategy,
            "c2c_budget_allocation": "even_by_receiver_layer",
            "per_layer_budget": dict(self.per_layer_budget),
            "per_layer_stream_budget": {
                int(receiver_layer): dict(stream_budget)
                for receiver_layer, stream_budget in self.per_layer_stream_budget.items()
            },
            "per_layer_selected_count": dict(self.per_layer_budget),
            "total_selected_kv_pairs": total_selected,
            "total_selected_vectors": total_selected * 2 if total_selected is not None else None,
            "actual_estimated_comm_bytes_bf16": actual_estimated_comm_bytes,
            "max_estimated_comm_bytes_bf16": actual_estimated_comm_bytes,
        }

    def _estimate_budget_comm_bytes(self) -> int | None:
        if self.c2c_total_kv_pairs < 0:
            return None
        total_bytes = 0
        for receiver_layer, stream_budget in self.per_layer_stream_budget.items():
            for sender_layer, budget in stream_budget.items():
                spec = self.layer_stream_specs[int(receiver_layer)][int(sender_layer)]
                total_bytes += int(budget) * (
                    int(spec["sender_key_dim"]) + int(spec["sender_value_dim"])
                ) * 2
        return total_bytes

    def _estimate_comm_bytes_for_total_pairs(self, total_pairs: int) -> int:
        _per_layer_budget, per_layer_stream_budget = allocate_stream_budgets(
            total_budget=int(total_pairs),
            receiver_layer_indices=self.receiver_layer_indices,
            layer_map=self.layer_map,
        )
        total_bytes = 0
        for receiver_layer, stream_budget in per_layer_stream_budget.items():
            for sender_layer, budget in stream_budget.items():
                spec = self.layer_stream_specs[int(receiver_layer)][int(sender_layer)]
                total_bytes += int(budget) * (
                    int(spec["sender_key_dim"]) + int(spec["sender_value_dim"])
                ) * 2
        return total_bytes

    def _max_total_pairs_for_target_bytes(self, target_bytes: int) -> int:
        if target_bytes <= 0:
            return -1
        min_pair_bytes = min(
            (
                int(spec["sender_key_dim"]) + int(spec["sender_value_dim"])
            )
            * 2
            for stream_specs in self.layer_stream_specs.values()
            for spec in stream_specs.values()
        )
        if min_pair_bytes <= 0:
            raise RuntimeError("Failed to resolve positive C2C bytes per KV pair.")
        low = 0
        high = max(1, int(target_bytes) // min_pair_bytes + len(self.receiver_layer_indices) + 1)
        while self._estimate_comm_bytes_for_total_pairs(high) <= target_bytes:
            high *= 2
        while low + 1 < high:
            mid = (low + high) // 2
            if self._estimate_comm_bytes_for_total_pairs(mid) <= target_bytes:
                low = mid
            else:
                high = mid
        return low

    def _select_budgeted_positions(
        self,
        available_positions: list[int],
        budget: int,
    ) -> list[int]:
        if budget < 0 or len(available_positions) <= budget:
            return list(available_positions)
        if budget <= 0:
            return []
        if self.c2c_token_selection_strategy == "first":
            return list(available_positions[:budget])
        if budget == 1:
            return [available_positions[len(available_positions) // 2]]

        selected_indices = [
            round(index * (len(available_positions) - 1) / (budget - 1))
            for index in range(budget)
        ]
        selected_positions = []
        seen = set()
        for index in selected_indices:
            position = available_positions[int(index)]
            if position in seen:
                continue
            selected_positions.append(position)
            seen.add(position)
        if len(selected_positions) < budget:
            for position in available_positions:
                if position in seen:
                    continue
                selected_positions.append(position)
                seen.add(position)
                if len(selected_positions) >= budget:
                    break
        return sorted(selected_positions)

    def build_alignments(self, samples: list[QASample]) -> list[TokenAlignment]:
        alignments = [
            build_factprefix_alignment(
                sender_tokenizer=self.loaded_sender_model.tokenizer,
                receiver_tokenizer=self.loaded_receiver_model.tokenizer,
                fact_text=sample_fact_text(sample),
                receiver_text=build_c2c_receiver_prompt(sample),
                include_receiver_text_in_sender=self.sender_sees_receiver_text,
                add_special_tokens=True,
            )
            for sample in samples
        ]
        self._last_alignment_debug = [
            {
                "sample_id": sample.id,
                "sender_token_length": alignment.debug.sender_token_length,
                "receiver_token_length": alignment.debug.receiver_token_length,
                "aligned_sender_kv_length": alignment.debug.aligned_sender_kv_length,
                "mapping_coverage": alignment.debug.coverage,
                "warnings": alignment.debug.warnings[:5],
                "examples": alignment.debug.examples,
            }
            for sample, alignment in zip(samples, alignments)
        ]
        return alignments

    def _capture_sender_projected_kv(
        self,
        alignments: list[TokenAlignment],
    ) -> dict[int, dict[str, torch.Tensor]]:
        captures: dict[int, dict[str, torch.Tensor]] = {
            layer: {} for layer in self.sender_layer_indices
        }
        handles = []
        for layer_index, attention in self.sender_attentions.items():
            def make_hook(kind: str, layer: int):
                def hook(_module: Any, _inputs: Any, output: torch.Tensor) -> torch.Tensor:
                    captures[layer][kind] = output.detach()
                    return output
                return hook

            handles.append(attention.k_proj.register_forward_hook(make_hook("key", layer_index)))
            handles.append(attention.v_proj.register_forward_hook(make_hook("value", layer_index)))

        sender_texts = [alignment.sender_text for alignment in alignments]
        with temporary_padding_side(self.loaded_sender_model.tokenizer, "right"):
            encoded = self.loaded_sender_model.tokenizer(
                sender_texts,
                return_tensors="pt",
                padding=True,
                truncation=False,
                add_special_tokens=True,
            )
        max_length = int(encoded["input_ids"].shape[1])
        if max_length > self.max_seq_len:
            for handle in handles:
                handle.remove()
            raise RuntimeError(
                "C2C sender input exceeds max_seq_len. "
                f"length={max_length}, max_seq_len={self.max_seq_len}"
            )
        encoded = {
            key: value.to(self.loaded_sender_model.device)
            for key, value in encoded.items()
        }
        try:
            with torch.no_grad():
                self.loaded_sender_model.model(
                    **encoded,
                    use_cache=False,
                    return_dict=True,
                )
        finally:
            for handle in handles:
                handle.remove()

        missing = [
            (layer, kind)
            for layer in self.sender_layer_indices
            for kind in ("key", "value")
            if kind not in captures[layer]
        ]
        if missing:
            raise RuntimeError(f"Sender K/V projection hooks were not called: {missing}")
        return captures

    def _build_receiver_contexts(
        self,
        *,
        alignments: list[TokenAlignment],
        sender_captures: dict[int, dict[str, torch.Tensor]],
        row_sample_indices: list[int],
        prompt_token_lengths: list[int],
        receiver_seq_len: int,
    ) -> dict[int, C2CFusionContext]:
        contexts: dict[int, C2CFusionContext] = {}
        for receiver_layer, sender_layers in self.layer_map.items():
            first_sender_layer = sender_layers[0]
            sender_key_batch = sender_captures[first_sender_layer]["key"]
            sender_value_batch = sender_captures[first_sender_layer]["value"]
            rows_key = []
            rows_value = []
            rows_mask = []
            selected_count_by_sample: dict[int, int] = {}
            available_count_by_sample: dict[int, int] = {}
            selected_count_by_sender_layer: dict[int, dict[int, int]] = {
                int(sender_layer): {} for sender_layer in sender_layers
            }
            available_count_by_sender_layer: dict[int, dict[int, int]] = {
                int(sender_layer): {} for sender_layer in sender_layers
            }
            estimated_comm_bytes_by_sample: dict[int, int] = {}
            sender_key_dim = int(sender_key_batch.shape[-1])
            sender_value_dim = int(sender_value_batch.shape[-1])
            stream_budget = self.per_layer_stream_budget.get(
                receiver_layer,
                {int(sender_layer): -1 for sender_layer in sender_layers},
            )
            for row_index, sample_index in enumerate(row_sample_indices):
                key_accum = sender_key_batch.new_zeros((receiver_seq_len, sender_key_dim))
                value_accum = sender_value_batch.new_zeros((receiver_seq_len, sender_value_dim))
                contribution_count = torch.zeros(
                    (receiver_seq_len,),
                    device=sender_key_batch.device,
                    dtype=sender_key_batch.dtype,
                )
                total_selected = 0
                total_available = 0
                total_comm_bytes = 0
                prompt_len = min(int(prompt_token_lengths[row_index]), receiver_seq_len)
                alignment = alignments[sample_index]
                for sender_layer in sender_layers:
                    stream_key_batch = sender_captures[int(sender_layer)]["key"]
                    stream_value_batch = sender_captures[int(sender_layer)]["value"]
                    if int(stream_key_batch.shape[-1]) != sender_key_dim:
                        raise RuntimeError("Mapped sender key streams must share the same final dimension.")
                    if int(stream_value_batch.shape[-1]) != sender_value_dim:
                        raise RuntimeError("Mapped sender value streams must share the same final dimension.")
                    available_positions = []
                    for receiver_token_index in range(min(prompt_len, len(alignment.receiver_to_sender))):
                        sender_token_index = int(alignment.receiver_to_sender[receiver_token_index])
                        if sender_token_index < 0:
                            continue
                        if sender_token_index >= stream_key_batch.shape[1]:
                            continue
                        available_positions.append(receiver_token_index)
                    selected_positions = self._select_budgeted_positions(
                        available_positions,
                        int(stream_budget.get(int(sender_layer), -1)),
                    )
                    available_count_by_sender_layer[int(sender_layer)][int(sample_index)] = len(
                        available_positions
                    )
                    selected_count_by_sender_layer[int(sender_layer)][int(sample_index)] = len(
                        selected_positions
                    )
                    total_available += len(available_positions)
                    total_selected += len(selected_positions)
                    total_comm_bytes += len(selected_positions) * (
                        int(stream_key_batch.shape[-1]) + int(stream_value_batch.shape[-1])
                    ) * 2
                    for receiver_token_index in selected_positions:
                        sender_token_index = int(alignment.receiver_to_sender[receiver_token_index])
                        key_accum[receiver_token_index] += stream_key_batch[
                            sample_index, sender_token_index
                        ]
                        value_accum[receiver_token_index] += stream_value_batch[
                            sample_index, sender_token_index
                        ]
                        contribution_count[receiver_token_index] += 1
                mask_row = contribution_count > 0
                denom = contribution_count.clamp_min(1).unsqueeze(-1)
                key_row = key_accum / denom
                value_row = value_accum / denom
                available_count_by_sample[int(sample_index)] = total_available
                selected_count_by_sample[int(sample_index)] = total_selected
                estimated_comm_bytes_by_sample[int(sample_index)] = total_comm_bytes
                rows_key.append(key_row)
                rows_value.append(value_row)
                rows_mask.append(mask_row)
            contexts[receiver_layer] = C2CFusionContext(
                key=torch.stack(rows_key, dim=0),
                value=torch.stack(rows_value, dim=0),
                mask=torch.stack(rows_mask, dim=0),
                selected_count_by_sample=selected_count_by_sample,
                available_count_by_sample=available_count_by_sample,
                selected_count_by_sender_layer=selected_count_by_sender_layer,
                available_count_by_sender_layer=available_count_by_sender_layer,
                estimated_comm_bytes_by_sample=estimated_comm_bytes_by_sample,
                sender_layers=[int(sender_layer) for sender_layer in sender_layers],
                stream_budget=dict(stream_budget),
            )
        return contexts

    def _apply_packet_ablation(self, contexts: dict[int, C2CFusionContext]) -> None:
        if self.packet_ablation_mode == "normal":
            return
        seed = self.packet_ablation_seed + self._ablation_call_index
        self._ablation_call_index += 1
        for context in contexts.values():
            if self.packet_ablation_mode == "zero":
                context.key.zero_()
                context.value.zero_()
                continue
            generator = torch.Generator(device=context.key.device)
            generator.manual_seed(seed)
            mask = context.mask.unsqueeze(-1).to(dtype=context.key.dtype)
            context.key.copy_(
                torch.randn(
                    context.key.shape,
                    generator=generator,
                    device=context.key.device,
                    dtype=context.key.dtype,
                )
                * self.random_packet_scale
                * mask
            )
            context.value.copy_(
                torch.randn(
                    context.value.shape,
                    generator=generator,
                    device=context.value.device,
                    dtype=context.value.dtype,
                )
                * self.random_packet_scale
                * mask.to(dtype=context.value.dtype)
            )

    def _register_receiver_projection_hooks(
        self,
        contexts: dict[int, C2CFusionContext],
    ) -> list[Any]:
        handles = []
        self._last_hook_metrics = {}
        for receiver_layer, attention in self.receiver_attentions.items():
            context = contexts[receiver_layer]

            def key_hook(
                _module: Any,
                _inputs: Any,
                output: torch.Tensor,
                *,
                layer: int = receiver_layer,
                ctx: C2CFusionContext = context,
            ) -> torch.Tensor:
                fused, metrics = self.c2c_fuser.fuse_key_layer(
                    layer,
                    receiver_key=output,
                    sender_key=ctx.key.to(device=output.device),
                    sender_mask=ctx.mask.to(device=output.device),
                    disable_fusion=self.disable_fusion,
                    force_gate=self.force_gate,
                )
                self._last_hook_metrics.setdefault(layer, {}).update(metrics)
                return fused

            def value_hook(
                _module: Any,
                _inputs: Any,
                output: torch.Tensor,
                *,
                layer: int = receiver_layer,
                ctx: C2CFusionContext = context,
            ) -> torch.Tensor:
                fused, metrics = self.c2c_fuser.fuse_value_layer(
                    layer,
                    receiver_value=output,
                    sender_value=ctx.value.to(device=output.device),
                    sender_mask=ctx.mask.to(device=output.device),
                    disable_fusion=self.disable_fusion,
                    force_gate=self.force_gate,
                )
                self._last_hook_metrics.setdefault(layer, {}).update(metrics)
                return fused

            handles.append(attention.k_proj.register_forward_hook(key_hook))
            handles.append(attention.v_proj.register_forward_hook(value_hook))
        return handles

    def _encode_texts(
        self,
        *,
        texts: list[str],
        length_texts: list[str],
        padding_side: str = "right",
    ) -> tuple[dict[str, torch.Tensor], list[int]]:
        prompt_lengths = [
            len(self.loaded_receiver_model.tokenizer(text, add_special_tokens=True)["input_ids"])
            for text in length_texts
        ]
        with temporary_padding_side(self.loaded_receiver_model.tokenizer, padding_side):
            encoded = self.loaded_receiver_model.tokenizer(
                texts,
                return_tensors="pt",
                padding=True,
                truncation=False,
                add_special_tokens=True,
            )
        max_length = int(encoded["input_ids"].shape[1])
        if max_length > self.max_seq_len:
            raise RuntimeError(
                "C2C receiver input exceeds max_seq_len. "
                f"length={max_length}, max_seq_len={self.max_seq_len}"
            )
        encoded = {
            key: value.to(self.loaded_receiver_model.device)
            for key, value in encoded.items()
        }
        return encoded, prompt_lengths

    def compute_option_scores(
        self,
        samples: list[QASample],
        *,
        option_labels: list[str] | None = None,
    ) -> C2COptionOutput:
        labels = option_labels or OPTION_LABELS
        alignments = self.build_alignments(samples)
        sender_captures = self._capture_sender_projected_kv(alignments)
        prompt_texts = [build_c2c_receiver_prompt(sample) for sample in samples]
        repeated_prompts: list[str] = []
        full_texts: list[str] = []
        row_sample_indices: list[int] = []
        for sample_index, prompt in enumerate(prompt_texts):
            for label in labels:
                repeated_prompts.append(prompt)
                full_texts.append(f"{prompt}{label}")
                row_sample_indices.append(sample_index)

        encoded, prompt_token_lengths = self._encode_texts(
            texts=full_texts,
            length_texts=repeated_prompts,
            padding_side="right",
        )
        contexts = self._build_receiver_contexts(
            alignments=alignments,
            sender_captures=sender_captures,
            row_sample_indices=row_sample_indices,
            prompt_token_lengths=prompt_token_lengths,
            receiver_seq_len=int(encoded["input_ids"].shape[1]),
        )
        self._apply_packet_ablation(contexts)
        handles = self._register_receiver_projection_hooks(contexts)
        try:
            outputs = self.loaded_receiver_model.model(
                **encoded,
                use_cache=False,
                return_dict=True,
            )
        finally:
            for handle in handles:
                handle.remove()

        log_probs = F.log_softmax(outputs.logits[:, :-1, :].float(), dim=-1)
        target_ids = encoded["input_ids"][:, 1:]
        attention = encoded["attention_mask"][:, 1:]
        option_scores = []
        for row_index, prompt_length in enumerate(prompt_token_lengths):
            token_count = int(attention[row_index].sum().item()) + 1
            start = max(int(prompt_length) - 1, 0)
            end = token_count - 1
            if end <= start:
                option_scores.append(
                    torch.zeros((), device=log_probs.device, dtype=log_probs.dtype)
                )
                continue
            selected = log_probs[row_index, start:end, :].gather(
                dim=-1,
                index=target_ids[row_index, start:end].unsqueeze(-1),
            )
            option_scores.append(selected.squeeze(-1).sum())
        scores = torch.stack(option_scores).view(len(samples), len(labels))
        metrics = self._collect_metrics(contexts)
        return C2COptionOutput(
            option_scores=scores,
            prompt_token_lengths=prompt_token_lengths,
            metrics=metrics,
        )

    def forward_option_ce(self, samples: list[QASample]) -> C2CLossOutput:
        output = self.compute_option_scores(samples)
        gold_indices = []
        for sample in samples:
            answer = sample.answer.strip().upper()
            if answer not in OPTION_LABELS:
                raise ValueError(f"Unsupported OpenBookQA answer label: {sample.answer!r}")
            gold_indices.append(OPTION_LABELS.index(answer))
        gold_tensor = torch.tensor(
            gold_indices,
            device=output.option_scores.device,
            dtype=torch.long,
        )
        loss = F.cross_entropy(output.option_scores, gold_tensor)
        metrics = dict(output.metrics)
        metrics["loss"] = float(loss.detach().cpu().item())
        return C2CLossOutput(
            loss=loss,
            option_scores=output.option_scores,
            metrics=metrics,
        )

    def _collect_metrics(self, contexts: dict[int, C2CFusionContext]) -> dict[str, Any]:
        metrics: dict[str, Any] = {
            "alignment_debug": self._last_alignment_debug,
            "alignment_coverage_mean": 0.0,
            "gate_by_layer": {},
        }
        coverages = [
            float(item.get("mapping_coverage", 0.0))
            for item in self._last_alignment_debug
        ]
        if coverages:
            metrics["alignment_coverage_mean"] = float(sum(coverages) / len(coverages))
        for receiver_layer, layer_metrics in self._last_hook_metrics.items():
            layer_payload: dict[str, float] = {}
            for key, value in layer_metrics.items():
                layer_payload[key] = float(value.detach().cpu().item())
            metrics["gate_by_layer"][receiver_layer] = layer_payload
        for receiver_layer, context in contexts.items():
            valid = float(context.mask.float().mean().detach().cpu().item())
            metrics.setdefault("context_valid_ratio_by_layer", {})[receiver_layer] = valid
        per_layer_selected_count: dict[int, float] = {}
        per_layer_available_count: dict[int, float] = {}
        per_layer_stream_selected_count: dict[int, dict[int, float]] = {}
        per_layer_stream_available_count: dict[int, dict[int, float]] = {}
        total_selected_kv_pairs = 0.0
        total_available_kv_pairs = 0.0
        estimated_comm_bytes_bf16 = 0.0
        for receiver_layer, context in contexts.items():
            selected_counts = list(context.selected_count_by_sample.values())
            available_counts = list(context.available_count_by_sample.values())
            selected_mean = (
                float(sum(selected_counts) / len(selected_counts))
                if selected_counts
                else 0.0
            )
            available_mean = (
                float(sum(available_counts) / len(available_counts))
                if available_counts
                else 0.0
            )
            per_layer_selected_count[receiver_layer] = selected_mean
            per_layer_available_count[receiver_layer] = available_mean
            total_selected_kv_pairs += selected_mean
            total_available_kv_pairs += available_mean
            comm_values = list(context.estimated_comm_bytes_by_sample.values())
            estimated_comm_bytes_bf16 += (
                float(sum(comm_values) / len(comm_values))
                if comm_values
                else 0.0
            )
            stream_selected: dict[int, float] = {}
            stream_available: dict[int, float] = {}
            for sender_layer, sample_counts in context.selected_count_by_sender_layer.items():
                values = list(sample_counts.values())
                stream_selected[int(sender_layer)] = (
                    float(sum(values) / len(values)) if values else 0.0
                )
            for sender_layer, sample_counts in context.available_count_by_sender_layer.items():
                values = list(sample_counts.values())
                stream_available[int(sender_layer)] = (
                    float(sum(values) / len(values)) if values else 0.0
                )
            per_layer_stream_selected_count[int(receiver_layer)] = stream_selected
            per_layer_stream_available_count[int(receiver_layer)] = stream_available
        metrics["c2c_total_kv_pairs"] = self.c2c_total_kv_pairs
        metrics["c2c_target_comm_bytes_bf16"] = self.c2c_target_comm_bytes_bf16
        metrics["cpmb_slots"] = self.cpmb_slots
        metrics["cpmb_latent_dim"] = self.cpmb_latent_dim
        metrics["c2c_comm_ratio_to_cpmb"] = self.c2c_comm_ratio_to_cpmb
        metrics["c2c_token_selection_strategy"] = self.c2c_token_selection_strategy
        metrics["token_selection_strategy"] = self.c2c_token_selection_strategy
        metrics["c2c_budget_allocation"] = "even_by_receiver_layer"
        metrics["per_layer_budget"] = dict(self.per_layer_budget)
        metrics["per_layer_stream_budget"] = {
            int(receiver_layer): dict(stream_budget)
            for receiver_layer, stream_budget in self.per_layer_stream_budget.items()
        }
        metrics["per_layer_selected_count"] = per_layer_selected_count
        metrics["per_layer_available_count"] = per_layer_available_count
        metrics["per_layer_stream_selected_count"] = per_layer_stream_selected_count
        metrics["per_layer_stream_available_count"] = per_layer_stream_available_count
        metrics["total_selected_kv_pairs"] = total_selected_kv_pairs
        metrics["total_available_kv_pairs"] = total_available_kv_pairs
        metrics["total_selected_vectors"] = total_selected_kv_pairs * 2
        metrics["estimated_comm_bytes_bf16"] = estimated_comm_bytes_bf16
        metrics["actual_estimated_comm_bytes_bf16"] = estimated_comm_bytes_bf16
        return metrics

    def save_trainable_checkpoint(
        self,
        output_path: str | Path,
        *,
        optimizer: torch.optim.Optimizer | None = None,
        step: int = 0,
        epoch: int = 0,
        extra_state: dict[str, Any] | None = None,
    ) -> None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        checkpoint = {
            "method": "c2c_factprefix_slice_l4",
            "step": int(step),
            "epoch": int(epoch),
            "sender_model_name_or_path": self.sender_model_name_or_path,
            "receiver_model_name_or_path": self.receiver_model_name_or_path,
            "sender_layers": list(self.sender_layer_indices),
            "receiver_layers": list(self.receiver_layer_indices),
            "layer_map": dict(self.layer_map),
            "max_seq_len": self.max_seq_len,
            "sender_sees_receiver_text": self.sender_sees_receiver_text,
            "disable_fusion": self.disable_fusion,
            "force_gate": self.force_gate,
            "rope_align": self.rope_align,
            "fuser": self.c2c_fuser.fuser_type,
            "fuser_rank": self.fuser_rank,
            **self.get_budget_config(),
            "c2c_fuser": self.c2c_fuser.state_dict(),
            "parameter_summary": self.get_parameter_summary().__dict__,
        }
        if optimizer is not None:
            checkpoint["optimizer"] = optimizer.state_dict()
        if extra_state:
            checkpoint.update(extra_state)
        torch.save(checkpoint, path)

    def load_trainable_checkpoint(self, checkpoint_path: str | Path) -> dict[str, Any]:
        checkpoint = torch.load(checkpoint_path, map_location=self.loaded_receiver_model.device)
        checkpoint_rank = int(checkpoint.get("fuser_rank", -1) or -1)
        if checkpoint_rank != self.fuser_rank:
            raise ValueError(
                "C2C fuser_rank mismatch while loading checkpoint. "
                f"checkpoint_fuser_rank={checkpoint_rank}, model_fuser_rank={self.fuser_rank}. "
                "Instantiate C2CFactPrefixModel with the rank saved in the checkpoint."
            )
        self.c2c_fuser.load_state_dict(checkpoint["c2c_fuser"])
        return checkpoint

    def write_config_json(self, output_path: str | Path) -> None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "method": "c2c_factprefix_slice_l4",
            "sender_model_name_or_path": self.sender_model_name_or_path,
            "receiver_model_name_or_path": self.receiver_model_name_or_path,
            "sender_layers": list(self.sender_layer_indices),
            "receiver_layers": list(self.receiver_layer_indices),
            "layer_map": dict(self.layer_map),
            "max_seq_len": self.max_seq_len,
            "sender_sees_receiver_text": self.sender_sees_receiver_text,
            "fuser": self.c2c_fuser.fuser_type,
            "fuser_rank": self.fuser_rank,
            **self.get_budget_config(),
            "parameter_summary": self.get_parameter_summary().__dict__,
        }
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
