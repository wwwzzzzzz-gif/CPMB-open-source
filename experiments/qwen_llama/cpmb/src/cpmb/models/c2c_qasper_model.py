from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from cpmb.data.sample_formats import QASample
from cpmb.data.c2c_qasper_prompts import (
    PROMPT_STYLE_RECEIVER_FULL_CONTEXT,
    PROMPT_STYLE_RECEIVER_QUESTION_ONLY,
    PROMPT_STYLE_SENDER_CONTEXT_QUESTION,
    QasperC2CPrompt,
    RECEIVER_CONTEXT_MODES,
    compose_qasper_c2c_prompt,
    normalize_receiver_context_mode,
)
from cpmb.data.c2c_question_kv_cache import (
    C2CQuestionKVCacheReader,
    build_cached_sender_alignment,
    hash_text,
    stable_sample_key,
)
from cpmb.eval.model_wrappers import load_causal_lm, load_tokenizer, temporary_padding_side
from cpmb.modules.c2c_fuser import C2CFuser
from cpmb.modules.c2c_token_alignment import TokenAlignment, build_span_alignment
from cpmb.modules.packet_reader import (
    resolve_layer_index,
    resolve_receiver_num_layers_and_blocks,
)


DEFAULT_C2C_SENDER_LAYERS = [12, 16, 20, 24]
DEFAULT_C2C_RECEIVER_LAYERS = [10, 18, 26]


@dataclass(frozen=True)
class QasperC2CPreparedSample:
    sample: QASample
    sender_prompt: QasperC2CPrompt
    receiver_prompt: QasperC2CPrompt
    receiver_text: str
    answer: str


@dataclass(frozen=True)
class QasperC2CGenerationOutput:
    predictions: list[str]
    prompt_token_lengths: list[int]
    metrics: dict[str, Any]


@dataclass(frozen=True)
class QasperC2CLossOutput:
    loss: torch.Tensor
    metrics: dict[str, Any]


def build_supervised_answer(answer: str, eos_token: str | None) -> str:
    if not eos_token:
        raise ValueError("C2C receiver tokenizer must define eos_token for CE training.")
    return f"{answer.strip()}{eos_token}"


@dataclass(frozen=True)
class QasperC2CParameterSummary:
    sender_frozen_parameters: int
    receiver_frozen_parameters: int
    c2c_trainable_parameters: int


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


def parse_layer_indices(raw_value: str | list[int] | tuple[int, ...]) -> list[int]:
    if isinstance(raw_value, str):
        values = [int(item.strip()) for item in raw_value.split(",") if item.strip()]
    else:
        values = [int(item) for item in raw_value]
    if not values:
        raise ValueError("Layer index list must not be empty.")
    return values


def freeze_module(module: nn.Module) -> None:
    for parameter in module.parameters():
        parameter.requires_grad = False


def count_parameters(parameters: list[nn.Parameter]) -> int:
    return sum(parameter.numel() for parameter in parameters)


def count_trainable_parameters(parameters: list[nn.Parameter]) -> int:
    return sum(parameter.numel() for parameter in parameters if parameter.requires_grad)


_compose_qasper_c2c_prompt = compose_qasper_c2c_prompt


def build_qasper_c2c_prompt(sample: QASample) -> QasperC2CPrompt:
    return _compose_qasper_c2c_prompt(
        context=sample.context.strip(),
        question=sample.question.strip(),
        prompt_style=PROMPT_STYLE_SENDER_CONTEXT_QUESTION,
    )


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


def resolve_num_key_value_heads(attention: Any, projection_dim: int) -> int:
    for owner in (attention, getattr(attention, "config", None)):
        if owner is None:
            continue
        value = getattr(owner, "num_key_value_heads", None)
        if isinstance(value, int) and value > 0 and projection_dim % value == 0:
            return value
    head_dim = getattr(attention, "head_dim", None)
    if isinstance(head_dim, int) and head_dim > 0 and projection_dim % head_dim == 0:
        return projection_dim // head_dim
    raise RuntimeError("Failed to resolve receiver KV head count.")


def build_receiver_to_sender_layer_map(
    *,
    sender_layer_indices: list[int],
    receiver_layer_indices: list[int],
    strategy: str = "legacy_even",
) -> dict[int, list[int]]:
    if not sender_layer_indices:
        raise ValueError("sender_layer_indices must not be empty.")
    if not receiver_layer_indices:
        raise ValueError("receiver_layer_indices must not be empty.")
    if strategy not in {"legacy_even", "last_aligned"}:
        raise ValueError("layer mapping strategy must be legacy_even or last_aligned.")
    if strategy == "last_aligned":
        pair_count = min(len(sender_layer_indices), len(receiver_layer_indices))
        sender_tail = sender_layer_indices[-pair_count:]
        receiver_tail = receiver_layer_indices[-pair_count:]
        return {
            int(receiver_layer): [int(sender_layer)]
            for receiver_layer, sender_layer in zip(receiver_tail, sender_tail)
        }
    if len(sender_layer_indices) == len(receiver_layer_indices):
        return {
            int(receiver_layer): [int(sender_layer)]
            for receiver_layer, sender_layer in zip(
                receiver_layer_indices,
                sender_layer_indices,
            )
        }
    if len(sender_layer_indices) > len(receiver_layer_indices):
        base, remainder = divmod(len(sender_layer_indices), len(receiver_layer_indices))
        layer_map: dict[int, list[int]] = {}
        cursor = 0
        for index, receiver_layer in enumerate(receiver_layer_indices):
            stream_count = base + (1 if index < remainder else 0)
            layer_map[int(receiver_layer)] = [
                int(layer)
                for layer in sender_layer_indices[cursor : cursor + stream_count]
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


def allocate_total_budget(total_budget: int, layer_indices: list[int]) -> dict[int, int]:
    if total_budget <= 0 or not layer_indices:
        return {int(layer): 0 for layer in layer_indices}
    base, remainder = divmod(int(total_budget), len(layer_indices))
    return {
        int(layer): base + (1 if index < remainder else 0)
        for index, layer in enumerate(layer_indices)
    }


def allocate_stream_budgets(
    *,
    total_budget: int,
    receiver_layer_indices: list[int],
    layer_map: dict[int, list[int]],
) -> tuple[dict[int, int], dict[int, dict[int, int]]]:
    if int(total_budget) < 0:
        return (
            {},
            {
                int(receiver_layer): {
                    int(sender_layer): -1
                    for sender_layer in layer_map[int(receiver_layer)]
                }
                for receiver_layer in receiver_layer_indices
            },
        )
    per_layer_budget = allocate_total_budget(total_budget, receiver_layer_indices)
    per_layer_stream_budget: dict[int, dict[int, int]] = {}
    for receiver_layer in receiver_layer_indices:
        layer_budget = per_layer_budget.get(int(receiver_layer), 0)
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


class QasperC2CModel(nn.Module):
    """
    Qasper C2C baseline.

    The sender always uses a context-first Qasper prompt. The receiver can use
    either the legacy full-context prompt or a clean question-only prompt. Only
    receiver tokens in the question segment are aligned to sender K/V and fused.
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
        max_sender_input_length: int = 16384,
        max_receiver_input_length: int = 16384,
        disable_fusion: bool = False,
        force_gate: float | None = None,
        fuser_rank: int | None = 64,
        fuser_type: str = "legacy_low_rank",
        projector_hidden_dim: int = 256,
        projector_intermediate_dim: int = 256,
        projector_dropout: float = 0.1,
        layer_mapping_strategy: str = "legacy_even",
        gate_initial_temperature: float = 1.0,
        gate_final_temperature: float = 0.05,
        gate_anneal_steps: int = 2000,
        c2c_total_kv_pairs: int | None = None,
        c2c_target_comm_bytes_bf16: int | None = None,
        c2c_comm_ratio_to_cpmb: float | None = None,
        cpmb_slots: int = 32,
        cpmb_latent_dim: int = 256,
        c2c_token_selection_strategy: str = "uniform_stride",
        normalize_kv: bool = False,
        receiver_context_mode: str = "full_context",
        sender_kv_cache_dir: str | Path | None = None,
        sender_cache_split: str | None = None,
        torch_dtype_name: str | None = None,
    ) -> None:
        super().__init__()
        self.sender_model_name_or_path = sender_model_name_or_path
        self.receiver_model_name_or_path = receiver_model_name_or_path
        self.max_sender_input_length = int(max_sender_input_length)
        self.max_receiver_input_length = int(max_receiver_input_length)
        self.disable_fusion = bool(disable_fusion)
        self.receiver_context_mode = normalize_receiver_context_mode(receiver_context_mode)
        self.receiver_saw_context = self.receiver_context_mode == "full_context"
        self.sender_saw_context = True
        self.prompt_order = (
            "context_then_question"
            if self.receiver_context_mode == "full_context"
            else "sender_context_then_question_receiver_question_only"
        )
        self.prompt_style = (
            PROMPT_STYLE_RECEIVER_FULL_CONTEXT
            if self.receiver_context_mode == "full_context"
            else PROMPT_STYLE_RECEIVER_QUESTION_ONLY
        )
        self.mapped_kv_segment = "question"
        self.clean_communication_only = self.receiver_context_mode == "question_only"
        self.force_gate = force_gate
        self.fuser_rank = int(fuser_rank) if fuser_rank is not None and int(fuser_rank) > 0 else -1
        self.fuser_type = str(fuser_type)
        self.projector_hidden_dim = int(projector_hidden_dim)
        self.projector_intermediate_dim = int(projector_intermediate_dim)
        self.projector_dropout = float(projector_dropout)
        self.layer_mapping_strategy = str(layer_mapping_strategy)
        self.gate_initial_temperature = float(gate_initial_temperature)
        self.gate_final_temperature = float(gate_final_temperature)
        self.gate_anneal_steps = int(gate_anneal_steps)
        self.cpmb_slots = int(cpmb_slots)
        self.cpmb_latent_dim = int(cpmb_latent_dim)
        self.c2c_comm_ratio_to_cpmb = (
            float(c2c_comm_ratio_to_cpmb)
            if c2c_comm_ratio_to_cpmb is not None and float(c2c_comm_ratio_to_cpmb) > 0
            else -1.0
        )
        explicit_target_comm_bytes = (
            int(c2c_target_comm_bytes_bf16)
            if c2c_target_comm_bytes_bf16 is not None
            and int(c2c_target_comm_bytes_bf16) > 0
            else -1
        )
        if explicit_target_comm_bytes > 0:
            self.c2c_target_comm_bytes_bf16 = explicit_target_comm_bytes
        elif self.c2c_comm_ratio_to_cpmb > 0:
            self.c2c_target_comm_bytes_bf16 = int(
                self.c2c_comm_ratio_to_cpmb * self.cpmb_slots * self.cpmb_latent_dim * 2
            )
        else:
            self.c2c_target_comm_bytes_bf16 = -1
        self.c2c_token_selection_strategy = c2c_token_selection_strategy
        self.normalize_kv = bool(normalize_kv)
        if self.c2c_token_selection_strategy not in {"uniform_stride", "first"}:
            raise ValueError(
                "c2c_token_selection_strategy must be one of: uniform_stride, first"
            )
        self.sender_kv_cache_dir = (
            str(Path(sender_kv_cache_dir).expanduser().resolve())
            if sender_kv_cache_dir is not None
            else None
        )
        self.sender_cache_split = sender_cache_split
        self.sender_model_loaded = self.sender_kv_cache_dir is None
        self.sender_cache = (
            C2CQuestionKVCacheReader(self.sender_kv_cache_dir)
            if self.sender_kv_cache_dir is not None
            else None
        )

        if self.sender_cache is None:
            self.loaded_sender_model = load_causal_lm(
                sender_model_name_or_path,
                device=device,
                torch_dtype_name=torch_dtype_name,
            )
            self.sender_tokenizer = self.loaded_sender_model.tokenizer
        else:
            self.loaded_sender_model = None
            self.sender_tokenizer = load_tokenizer(sender_model_name_or_path)
        self.loaded_receiver_model = load_causal_lm(
            receiver_model_name_or_path,
            device=device,
            torch_dtype_name=torch_dtype_name,
        )
        if self.loaded_sender_model is not None:
            freeze_module(self.loaded_sender_model.model)
        freeze_module(self.loaded_receiver_model.model)
        if self.loaded_sender_model is not None:
            self.loaded_sender_model.model.eval()
        self.loaded_receiver_model.model.eval()

        receiver_blocks, _ = resolve_receiver_num_layers_and_blocks(
            self.loaded_receiver_model.model
        )
        if self.loaded_sender_model is not None:
            sender_blocks, _ = resolve_receiver_num_layers_and_blocks(
                self.loaded_sender_model.model
            )
            self.sender_layer_indices = [
                resolve_layer_index(layer, len(sender_blocks))
                for layer in (sender_layer_indices or DEFAULT_C2C_SENDER_LAYERS)
            ]
        else:
            self.sender_layer_indices = [
                int(layer) for layer in (sender_layer_indices or DEFAULT_C2C_SENDER_LAYERS)
            ]
            assert self.sender_cache is not None
            self.sender_cache.validate_config(
                split=sender_cache_split,
                sender_layers=self.sender_layer_indices,
                max_sender_input_length=self.max_sender_input_length,
            )
        self.receiver_layer_indices = [
            resolve_layer_index(layer, len(receiver_blocks))
            for layer in (receiver_layer_indices or DEFAULT_C2C_RECEIVER_LAYERS)
        ]
        self.layer_map = build_receiver_to_sender_layer_map(
            sender_layer_indices=self.sender_layer_indices,
            receiver_layer_indices=self.receiver_layer_indices,
            strategy=self.layer_mapping_strategy,
        )
        if self.loaded_sender_model is not None:
            self.sender_attentions = {
                layer: resolve_attention_module(sender_blocks[layer])
                for layer in self.sender_layer_indices
            }
        else:
            self.sender_attentions = {}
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
                if self.loaded_sender_model is not None:
                    sender_attention = self.sender_attentions[sender_layer]
                    stream_specs[int(sender_layer)] = {
                        "sender_key_dim": projection_output_dim(sender_attention.k_proj),
                        "sender_value_dim": projection_output_dim(sender_attention.v_proj),
                    }
                else:
                    assert self.sender_cache is not None
                    dims = self.sender_cache.manifest.get("sender_layer_dims", {}).get(
                        str(int(sender_layer))
                    )
                    if not dims:
                        raise ValueError(
                            "C2C sender KV cache missing layer dims for "
                            f"sender_layer={sender_layer}"
                        )
                    stream_specs[int(sender_layer)] = {
                        "sender_key_dim": int(dims["sender_key_dim"]),
                        "sender_value_dim": int(dims["sender_value_dim"]),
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
            layer_specs[int(receiver_layer)] = {
                "sender_key_dim": first_stream["sender_key_dim"],
                "sender_value_dim": first_stream["sender_value_dim"],
                "receiver_key_dim": projection_output_dim(receiver_attention.k_proj),
                "receiver_value_dim": projection_output_dim(receiver_attention.v_proj),
                "receiver_num_key_value_heads": resolve_num_key_value_heads(
                    receiver_attention,
                    projection_output_dim(receiver_attention.k_proj),
                ),
            }

        legacy_total_kv_pairs = (
            int(c2c_total_kv_pairs)
            if c2c_total_kv_pairs is not None and int(c2c_total_kv_pairs) > 0
            else -1
        )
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
        self.c2c_fuser = C2CFuser(
            layer_specs,
            gate_init=gate_init,
            fuser_rank=self.fuser_rank,
            normalize_kv=self.normalize_kv,
            fuser_type=self.fuser_type,
            projector_hidden_dim=self.projector_hidden_dim,
            projector_intermediate_dim=self.projector_intermediate_dim,
            projector_dropout=self.projector_dropout,
            gate_initial_temperature=self.gate_initial_temperature,
            gate_final_temperature=self.gate_final_temperature,
            gate_anneal_steps=self.gate_anneal_steps,
        )
        self.c2c_fuser.to(self.loaded_receiver_model.device)
        self._last_alignment_debug: list[dict[str, Any]] = []
        self._last_hook_metrics: dict[int, dict[str, torch.Tensor]] = {}
        self.receiver_gradient_checkpointing_enabled = False
        self.train_use_cache = False
        self.truncation_strategy = "preserve_question_answer_truncate_context_prefix"
        self._last_truncation_metrics: dict[str, Any] = {
            "num_truncated_examples": 0,
            "num_truncated_sender_examples": 0,
            "num_truncated_receiver_examples": 0,
            "max_observed_receiver_length_before_truncation": 0,
            "max_observed_sender_length_before_truncation": 0,
            "truncation_strategy": self.truncation_strategy,
        }
        self._cumulative_truncation_metrics: dict[str, Any] = {
            "num_truncated_examples": 0,
            "num_truncated_sender_examples": 0,
            "num_truncated_receiver_examples": 0,
            "max_observed_receiver_length_before_truncation": 0,
            "max_observed_sender_length_before_truncation": 0,
            "truncation_strategy": self.truncation_strategy,
        }

    @property
    def device(self) -> str:
        return self.loaded_receiver_model.device

    def trainable_parameters(self) -> list[nn.Parameter]:
        return self.c2c_fuser.trainable_parameters()

    def get_parameter_summary(self) -> QasperC2CParameterSummary:
        sender_params = (
            list(self.loaded_sender_model.model.parameters())
            if self.loaded_sender_model is not None
            else []
        )
        receiver_params = list(self.loaded_receiver_model.model.parameters())
        return QasperC2CParameterSummary(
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
            "cpmb_reference_bytes": self.cpmb_slots * self.cpmb_latent_dim * 2,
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
            "normalize_kv": self.normalize_kv,
            "fuser_type": self.fuser_type,
            "projector_hidden_dim": self.projector_hidden_dim,
            "projector_intermediate_dim": self.projector_intermediate_dim,
            "projector_dropout": self.projector_dropout,
            "layer_mapping_strategy": self.layer_mapping_strategy,
            "gate_initial_temperature": self.gate_initial_temperature,
            "gate_final_temperature": self.gate_final_temperature,
            "gate_anneal_steps": self.gate_anneal_steps,
        }

    def get_cumulative_truncation_summary(self) -> dict[str, Any]:
        return dict(self._cumulative_truncation_metrics)

    def get_prompt_config_summary(self) -> dict[str, Any]:
        return {
            "receiver_context_mode": self.receiver_context_mode,
            "receiver_saw_context": bool(self.receiver_saw_context),
            "sender_saw_context": bool(self.sender_saw_context),
            "mapped_kv_segment": self.mapped_kv_segment,
            "prompt_order": self.prompt_order,
            "prompt_style": self.prompt_style,
            "sender_prompt_style": PROMPT_STYLE_SENDER_CONTEXT_QUESTION,
            "receiver_prompt_style": self.prompt_style,
            "clean_communication_only": bool(self.clean_communication_only),
        }

    def get_sender_cache_summary(self) -> dict[str, Any]:
        if self.sender_cache is None:
            return {
                "use_sender_kv_cache": False,
                "sender_kv_cache_dir": None,
                "sender_model_loaded": True,
                "sender_kv_cache_manifest": None,
                "cache_prompt_compatible": False,
                "sender_cache_num_samples": 0,
                "sender_cache_format_version": None,
                "sender_cache_split": None,
                "sender_cache_max_sender_input_length": None,
                "sender_cache_sender_layers": None,
            }
        return {
            "use_sender_kv_cache": True,
            "sender_kv_cache_dir": self.sender_kv_cache_dir,
            "sender_model_loaded": False,
            "sender_kv_cache_manifest": dict(self.sender_cache.manifest),
            "cache_prompt_compatible": True,
            "sender_cache_num_samples": len(self.sender_cache),
            "sender_cache_format_version": self.sender_cache.manifest.get(
                "cache_format_version"
            ),
            "sender_cache_split": self.sender_cache.manifest.get("split"),
            "sender_cache_max_sender_input_length": self.sender_cache.manifest.get(
                "max_sender_input_length"
            ),
            "sender_cache_sender_layers": self.sender_cache.manifest.get(
                "sender_layers"
            ),
        }

    def enable_receiver_gradient_checkpointing(self) -> None:
        receiver = self.loaded_receiver_model.model
        if hasattr(receiver, "gradient_checkpointing_enable"):
            try:
                receiver.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
            except TypeError:
                receiver.gradient_checkpointing_enable()
        else:
            raise RuntimeError(
                "Receiver model does not support gradient_checkpointing_enable()."
            )
        if hasattr(receiver, "enable_input_require_grads"):
            receiver.enable_input_require_grads()
        config = getattr(receiver, "config", None)
        if config is not None and hasattr(config, "use_cache"):
            config.use_cache = False
        self.receiver_gradient_checkpointing_enabled = True
        self.train_use_cache = False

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

    @staticmethod
    def _token_length(tokenizer: Any, text: str) -> int:
        return len(
            tokenizer(
                text,
                add_special_tokens=True,
                truncation=False,
            )["input_ids"]
        )

    def _build_length_limited_prompt(
        self,
        *,
        sample: QASample,
        tokenizer: Any,
        max_length: int,
        answer: str,
        side_name: str,
        prompt_style: str,
    ) -> QasperC2CPrompt:
        original_context = sample.context.strip()
        question = sample.question.strip()
        if not question:
            raise ValueError(f"Qasper C2C requires a non-empty question: sample_id={sample.id}")
        prompt_context = (
            ""
            if prompt_style == PROMPT_STYLE_RECEIVER_QUESTION_ONLY
            else original_context
        )
        context_before = (
            0
            if prompt_style == PROMPT_STYLE_RECEIVER_QUESTION_ONLY
            else len(original_context)
        )

        def full_text_for_context(context: str) -> str:
            return (
                _compose_qasper_c2c_prompt(
                    context=context,
                    question=question,
                    prompt_style=prompt_style,
                    context_char_length_before_truncation=context_before,
                ).text
                + answer
            )

        full_text = full_text_for_context(prompt_context)
        before_length = self._token_length(tokenizer, full_text)
        if before_length <= int(max_length):
            prompt = _compose_qasper_c2c_prompt(
                context=prompt_context,
                question=question,
                prompt_style=prompt_style,
                token_length_before_truncation=before_length,
                token_length_after_truncation=before_length,
                context_char_length_before_truncation=context_before,
            )
            return prompt

        if prompt_style == PROMPT_STYLE_RECEIVER_QUESTION_ONLY:
            raise RuntimeError(
                "Qasper C2C receiver question/answer segment exceeds "
                "max_receiver_input_length in question_only mode. "
                f"sample_id={sample.id}, side={side_name}, "
                f"length={before_length}, max_length={max_length}"
            )

        minimal_text = full_text_for_context("")
        minimal_length = self._token_length(tokenizer, minimal_text)
        if minimal_length > int(max_length):
            answer_label = "answer" if answer else "no answer"
            raise RuntimeError(
                "Qasper C2C question/answer segment exceeds input length after "
                f"removing context. sample_id={sample.id}, side={side_name}, "
                f"question_answer_length={minimal_length}, max_length={max_length}, "
                f"answer_mode={answer_label}"
            )

        low = 0
        high = len(prompt_context)
        best_context = ""
        best_length = minimal_length
        while low <= high:
            mid = (low + high) // 2
            candidate_context = prompt_context[:mid].rstrip()
            candidate_length = self._token_length(
                tokenizer,
                full_text_for_context(candidate_context),
            )
            if candidate_length <= int(max_length):
                best_context = candidate_context
                best_length = candidate_length
                low = mid + 1
            else:
                high = mid - 1

        return _compose_qasper_c2c_prompt(
            context=best_context,
            question=question,
            prompt_style=prompt_style,
            token_length_before_truncation=before_length,
            token_length_after_truncation=best_length,
            context_char_length_before_truncation=context_before,
        )

    def _prepare_samples(
        self,
        samples: list[QASample],
        *,
        include_answer: bool,
    ) -> list[QasperC2CPreparedSample]:
        prepared_samples: list[QasperC2CPreparedSample] = []
        truncated_examples = 0
        truncated_sender_examples = 0
        truncated_receiver_examples = 0
        max_sender_before = 0
        max_receiver_before = 0
        for sample in samples:
            answer = sample.answer.strip() if include_answer else ""
            supervised_answer = (
                build_supervised_answer(
                    answer,
                    self.loaded_receiver_model.tokenizer.eos_token,
                )
                if include_answer
                else ""
            )
            sender_prompt = self._build_length_limited_prompt(
                sample=sample,
                tokenizer=self.sender_tokenizer,
                max_length=self.max_sender_input_length,
                answer="",
                side_name="sender",
                prompt_style=PROMPT_STYLE_SENDER_CONTEXT_QUESTION,
            )
            receiver_prompt = self._build_length_limited_prompt(
                sample=sample,
                tokenizer=self.loaded_receiver_model.tokenizer,
                max_length=self.max_receiver_input_length,
                answer=supervised_answer,
                side_name="receiver",
                prompt_style=self.prompt_style,
            )
            if self.receiver_context_mode == "question_only":
                context_prefix = sample.context.strip()[:80]
                if context_prefix and context_prefix in receiver_prompt.text:
                    raise RuntimeError(
                        "Qasper C2C receiver question_only prompt leaked context. "
                        f"sample_id={sample.id}"
                    )
            if sender_prompt.was_truncated or receiver_prompt.was_truncated:
                truncated_examples += 1
            if sender_prompt.was_truncated:
                truncated_sender_examples += 1
            if receiver_prompt.was_truncated:
                truncated_receiver_examples += 1
            max_sender_before = max(
                max_sender_before,
                int(sender_prompt.token_length_before_truncation),
            )
            max_receiver_before = max(
                max_receiver_before,
                int(receiver_prompt.token_length_before_truncation),
            )
            prepared_samples.append(
                QasperC2CPreparedSample(
                    sample=sample,
                    sender_prompt=sender_prompt,
                    receiver_prompt=receiver_prompt,
                    receiver_text=f"{receiver_prompt.text}{supervised_answer}",
                    answer=answer,
                )
            )
        self._last_truncation_metrics = {
            "num_truncated_examples": int(truncated_examples),
            "num_truncated_sender_examples": int(truncated_sender_examples),
            "num_truncated_receiver_examples": int(truncated_receiver_examples),
            "max_observed_receiver_length_before_truncation": int(max_receiver_before),
            "max_observed_sender_length_before_truncation": int(max_sender_before),
            "truncation_strategy": self.truncation_strategy,
        }
        self._cumulative_truncation_metrics["num_truncated_examples"] = int(
            self._cumulative_truncation_metrics.get("num_truncated_examples", 0)
        ) + int(truncated_examples)
        self._cumulative_truncation_metrics["num_truncated_sender_examples"] = int(
            self._cumulative_truncation_metrics.get("num_truncated_sender_examples", 0)
        ) + int(truncated_sender_examples)
        self._cumulative_truncation_metrics["num_truncated_receiver_examples"] = int(
            self._cumulative_truncation_metrics.get("num_truncated_receiver_examples", 0)
        ) + int(truncated_receiver_examples)
        self._cumulative_truncation_metrics[
            "max_observed_receiver_length_before_truncation"
        ] = max(
            int(
                self._cumulative_truncation_metrics.get(
                    "max_observed_receiver_length_before_truncation",
                    0,
                )
            ),
            int(max_receiver_before),
        )
        self._cumulative_truncation_metrics[
            "max_observed_sender_length_before_truncation"
        ] = max(
            int(
                self._cumulative_truncation_metrics.get(
                    "max_observed_sender_length_before_truncation",
                    0,
                )
            ),
            int(max_sender_before),
        )
        return prepared_samples

    def build_alignments(
        self,
        prepared_samples: list[QasperC2CPreparedSample],
        cache_records: list[dict[str, Any]] | None = None,
    ) -> list[TokenAlignment]:
        if cache_records is None:
            alignments = [
                build_span_alignment(
                    sender_tokenizer=self.sender_tokenizer,
                    receiver_tokenizer=self.loaded_receiver_model.tokenizer,
                    sender_text=prepared.sender_prompt.text,
                    receiver_text=prepared.receiver_prompt.text,
                    sender_char_span=prepared.sender_prompt.question_span,
                    receiver_char_span=prepared.receiver_prompt.question_span,
                    add_special_tokens=True,
                )
                for prepared in prepared_samples
            ]
        else:
            alignments = [
                build_cached_sender_alignment(
                    cache_record=cache_record,
                    receiver_tokenizer=self.loaded_receiver_model.tokenizer,
                    receiver_text=prepared.receiver_prompt.text,
                    receiver_char_span=prepared.receiver_prompt.question_span,
                )
                for prepared, cache_record in zip(prepared_samples, cache_records)
            ]
        self._last_alignment_debug = [
            {
                "sample_id": prepared.sample.id,
                "sender_token_length": alignment.debug.sender_token_length,
                "receiver_token_length": alignment.debug.receiver_token_length,
                "aligned_sender_kv_length": alignment.debug.aligned_sender_kv_length,
                "mapping_coverage": alignment.debug.coverage,
                "sender_context_truncated": prepared.sender_prompt.was_truncated,
                "receiver_context_truncated": prepared.receiver_prompt.was_truncated,
                "sender_question_char_span": list(prepared.sender_prompt.question_span),
                "receiver_question_char_span": list(prepared.receiver_prompt.question_span),
                "sender_length_before_truncation": (
                    prepared.sender_prompt.token_length_before_truncation
                ),
                "receiver_length_before_truncation": (
                    prepared.receiver_prompt.token_length_before_truncation
                ),
                "sender_kv_source": "cache" if cache_records is not None else "online",
                "warnings": alignment.debug.warnings[:5],
                "examples": alignment.debug.examples,
            }
            for prepared, alignment in zip(prepared_samples, alignments)
        ]
        return alignments

    def _capture_sender_projected_kv(
        self,
        alignments: list[TokenAlignment],
    ) -> dict[int, dict[str, torch.Tensor]]:
        if self.loaded_sender_model is None:
            raise RuntimeError("Online sender capture called while sender KV cache is enabled.")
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
        if max_length > self.max_sender_input_length:
            for handle in handles:
                handle.remove()
            raise RuntimeError(
                "C2C sender input still exceeds max_sender_input_length after "
                "context truncation. "
                f"length={max_length}, max_sender_input_length={self.max_sender_input_length}"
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
                    output_hidden_states=False,
                    output_attentions=False,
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

    def _load_sender_cache_records(
        self,
        prepared_samples: list[QasperC2CPreparedSample],
    ) -> list[dict[str, Any]]:
        if self.sender_cache is None:
            raise RuntimeError("C2C sender KV cache is not configured.")
        records: list[dict[str, Any]] = []
        for row_index, prepared in enumerate(prepared_samples):
            sample_key = stable_sample_key(
                prepared.sample,
                split=self.sender_cache_split,
                row_index=row_index,
            )
            record = self.sender_cache.get(sample_key)
            prompt_hash = hash_text(prepared.sender_prompt.text)
            if record.get("prompt_hash") != prompt_hash:
                raise ValueError(
                    "C2C sender KV cache prompt hash mismatch: "
                    f"sample_key={sample_key}, cache={record.get('prompt_hash')}, "
                    f"current={prompt_hash}"
                )
            if int(record.get("question_token_count", 0)) <= 0:
                raise ValueError(
                    "C2C sender KV cache has non-positive question_token_count: "
                    f"sample_key={sample_key}"
                )
            records.append(record)
        return records

    def _load_cached_sender_projected_kv(
        self,
        cache_records: list[dict[str, Any]],
    ) -> dict[int, dict[str, torch.Tensor]]:
        if not cache_records:
            return {layer: {} for layer in self.sender_layer_indices}
        captures: dict[int, dict[str, torch.Tensor]] = {}
        device = self.loaded_receiver_model.device
        for layer in self.sender_layer_indices:
            layer_key = str(int(layer))
            key_rows = []
            value_rows = []
            max_tokens = max(
                int(record["sender_kv"][layer_key]["key"].shape[0])
                for record in cache_records
            )
            expected_key_dim = None
            expected_value_dim = None
            for stream_specs in self.layer_stream_specs.values():
                if int(layer) in stream_specs:
                    expected_key_dim = int(stream_specs[int(layer)]["sender_key_dim"])
                    expected_value_dim = int(stream_specs[int(layer)]["sender_value_dim"])
                    break
            for record in cache_records:
                layer_payload = record["sender_kv"].get(layer_key)
                if layer_payload is None:
                    raise ValueError(
                        "C2C sender KV cache missing layer payload: "
                        f"sample_key={record.get('sample_key')}, layer={layer}"
                    )
                key = layer_payload["key"]
                value = layer_payload["value"]
                if (
                    expected_key_dim is not None
                    and int(key.shape[-1]) != expected_key_dim
                ):
                    raise ValueError(
                        "C2C sender KV cache key dim mismatch: "
                        f"sample_key={record.get('sample_key')}, layer={layer}, "
                        f"cache_dim={int(key.shape[-1])}, expected={expected_key_dim}"
                    )
                if (
                    expected_value_dim is not None
                    and int(value.shape[-1]) != expected_value_dim
                ):
                    raise ValueError(
                        "C2C sender KV cache value dim mismatch: "
                        f"sample_key={record.get('sample_key')}, layer={layer}, "
                        f"cache_dim={int(value.shape[-1])}, expected={expected_value_dim}"
                    )
                if int(key.shape[0]) != int(record.get("question_token_count", 0)):
                    raise ValueError(
                        "C2C sender KV cache key length mismatch: "
                        f"sample_key={record.get('sample_key')}, layer={layer}"
                    )
                if int(value.shape[0]) != int(record.get("question_token_count", 0)):
                    raise ValueError(
                        "C2C sender KV cache value length mismatch: "
                        f"sample_key={record.get('sample_key')}, layer={layer}"
                    )
                pad_tokens = max_tokens - int(key.shape[0])
                if pad_tokens > 0:
                    key = torch.cat(
                        [
                            key,
                            key.new_zeros((pad_tokens, int(key.shape[-1]))),
                        ],
                        dim=0,
                    )
                    value = torch.cat(
                        [
                            value,
                            value.new_zeros((pad_tokens, int(value.shape[-1]))),
                        ],
                        dim=0,
                    )
                key_rows.append(key)
                value_rows.append(value)
            captures[int(layer)] = {
                "key": torch.stack(key_rows, dim=0).to(device=device),
                "value": torch.stack(value_rows, dim=0).to(device=device),
            }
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
                value_accum = sender_value_batch.new_zeros(
                    (receiver_seq_len, sender_value_dim)
                )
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
                        raise RuntimeError("Mapped sender key streams must share final dim.")
                    if int(stream_value_batch.shape[-1]) != sender_value_dim:
                        raise RuntimeError("Mapped sender value streams must share final dim.")
                    available_positions = []
                    for receiver_token_index in range(
                        min(prompt_len, len(alignment.receiver_to_sender))
                    ):
                        sender_token_index = int(
                            alignment.receiver_to_sender[receiver_token_index]
                        )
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
                        sender_token_index = int(
                            alignment.receiver_to_sender[receiver_token_index]
                        )
                        key_accum[receiver_token_index] += stream_key_batch[
                            sample_index,
                            sender_token_index,
                        ]
                        value_accum[receiver_token_index] += stream_value_batch[
                            sample_index,
                            sender_token_index,
                        ]
                        contribution_count[receiver_token_index] += 1
                mask_row = contribution_count > 0
                denom = contribution_count.clamp_min(1).unsqueeze(-1)
                rows_key.append(key_accum / denom)
                rows_value.append(value_accum / denom)
                rows_mask.append(mask_row)
                available_count_by_sample[int(sample_index)] = total_available
                selected_count_by_sample[int(sample_index)] = total_selected
                estimated_comm_bytes_by_sample[int(sample_index)] = total_comm_bytes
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
                if output.ndim != 3 or int(output.shape[1]) != int(ctx.key.shape[1]):
                    return output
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
                if output.ndim != 3 or int(output.shape[1]) != int(ctx.value.shape[1]):
                    return output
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
        if max_length > self.max_receiver_input_length:
            raise RuntimeError(
                "C2C receiver input still exceeds max_receiver_input_length after "
                "context truncation. "
                f"length={max_length}, max_receiver_input_length={self.max_receiver_input_length}"
            )
        encoded = {
            key: value.to(self.loaded_receiver_model.device)
            for key, value in encoded.items()
        }
        return encoded, prompt_lengths

    def _prepare_prompt_contexts(
        self,
        prepared_samples: list[QasperC2CPreparedSample],
        *,
        receiver_seq_len: int,
        prompt_token_lengths: list[int],
    ) -> dict[int, C2CFusionContext]:
        if self.sender_cache is None:
            alignments = self.build_alignments(prepared_samples)
            sender_captures = self._capture_sender_projected_kv(alignments)
        else:
            cache_records = self._load_sender_cache_records(prepared_samples)
            alignments = self.build_alignments(
                prepared_samples,
                cache_records=cache_records,
            )
            sender_captures = self._load_cached_sender_projected_kv(cache_records)
        return self._build_receiver_contexts(
            alignments=alignments,
            sender_captures=sender_captures,
            row_sample_indices=list(range(len(prepared_samples))),
            prompt_token_lengths=prompt_token_lengths,
            receiver_seq_len=receiver_seq_len,
        )

    @torch.no_grad()
    def generate(
        self,
        samples: list[QASample],
        *,
        max_new_tokens: int,
    ) -> QasperC2CGenerationOutput:
        """
        Generate from a context-first Qasper prompt.

        C2C fusion is applied during prompt prefill when receiver k_proj/v_proj
        tensors have the full prompt sequence length. During cached decoding,
        the same hooks see one-token projection outputs; those shapes are
        intentionally left unchanged, so generated continuation positions use
        the receiver's normal past_key_values.
        """

        if len(samples) != 1:
            raise ValueError("Qasper C2C generation currently supports batch_size=1.")
        prepared_samples = self._prepare_samples(samples, include_answer=False)
        prompts = [prepared.receiver_prompt.text for prepared in prepared_samples]
        encoded, prompt_token_lengths = self._encode_texts(
            texts=prompts,
            length_texts=prompts,
            padding_side="right",
        )
        if self.disable_fusion:
            contexts = {}
            handles = []
            self._last_alignment_debug = []
            self._last_hook_metrics = {}
        else:
            contexts = self._prepare_prompt_contexts(
                prepared_samples,
                receiver_seq_len=int(encoded["input_ids"].shape[1]),
                prompt_token_lengths=prompt_token_lengths,
            )
            handles = self._register_receiver_projection_hooks(contexts)
        try:
            generated = self.loaded_receiver_model.model.generate(
                **encoded,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=self.loaded_receiver_model.tokenizer.pad_token_id,
                eos_token_id=self.loaded_receiver_model.tokenizer.eos_token_id,
            )
        finally:
            for handle in handles:
                handle.remove()

        predictions = []
        for row_index, prompt_length in enumerate(prompt_token_lengths):
            generated_tokens = generated[row_index][int(prompt_length) :]
            predictions.append(
                self.loaded_receiver_model.tokenizer.decode(
                    generated_tokens,
                    skip_special_tokens=True,
                ).strip()
            )
        return QasperC2CGenerationOutput(
            predictions=predictions,
            prompt_token_lengths=prompt_token_lengths,
            metrics=self._collect_metrics(contexts),
        )

    def forward_answer_ce(self, samples: list[QASample]) -> QasperC2CLossOutput:
        prepared_samples = self._prepare_samples(samples, include_answer=True)
        prompts = [prepared.receiver_prompt.text for prepared in prepared_samples]
        full_texts = [prepared.receiver_text for prepared in prepared_samples]
        encoded, prompt_token_lengths = self._encode_texts(
            texts=full_texts,
            length_texts=prompts,
            padding_side="right",
        )
        contexts = self._prepare_prompt_contexts(
            prepared_samples,
            receiver_seq_len=int(encoded["input_ids"].shape[1]),
            prompt_token_lengths=prompt_token_lengths,
        )
        handles = self._register_receiver_projection_hooks(contexts)
        try:
            outputs = self.loaded_receiver_model.model(
                **encoded,
                use_cache=self.train_use_cache,
                output_hidden_states=False,
                output_attentions=False,
                return_dict=True,
            )
        finally:
            for handle in handles:
                handle.remove()

        labels = encoded["input_ids"].clone()
        labels[encoded["attention_mask"] == 0] = -100
        for row_index, prompt_length in enumerate(prompt_token_lengths):
            labels[row_index, : int(prompt_length)] = -100

        shift_logits = outputs.logits[:, :-1, :]
        shift_labels = labels[:, 1:]
        answer_mask = shift_labels != -100
        target_token_count = int(answer_mask.sum().detach().cpu().item())
        if target_token_count <= 0:
            raise RuntimeError(
                "Qasper C2C answer CE found no answer target tokens. "
                "Check prompt_token_lengths and sample answers."
            )

        selected_logits = shift_logits[answer_mask].float()
        selected_labels = shift_labels[answer_mask]
        loss = F.cross_entropy(selected_logits, selected_labels)
        metrics = self._collect_metrics(contexts)
        metrics.update(
            {
                "loss": float(loss.detach().cpu().item()),
                "answer_target_token_count": float(target_token_count),
            }
        )
        return QasperC2CLossOutput(loss=loss, metrics=metrics)

    def _collect_metrics(self, contexts: dict[int, C2CFusionContext]) -> dict[str, Any]:
        metrics: dict[str, Any] = {
            "alignment_debug": self._last_alignment_debug,
            "alignment_coverage_mean": 0.0,
            "gate_by_layer": {},
            **self.get_prompt_config_summary(),
            **self._last_truncation_metrics,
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
        per_layer_selected_count: dict[int, float] = {}
        per_layer_available_count: dict[int, float] = {}
        total_selected_kv_pairs = 0.0
        total_available_kv_pairs = 0.0
        estimated_comm_bytes_bf16 = 0.0
        effective_c2c_layers = 0.0
        for receiver_layer, context in contexts.items():
            valid = float(context.mask.float().mean().detach().cpu().item())
            metrics.setdefault("context_valid_ratio_by_layer", {})[receiver_layer] = valid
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
            if selected_mean > 0:
                effective_c2c_layers += 1.0
            comm_values = list(context.estimated_comm_bytes_by_sample.values())
            estimated_comm_bytes_bf16 += (
                float(sum(comm_values) / len(comm_values)) if comm_values else 0.0
            )
        metrics.update(
            {
                **self.get_budget_config(),
                "per_layer_selected_count": per_layer_selected_count,
                "per_layer_available_count": per_layer_available_count,
                "total_selected_kv_pairs": total_selected_kv_pairs,
                "total_available_kv_pairs": total_available_kv_pairs,
                "total_selected_vectors": total_selected_kv_pairs * 2,
                "estimated_comm_bytes_bf16": estimated_comm_bytes_bf16,
                "actual_estimated_comm_bytes_bf16": estimated_comm_bytes_bf16,
                "effective_c2c_tokens": total_selected_kv_pairs,
                "effective_c2c_layers": effective_c2c_layers,
                "effective_c2c_bytes": estimated_comm_bytes_bf16,
            }
        )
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
            "method": "c2c_qasper_v03" if self.fuser_type == "official_mlp" else "c2c_qasper_v02",
            "step": int(step),
            "epoch": int(epoch),
            "sender_model_name_or_path": self.sender_model_name_or_path,
            "receiver_model_name_or_path": self.receiver_model_name_or_path,
            "sender_layers": list(self.sender_layer_indices),
            "receiver_layers": list(self.receiver_layer_indices),
            "layer_map": dict(self.layer_map),
            "max_sender_input_length": self.max_sender_input_length,
            "max_receiver_input_length": self.max_receiver_input_length,
            **self.get_prompt_config_summary(),
            **self.get_sender_cache_summary(),
            "disable_fusion": self.disable_fusion,
            "force_gate": self.force_gate,
            "fuser": self.c2c_fuser.fuser_type,
            "fuser_rank": self.fuser_rank,
            "normalize_kv": self.normalize_kv,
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
        checkpoint = torch.load(
            checkpoint_path,
            map_location=self.loaded_receiver_model.device,
        )
        checkpoint_type = str(checkpoint.get("fuser_type", "legacy_low_rank"))
        if checkpoint_type != self.fuser_type:
            raise ValueError(
                "C2C fuser_type mismatch while loading checkpoint. "
                f"checkpoint={checkpoint_type}, model={self.fuser_type}."
            )
        checkpoint_rank = int(checkpoint.get("fuser_rank", -1) or -1)
        if checkpoint_rank != self.fuser_rank:
            raise ValueError(
                "C2C fuser_rank mismatch while loading checkpoint. "
                f"checkpoint_fuser_rank={checkpoint_rank}, model_fuser_rank={self.fuser_rank}."
            )
        state = checkpoint.get("c2c_fuser", checkpoint)
        self.c2c_fuser.load_state_dict(state)
        return checkpoint

    def write_config_json(self, output_path: str | Path) -> None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "method": "c2c_qasper_v03" if self.fuser_type == "official_mlp" else "c2c_qasper_v02",
            "sender_model_name_or_path": self.sender_model_name_or_path,
            "receiver_model_name_or_path": self.receiver_model_name_or_path,
            "sender_layers": list(self.sender_layer_indices),
            "receiver_layers": list(self.receiver_layer_indices),
            "layer_map": dict(self.layer_map),
            "max_sender_input_length": self.max_sender_input_length,
            "max_receiver_input_length": self.max_receiver_input_length,
            **self.get_prompt_config_summary(),
            **self.get_sender_cache_summary(),
            "fuser": self.c2c_fuser.fuser_type,
            "fuser_rank": self.fuser_rank,
            "normalize_kv": self.normalize_kv,
            **self.get_budget_config(),
            "parameter_summary": self.get_parameter_summary().__dict__,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
