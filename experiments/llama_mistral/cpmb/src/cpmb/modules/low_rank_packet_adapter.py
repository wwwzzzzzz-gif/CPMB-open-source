from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass(frozen=True)
class LowRankPacketAdapterOutput:
    updated_hidden_states: torch.Tensor
    delta_memory: torch.Tensor
    gate_values: torch.Tensor | None
    gate_summary: torch.Tensor
    attention_entropy: torch.Tensor | None
    attention_max_weight: torch.Tensor | None
    injection_norm: torch.Tensor
    hidden_norm: torch.Tensor
    injection_hidden_ratio: torch.Tensor
    projected_query_shape: tuple[int, ...]
    projected_key_shape: tuple[int, ...]
    projected_value_shape: tuple[int, ...]


class LowRankPacketAdapter(nn.Module):
    """
    Receiver-side final_v2 adapter.

    This keeps the packet in latent communication space d_z until the receiver
    projection stack materializes K/V in receiver hidden space.
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        packet_latent_dim: int,
        projection_rank: int,
        use_token_gate: bool = True,
        ablation_mode: str = "full",
        gate_mode: str = "learned",
        kv_mapping: str = "separate",
    ) -> None:
        super().__init__()
        if hidden_size <= 0 or packet_latent_dim <= 0 or projection_rank <= 0:
            raise ValueError(
                "hidden_size, packet_latent_dim, and projection_rank must be positive."
            )
        if num_heads <= 0 or hidden_size % num_heads != 0:
            raise ValueError(
                "num_heads must be positive and divide hidden_size exactly."
            )

        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.packet_latent_dim = packet_latent_dim
        self.projection_rank = projection_rank
        self.use_token_gate = use_token_gate
        self.ablation_mode = ablation_mode
        self.gate_mode = gate_mode
        self.kv_mapping = kv_mapping

        valid_ablation_modes = {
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
        }
        if self.ablation_mode not in valid_ablation_modes:
            raise ValueError(
                "Unsupported receiver ablation mode: "
                f"{self.ablation_mode}. Valid modes: {sorted(valid_ablation_modes)}"
            )
        if self.gate_mode not in {"learned", "zero", "one", "fixed"}:
            raise ValueError("gate_mode must be one of: learned, zero, one, fixed")
        if self.kv_mapping not in {"separate", "shared", "only_k", "only_v"}:
            raise ValueError("kv_mapping must be one of: separate, shared, only_k, only_v")

        self.q_down_proj = nn.Linear(hidden_size, projection_rank, bias=False)
        self.q_up_proj = nn.Linear(projection_rank, hidden_size, bias=False)
        self.kz_down_proj = nn.Linear(packet_latent_dim, projection_rank, bias=False)
        self.kz_up_proj = nn.Linear(projection_rank, hidden_size, bias=False)
        self.vz_down_proj = nn.Linear(packet_latent_dim, projection_rank, bias=False)
        self.vz_up_proj = nn.Linear(projection_rank, hidden_size, bias=False)

        if self.use_token_gate:
            self.token_gate_proj = nn.Linear(hidden_size * 2, 1, bias=True)
            self.scalar_gate_logit = None
        else:
            self.token_gate_proj = None
            self.scalar_gate_logit = nn.Parameter(torch.zeros(()))
        self.mean_add_proj = nn.Linear(packet_latent_dim, hidden_size, bias=False)

    def _split_heads(self, tensor: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, _ = tensor.shape
        tensor = tensor.view(batch_size, seq_len, self.num_heads, self.head_dim)
        return tensor.transpose(1, 2)

    def _merge_heads(self, tensor: torch.Tensor) -> torch.Tensor:
        batch_size, num_heads, seq_len, head_dim = tensor.shape
        tensor = tensor.transpose(1, 2).contiguous()
        return tensor.view(batch_size, seq_len, num_heads * head_dim)

    def forward(
        self,
        hidden_states: torch.Tensor,
        packet_latents: torch.Tensor,
    ) -> LowRankPacketAdapterOutput:
        if hidden_states.ndim != 3:
            raise RuntimeError("hidden_states must have shape [batch, seq, hidden].")
        if packet_latents.ndim != 3:
            raise RuntimeError("packet_latents must have shape [batch, packet, latent].")
        if hidden_states.shape[0] != packet_latents.shape[0]:
            raise RuntimeError("hidden_states and packet_latents must share batch size.")
        if hidden_states.shape[-1] != self.hidden_size:
            raise RuntimeError("hidden_states hidden size does not match adapter.")
        if packet_latents.shape[-1] != self.packet_latent_dim:
            raise RuntimeError("packet_latents latent dim does not match adapter.")

        hidden_device = hidden_states.device
        hidden_dtype = hidden_states.dtype
        proj_device = self.q_down_proj.weight.device
        proj_dtype = self.q_down_proj.weight.dtype

        hidden_for_proj = hidden_states
        if hidden_for_proj.device != proj_device or hidden_for_proj.dtype != proj_dtype:
            hidden_for_proj = hidden_for_proj.to(device=proj_device, dtype=proj_dtype)

        packet_for_proj = packet_latents
        if packet_for_proj.device != proj_device or packet_for_proj.dtype != proj_dtype:
            packet_for_proj = packet_for_proj.to(device=proj_device, dtype=proj_dtype)

        projected_queries = self.q_up_proj(self.q_down_proj(hidden_for_proj))
        projected_keys = self.kz_up_proj(self.kz_down_proj(packet_for_proj))
        projected_values = self.vz_up_proj(self.vz_down_proj(packet_for_proj))

        effective_kv_mapping = self.kv_mapping
        if self.ablation_mode == "kv_shared_projection":
            effective_kv_mapping = "shared"
        elif self.ablation_mode == "only_k_memory":
            effective_kv_mapping = "only_k"
        elif self.ablation_mode == "only_v_memory":
            effective_kv_mapping = "only_v"

        if effective_kv_mapping == "shared":
            projected_values = projected_keys
        elif effective_kv_mapping == "only_k":
            projected_values = torch.zeros_like(projected_values)
        elif effective_kv_mapping == "only_v":
            projected_keys = torch.zeros_like(projected_keys)

        if self.ablation_mode == "no_packet_to_k_projection":
            projected_keys = torch.zeros_like(projected_keys)
        elif self.ablation_mode == "no_packet_to_v_projection":
            projected_values = torch.zeros_like(projected_values)

        if projected_queries.device != hidden_device or projected_queries.dtype != hidden_dtype:
            projected_queries = projected_queries.to(device=hidden_device, dtype=hidden_dtype)
        if projected_keys.device != hidden_device or projected_keys.dtype != hidden_dtype:
            projected_keys = projected_keys.to(device=hidden_device, dtype=hidden_dtype)
        if projected_values.device != hidden_device or projected_values.dtype != hidden_dtype:
            projected_values = projected_values.to(device=hidden_device, dtype=hidden_dtype)

        attention_entropy: torch.Tensor | None = None
        attention_max_weight: torch.Tensor | None = None
        if self.ablation_mode in {"mean_packet_read", "linear_add", "no_memory_bus"}:
            pooled_packet = packet_for_proj.mean(dim=1)
            pooled_delta = self.mean_add_proj(pooled_packet)
            if pooled_delta.device != hidden_device or pooled_delta.dtype != hidden_dtype:
                pooled_delta = pooled_delta.to(device=hidden_device, dtype=hidden_dtype)
            delta_memory = pooled_delta[:, None, :].expand_as(hidden_states)
        else:
            query = self._split_heads(projected_queries)
            key = self._split_heads(projected_keys)
            value = self._split_heads(projected_values)

            attention_scores = torch.matmul(query, key.transpose(-1, -2))
            attention_scores = attention_scores / math.sqrt(self.head_dim)
            attention_probs = torch.softmax(attention_scores, dim=-1)
            attention_entropy = -(
                attention_probs.float()
                * torch.log(attention_probs.float().clamp_min(1e-12))
            ).sum(dim=-1).mean()
            attention_max_weight = attention_probs.float().amax(dim=-1).mean()
            delta_memory = torch.matmul(attention_probs, value)
            delta_memory = self._merge_heads(delta_memory)
        if delta_memory.device != hidden_device or delta_memory.dtype != hidden_dtype:
            delta_memory = delta_memory.to(device=hidden_device, dtype=hidden_dtype)

        gate_values: torch.Tensor | None = None
        if self.ablation_mode in {"no_receiver_injection", "gate_zero"} or self.gate_mode == "zero":
            gate_summary = torch.zeros((), device=hidden_device, dtype=hidden_dtype)
            updated_hidden_states = hidden_states
        elif self.ablation_mode in {"gate_one", "no_gate"} or self.gate_mode == "one":
            gate_summary = torch.ones((), device=hidden_device, dtype=hidden_dtype)
            updated_hidden_states = hidden_states + delta_memory
        elif self.ablation_mode == "fixed_gate" or self.gate_mode == "fixed":
            gate_summary = torch.full((), 0.5, device=hidden_device, dtype=hidden_dtype)
            updated_hidden_states = hidden_states + gate_summary * delta_memory
        elif self.use_token_gate:
            if self.token_gate_proj is None:
                raise RuntimeError("token_gate_proj is not initialized.")
            gate_input = torch.cat([hidden_states, delta_memory], dim=-1)
            gate_for_proj = gate_input
            gate_device = self.token_gate_proj.weight.device
            gate_dtype = self.token_gate_proj.weight.dtype
            if gate_for_proj.device != gate_device or gate_for_proj.dtype != gate_dtype:
                gate_for_proj = gate_for_proj.to(device=gate_device, dtype=gate_dtype)
            gate_values = torch.sigmoid(self.token_gate_proj(gate_for_proj))
            if gate_values.device != hidden_device or gate_values.dtype != hidden_dtype:
                gate_values = gate_values.to(device=hidden_device, dtype=hidden_dtype)
            updated_hidden_states = hidden_states + gate_values * delta_memory
            gate_summary = gate_values.mean()
        else:
            if self.scalar_gate_logit is None:
                raise RuntimeError("scalar_gate_logit is not initialized.")
            scalar_gate = torch.sigmoid(self.scalar_gate_logit).to(
                device=hidden_device,
                dtype=hidden_dtype,
            )
            updated_hidden_states = hidden_states + scalar_gate * delta_memory
            gate_summary = scalar_gate

        effective_delta = updated_hidden_states - hidden_states
        injection_norm = effective_delta.float().pow(2).mean().sqrt()
        hidden_norm = hidden_states.float().pow(2).mean().sqrt()
        injection_hidden_ratio = injection_norm / hidden_norm.clamp_min(1e-12)

        return LowRankPacketAdapterOutput(
            updated_hidden_states=updated_hidden_states,
            delta_memory=delta_memory,
            gate_values=gate_values,
            gate_summary=gate_summary,
            attention_entropy=attention_entropy,
            attention_max_weight=attention_max_weight,
            injection_norm=injection_norm,
            hidden_norm=hidden_norm,
            injection_hidden_ratio=injection_hidden_ratio,
            projected_query_shape=tuple(projected_queries.shape),
            projected_key_shape=tuple(projected_keys.shape),
            projected_value_shape=tuple(projected_values.shape),
        )
