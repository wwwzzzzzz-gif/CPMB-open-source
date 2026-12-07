from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass(frozen=True)
class MemoryAdapterOutput:
    updated_hidden_states: torch.Tensor
    delta_memory: torch.Tensor
    gate_value: torch.Tensor
    attention_entropy: torch.Tensor | None
    attention_max_weight: torch.Tensor | None
    injection_norm: torch.Tensor
    hidden_norm: torch.Tensor
    injection_hidden_ratio: torch.Tensor


class CrossAttentionMemoryAdapter(nn.Module):
    """
    Receiver-side memory adapter:

    hidden states act as queries, packet tokens act as external memory.
    Only K/V projections and a scalar gate are trainable, matching the plan
    more closely than the earlier mean-broadcast debug hook.
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        ablation_mode: str = "full",
        gate_mode: str = "learned",
        kv_mapping: str = "separate",
    ) -> None:
        super().__init__()
        if hidden_size <= 0:
            raise ValueError("hidden_size must be positive.")
        if num_heads <= 0 or hidden_size % num_heads != 0:
            raise ValueError(
                "num_heads must be positive and divide hidden_size exactly."
            )

        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.ablation_mode = ablation_mode
        self.gate_mode = gate_mode
        self.kv_mapping = kv_mapping
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.gate_logit = nn.Parameter(torch.zeros(()))
        self.mean_add_proj = nn.Linear(hidden_size, hidden_size, bias=False)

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
        packet_memory: torch.Tensor,
    ) -> MemoryAdapterOutput:
        if hidden_states.ndim != 3:
            raise RuntimeError("hidden_states must have shape [batch, seq, hidden].")
        if packet_memory.ndim != 3:
            raise RuntimeError("packet_memory must have shape [batch, packet, hidden].")
        if hidden_states.shape[0] != packet_memory.shape[0]:
            raise RuntimeError("hidden_states and packet_memory must share batch size.")
        if hidden_states.shape[-1] != self.hidden_size:
            raise RuntimeError("hidden_states hidden size does not match adapter.")
        if packet_memory.shape[-1] != self.hidden_size:
            raise RuntimeError("packet_memory hidden size does not match adapter.")

        hidden_device = hidden_states.device
        hidden_dtype = hidden_states.dtype
        proj_device = self.k_proj.weight.device
        proj_dtype = self.k_proj.weight.dtype

        # Receiver hidden states often run in fp16/bf16 on GPU while the packet
        # encoder / adapter parameters stay in fp32. Align the packet branch to
        # the projection weights first, then cast projected K/V back to the
        # receiver hidden-state dtype before attention matmul.
        if packet_memory.device != proj_device or packet_memory.dtype != proj_dtype:
            packet_memory = packet_memory.to(device=proj_device, dtype=proj_dtype)

        projected_keys = self.k_proj(packet_memory)
        projected_values = self.v_proj(packet_memory)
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

        attention_entropy: torch.Tensor | None = None
        attention_max_weight: torch.Tensor | None = None
        if self.ablation_mode in {"mean_packet_read", "linear_add", "no_memory_bus"}:
            pooled_delta = self.mean_add_proj(packet_memory.mean(dim=1))
            if pooled_delta.device != hidden_device or pooled_delta.dtype != hidden_dtype:
                pooled_delta = pooled_delta.to(device=hidden_device, dtype=hidden_dtype)
            delta_memory = pooled_delta[:, None, :].expand_as(hidden_states)
        else:
            query = self._split_heads(hidden_states)
            key = self._split_heads(projected_keys)
            value = self._split_heads(projected_values)

            if key.device != hidden_device or key.dtype != hidden_dtype:
                key = key.to(device=hidden_device, dtype=hidden_dtype)
            if value.device != hidden_device or value.dtype != hidden_dtype:
                value = value.to(device=hidden_device, dtype=hidden_dtype)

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

        if self.ablation_mode in {"no_receiver_injection", "gate_zero"} or self.gate_mode == "zero":
            gate_value = torch.zeros((), device=hidden_device, dtype=hidden_dtype)
            updated_hidden_states = hidden_states
        elif self.ablation_mode in {"gate_one", "no_gate"} or self.gate_mode == "one":
            gate_value = torch.ones((), device=hidden_device, dtype=hidden_dtype)
            updated_hidden_states = hidden_states + delta_memory
        elif self.ablation_mode == "fixed_gate" or self.gate_mode == "fixed":
            gate_value = torch.full((), 0.5, device=hidden_device, dtype=hidden_dtype)
            updated_hidden_states = hidden_states + gate_value * delta_memory
        else:
            gate_value = torch.sigmoid(self.gate_logit).to(
                device=hidden_device,
                dtype=hidden_dtype,
            )
            updated_hidden_states = hidden_states + gate_value * delta_memory

        effective_delta = updated_hidden_states - hidden_states
        injection_norm = effective_delta.float().pow(2).mean().sqrt()
        hidden_norm = hidden_states.float().pow(2).mean().sqrt()
        injection_hidden_ratio = injection_norm / hidden_norm.clamp_min(1e-12)

        return MemoryAdapterOutput(
            updated_hidden_states=updated_hidden_states,
            delta_memory=delta_memory,
            gate_value=gate_value,
            attention_entropy=attention_entropy,
            attention_max_weight=attention_max_weight,
            injection_norm=injection_norm,
            hidden_norm=hidden_norm,
            injection_hidden_ratio=injection_hidden_ratio,
        )
