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


class CrossAttentionMemoryAdapter(nn.Module):
    """
    Receiver-side memory adapter:

    hidden states act as queries, packet tokens act as external memory.
    Only K/V projections and a scalar gate are trainable, matching the plan
    more closely than the earlier mean-broadcast debug hook.
    """

    def __init__(self, hidden_size: int, num_heads: int) -> None:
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
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.gate_logit = nn.Parameter(torch.zeros(()))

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

        query = self._split_heads(hidden_states)
        key = self._split_heads(self.k_proj(packet_memory))
        value = self._split_heads(self.v_proj(packet_memory))

        if key.device != hidden_device or key.dtype != hidden_dtype:
            key = key.to(device=hidden_device, dtype=hidden_dtype)
        if value.device != hidden_device or value.dtype != hidden_dtype:
            value = value.to(device=hidden_device, dtype=hidden_dtype)

        attention_scores = torch.matmul(query, key.transpose(-1, -2))
        attention_scores = attention_scores / math.sqrt(self.head_dim)
        attention_probs = torch.softmax(attention_scores, dim=-1)
        delta_memory = torch.matmul(attention_probs, value)
        delta_memory = self._merge_heads(delta_memory)
        if delta_memory.device != hidden_device or delta_memory.dtype != hidden_dtype:
            delta_memory = delta_memory.to(device=hidden_device, dtype=hidden_dtype)

        gate_value = torch.sigmoid(self.gate_logit).to(
            device=hidden_device,
            dtype=hidden_dtype,
        )
        updated_hidden_states = hidden_states + gate_value * delta_memory

        return MemoryAdapterOutput(
            updated_hidden_states=updated_hidden_states,
            delta_memory=delta_memory,
            gate_value=gate_value,
        )
