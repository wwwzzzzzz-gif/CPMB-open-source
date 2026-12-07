from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn as nn


def _resolve_attention_heads(embed_dim: int, requested_heads: int) -> int:
    max_heads = max(1, min(requested_heads, embed_dim))
    for head_count in range(max_heads, 0, -1):
        if embed_dim % head_count == 0:
            return head_count
    return 1


@dataclass(frozen=True)
class PacketEncodingResult:
    packet: torch.Tensor
    layer_weights: torch.Tensor
    per_layer_packets: dict[int, torch.Tensor]
    fused_tokens: torch.Tensor | None = None
    selected_token_indices: torch.Tensor | None = None
    token_scores: torch.Tensor | None = None
    metadata: dict[str, object] = field(default_factory=dict)


class QueryPoolingPacketEncoder(nn.Module):
    """
    Sender-side trainable packet encoder matching the experiment plan:

    - per-layer V-cache flatten -> `d_p`
    - shared learnable queries -> cross-attention pooling
    - per-layer output projection -> receiver hidden size
    - softmax layer fusion
    """

    def __init__(
        self,
        sender_layer_input_dims: dict[int, int],
        packet_length: int,
        packet_proj_dim: int,
        receiver_hidden_size: int,
        num_query_heads: int = 8,
    ) -> None:
        super().__init__()
        if not sender_layer_input_dims:
            raise ValueError("sender_layer_input_dims must not be empty.")
        if packet_length <= 0:
            raise ValueError("packet_length must be positive.")
        if packet_proj_dim <= 0:
            raise ValueError("packet_proj_dim must be positive.")
        if receiver_hidden_size <= 0:
            raise ValueError("receiver_hidden_size must be positive.")

        self.layer_indices = sorted(sender_layer_input_dims.keys())
        self.packet_length = packet_length
        self.packet_proj_dim = packet_proj_dim
        self.receiver_hidden_size = receiver_hidden_size

        self.input_projs = nn.ModuleDict(
            {
                str(layer_index): nn.Linear(input_dim, packet_proj_dim, bias=False)
                for layer_index, input_dim in sender_layer_input_dims.items()
            }
        )
        self.packet_pooler = nn.MultiheadAttention(
            embed_dim=packet_proj_dim,
            num_heads=num_query_heads,
            batch_first=True,
        )
        self.output_projs = nn.ModuleDict(
            {
                str(layer_index): nn.Linear(
                    packet_proj_dim,
                    receiver_hidden_size,
                    bias=False,
                )
                for layer_index in self.layer_indices
            }
        )
        self.packet_queries = nn.Parameter(
            torch.randn(packet_length, packet_proj_dim) * 0.02
        )
        self.layer_logits = nn.Parameter(torch.zeros(len(self.layer_indices)))

    def forward(
        self,
        layer_values_by_layer: dict[int, torch.Tensor],
    ) -> PacketEncodingResult:
        if not layer_values_by_layer:
            raise ValueError("layer_values_by_layer must not be empty.")

        available_layers = [
            layer_index
            for layer_index in self.layer_indices
            if layer_index in layer_values_by_layer
        ]
        if not available_layers:
            raise ValueError("No configured sender layers are available in layer_values_by_layer.")

        first_tensor = layer_values_by_layer[available_layers[0]]
        if first_tensor.ndim != 2:
            raise RuntimeError(
                "Expected sender layer values to have shape "
                "[num_context_tokens, sender_dim]."
            )

        query_tokens = self.packet_queries.unsqueeze(0)
        per_layer_packets: dict[int, torch.Tensor] = {}
        layer_weight_logits = []

        for layer_index in available_layers:
            layer_values = layer_values_by_layer[layer_index]
            if layer_values.ndim != 2:
                raise RuntimeError(
                    "Expected sender layer values to have shape "
                    "[num_context_tokens, sender_dim]."
                )
            projected_values = self.input_projs[str(layer_index)](
                layer_values.unsqueeze(0)
            )
            pooled_packet, _ = self.packet_pooler(
                query=query_tokens,
                key=projected_values,
                value=projected_values,
                need_weights=False,
            )
            per_layer_packets[layer_index] = self.output_projs[str(layer_index)](
                pooled_packet
            )
            layer_position = self.layer_indices.index(layer_index)
            layer_weight_logits.append(self.layer_logits[layer_position])

        fusion_weights = torch.softmax(torch.stack(layer_weight_logits), dim=0)
        fused_packet = None
        for weight, layer_index in zip(fusion_weights, available_layers):
            weighted_packet = weight * per_layer_packets[layer_index]
            fused_packet = weighted_packet if fused_packet is None else fused_packet + weighted_packet

        if fused_packet is None:
            raise RuntimeError("Failed to produce a fused packet.")

        return PacketEncodingResult(
            packet=fused_packet,
            layer_weights=fusion_weights,
            per_layer_packets=per_layer_packets,
            metadata={
                "packet_pooling_mode": "simple",
                "packet_space": "receiver_hidden",
                "packet_latent_dim": None,
                "packet_shape": list(fused_packet.shape),
            },
        )


class FinalV2PacketEncoder(nn.Module):
    """
    Final-path sender encoder:
    selected tokens -> token-level cross-layer fusion -> fixed-slot packet.

    The first runnable version keeps the low-rank sender projection explicit
    through per-layer rank-r projections, then performs query pooling only
    after token-level fusion.
    """

    def __init__(
        self,
        sender_layer_input_dims: dict[int, int],
        packet_length: int,
        packet_proj_dim: int,
        receiver_hidden_size: int,
        sender_projection_rank: int,
        num_query_heads: int = 8,
        packet_pooling_mode: str = "simple",
        sender_ablation_mode: str = "full",
    ) -> None:
        super().__init__()
        if not sender_layer_input_dims:
            raise ValueError("sender_layer_input_dims must not be empty.")
        if sender_projection_rank <= 0:
            raise ValueError("sender_projection_rank must be positive.")
        if packet_pooling_mode not in {"simple", "low_rank_v1", "segmented_low_rank_v1"}:
            raise ValueError(
                "packet_pooling_mode must be one of: simple, low_rank_v1, segmented_low_rank_v1"
            )
        self.layer_indices = sorted(sender_layer_input_dims.keys())
        self.packet_length = packet_length
        self.packet_proj_dim = packet_proj_dim
        self.receiver_hidden_size = receiver_hidden_size
        self.sender_projection_rank = sender_projection_rank
        self.packet_pooling_mode = packet_pooling_mode
        self.sender_ablation_mode = sender_ablation_mode

        self.input_down_projs = nn.ModuleDict(
            {
                str(layer_index): nn.Linear(input_dim, sender_projection_rank, bias=False)
                for layer_index, input_dim in sender_layer_input_dims.items()
            }
        )
        self.input_up_projs = nn.ModuleDict(
            {
                str(layer_index): nn.Linear(sender_projection_rank, packet_proj_dim, bias=False)
                for layer_index in self.layer_indices
            }
        )
        self.packet_pooler = nn.MultiheadAttention(
            embed_dim=packet_proj_dim,
            num_heads=num_query_heads,
            batch_first=True,
        )
        self.packet_queries = nn.Parameter(
            torch.randn(packet_length, packet_proj_dim) * 0.02
        )
        if self.packet_pooling_mode != "simple":
            self.low_rank_pool_dim = min(packet_proj_dim, sender_projection_rank)
            self.low_rank_query_proj = nn.Linear(
                packet_proj_dim,
                self.low_rank_pool_dim,
                bias=False,
            )
            self.low_rank_token_proj = nn.Linear(
                packet_proj_dim,
                self.low_rank_pool_dim,
                bias=False,
            )
            self.low_rank_packet_pooler = nn.MultiheadAttention(
                embed_dim=self.low_rank_pool_dim,
                num_heads=_resolve_attention_heads(
                    self.low_rank_pool_dim,
                    num_query_heads,
                ),
                batch_first=True,
            )
            self.low_rank_output_proj = nn.Linear(
                self.low_rank_pool_dim,
                packet_proj_dim,
                bias=False,
            )
        else:
            self.low_rank_pool_dim = None
            self.low_rank_query_proj = None
            self.low_rank_token_proj = None
            self.low_rank_packet_pooler = None
            self.low_rank_output_proj = None

    def forward(
        self,
        selected_layer_values: dict[int, torch.Tensor],
        layer_weights: torch.Tensor,
        selected_token_indices: torch.Tensor,
        token_scores: torch.Tensor,
        selected_token_positions: torch.Tensor | None = None,
    ) -> PacketEncodingResult:
        available_layers = [
            layer_index
            for layer_index in self.layer_indices
            if layer_index in selected_layer_values
        ]
        if not available_layers:
            raise ValueError("No selected sender layers are available for final_v2 encoding.")
        if layer_weights.shape[0] != len(available_layers):
            raise ValueError(
                "layer_weights must align with the available sender layers. "
                f"len(layer_weights)={layer_weights.shape[0]}, available_layers={available_layers}"
            )

        projected_tokens_by_layer: dict[int, torch.Tensor] = {}
        fused_tokens = None
        for weight, layer_index in zip(layer_weights, available_layers):
            layer_values = selected_layer_values[layer_index]
            projected_tokens = self.input_up_projs[str(layer_index)](
                self.input_down_projs[str(layer_index)](layer_values.unsqueeze(0))
            )
            projected_tokens_by_layer[layer_index] = projected_tokens
            weighted_tokens = weight * projected_tokens
            fused_tokens = weighted_tokens if fused_tokens is None else fused_tokens + weighted_tokens

        if fused_tokens is None:
            raise RuntimeError("Failed to produce fused sender tokens for final_v2 encoding.")

        query_tokens = self.packet_queries.unsqueeze(0)
        if self.sender_ablation_mode == "mean_pooling":
            mean_token = fused_tokens.mean(dim=1, keepdim=True)
            pooled_packet = mean_token.expand(-1, self.packet_length, -1).contiguous()
            pooling_metadata = {
                "packet_pooling_mode": self.packet_pooling_mode,
                "pooling_ablation": "mean_pooling_repeat_slots",
                "pool_rank": None,
                "pool_query_shape": list(query_tokens.shape),
                "pool_value_shape": list(fused_tokens.shape),
            }
        elif self.packet_pooling_mode == "simple":
            pooled_packet, _ = self.packet_pooler(
                query=query_tokens,
                key=fused_tokens,
                value=fused_tokens,
                need_weights=False,
            )
            pooling_metadata = {
                "packet_pooling_mode": self.packet_pooling_mode,
                "pooling_ablation": None,
                "pool_rank": None,
                "pool_query_shape": list(query_tokens.shape),
                "pool_value_shape": list(fused_tokens.shape),
            }
        else:
            if (
                self.low_rank_query_proj is None
                or self.low_rank_token_proj is None
                or self.low_rank_packet_pooler is None
                or self.low_rank_output_proj is None
            ):
                raise RuntimeError(
                    "low_rank_v1 packet pooling modules are not initialized."
                )
            mask = None
            if self.packet_pooling_mode == "segmented_low_rank_v1":
                positions = selected_token_positions
                if positions is None:
                    positions = selected_token_indices
                positions = positions.to(fused_tokens.device)
                count = fused_tokens.shape[1]
                if positions.numel() != count or not count:
                    raise ValueError("Selected positions must align with fused tokens.")
                order = torch.argsort(positions, stable=True)
                fused_tokens_for_pooling = fused_tokens.index_select(1, order)
                groups = min(self.packet_length, count)
                slots = torch.arange(self.packet_length, device=fused_tokens.device)
                segment = slots * groups // self.packet_length
                starts = segment * count // groups
                stops = (segment + 1) * count // groups
                token_positions = torch.arange(count, device=fused_tokens.device)
                mask = ((token_positions[None, :] < starts[:, None])
                        | (token_positions[None, :] >= stops[:, None]))
            else:
                fused_tokens_for_pooling = fused_tokens
            low_rank_queries = self.low_rank_query_proj(query_tokens)
            low_rank_tokens = self.low_rank_token_proj(fused_tokens_for_pooling)
            pooled_low_rank_packet, _ = self.low_rank_packet_pooler(
                query=low_rank_queries,
                key=low_rank_tokens,
                value=low_rank_tokens,
                attn_mask=mask,
                need_weights=False,
            )
            pooled_packet = self.low_rank_output_proj(pooled_low_rank_packet)
            pooling_metadata = {
                "packet_pooling_mode": self.packet_pooling_mode,
                "pooling_ablation": None,
                "pool_rank": self.low_rank_pool_dim,
                "pool_query_shape": list(low_rank_queries.shape),
                "pool_value_shape": list(low_rank_tokens.shape),
            }
        return PacketEncodingResult(
            packet=pooled_packet,
            layer_weights=layer_weights,
            per_layer_packets=projected_tokens_by_layer,
            fused_tokens=fused_tokens,
            selected_token_indices=selected_token_indices,
            token_scores=token_scores,
            metadata={
                **pooling_metadata,
                "available_layers": available_layers,
                "sender_ablation_mode": self.sender_ablation_mode,
                "packet_space": "latent",
                "packet_latent_dim": self.packet_proj_dim,
                "receiver_hidden_size": self.receiver_hidden_size,
                "packet_output_dim": self.packet_proj_dim,
                "fused_token_shape": list(fused_tokens.shape),
                "packet_shape": list(pooled_packet.shape),
            },
        )
