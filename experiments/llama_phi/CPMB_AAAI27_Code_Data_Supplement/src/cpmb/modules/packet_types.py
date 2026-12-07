from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class CPMBPacket:
    sample_id: str
    sender_text_preview: str
    num_packet_tokens: int
    packet_dim: int
    payload: list[list[float]]
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def payload_shape(self) -> tuple[int, int]:
        rows = len(self.payload)
        cols = len(self.payload[0]) if self.payload else 0
        return rows, cols

    def payload_preview(
        self,
        max_rows: int = 2,
        max_cols: int = 4,
    ) -> list[list[float]]:
        preview_rows: list[list[float]] = []
        for row in self.payload[:max_rows]:
            preview_rows.append(row[:max_cols])
        return preview_rows

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "sender_text_preview": self.sender_text_preview,
            "num_packet_tokens": self.num_packet_tokens,
            "packet_dim": self.packet_dim,
            "payload_shape": self.payload_shape,
            "metadata": self.metadata,
        }


@dataclass(frozen=True)
class CPMBPacketTensor:
    sample_id: str
    packet: object
    sender_layer_indices: list[int]
    packet_length: int
    packet_dim: int
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def packet_space(self) -> str:
        return str(self.metadata.get("packet_space", "receiver_hidden"))

    @property
    def packet_latent_dim(self) -> int | None:
        latent_dim = self.metadata.get("packet_latent_dim")
        if latent_dim is None and self.packet_space == "latent":
            return int(self.packet_dim)
        if latent_dim is None:
            return None
        return int(latent_dim)


@dataclass(frozen=True)
class CachedSenderState:
    sample_id: str
    layer_values: dict[int, object]
    layer_keys: dict[int, object] = field(default_factory=dict)
    token_positions: object | None = None
    token_ids: object | None = None
    question_key_summaries: dict[int, object] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def cache_version(self) -> str:
        return str(self.metadata.get("cache_version", "v1"))

    @property
    def sender_layer_indices(self) -> list[int]:
        metadata_layer_indices = self.metadata.get("sender_layer_indices")
        if isinstance(metadata_layer_indices, list) and metadata_layer_indices:
            return [int(layer_index) for layer_index in metadata_layer_indices]
        return sorted(int(layer_index) for layer_index in self.layer_values.keys())
