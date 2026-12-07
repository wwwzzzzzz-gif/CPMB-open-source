from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    from cpmb.data.sample_formats import QASample
    from cpmb.modules.packet_types import CPMBPacket
except ImportError:
    sys.path.append(str(Path(__file__).resolve().parents[2]))
    from cpmb.data.sample_formats import QASample
    from cpmb.modules.packet_types import CPMBPacket


def preview_text(text: str, limit: int = 240) -> str:
    return text[:limit].replace("\n", " ")


def compute_packet_mean(packet: CPMBPacket) -> float:
    total = 0.0
    count = 0
    for row in packet.payload:
        for value in row:
            total += value
            count += 1
    if count == 0:
        return 0.0
    return total / count


def build_receiver_prompt_from_packet(
    question: str,
    packet: CPMBPacket,
    packet_mean: float,
) -> str:
    metadata = packet.metadata
    payload_preview = packet.payload_preview()
    return (
        f"Question:\n{question.strip()}\n\n"
        "CPMB Packet Summary:\n"
        f"- packet_length: {packet.num_packet_tokens}\n"
        f"- packet_dim: {packet.packet_dim}\n"
        f"- vcache_selected_layer: {metadata.get('sender_vcache_selected_layer')}\n"
        f"- vcache_sequence_length: {metadata.get('sender_vcache_sequence_length')}\n"
        f"- compression_strategy: {metadata.get('compression_strategy')}\n"
        f"- packet_mean: {packet_mean:.6f}\n"
        f"- payload_preview: {payload_preview}\n\n"
        "Answer:\n"
    )


@dataclass(frozen=True)
class ReceiverPacketView:
    sample_id: str
    question: str
    packet_length: int
    packet_dim: int
    packet_mean: float
    packet_payload_preview: list[list[float]]
    receiver_prompt_text: str
    receiver_view_text: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "question": self.question,
            "packet_length": self.packet_length,
            "packet_dim": self.packet_dim,
            "packet_mean": self.packet_mean,
            "packet_payload_preview": self.packet_payload_preview,
            "receiver_prompt_text": self.receiver_prompt_text,
            "receiver_view_text": self.receiver_view_text,
            "metadata": self.metadata,
        }


@dataclass(frozen=True)
class ReceiverInjectionView:
    sample_id: str
    receiver_prompt_text: str
    receiver_view_text: str
    receiver_hidden_size: int
    inject_layer_index: int
    projected_packet_shape: tuple[int, int]
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "receiver_prompt_text": self.receiver_prompt_text,
            "receiver_view_text": self.receiver_view_text,
            "receiver_hidden_size": self.receiver_hidden_size,
            "inject_layer_index": self.inject_layer_index,
            "projected_packet_shape": self.projected_packet_shape,
            "metadata": self.metadata,
        }


def build_receiver_injection_prompt(question: str) -> str:
    return f"Question:\n{question.strip()}\n\nAnswer:\n"


def build_receiver_injection_view(
    sample: QASample,
    packet: CPMBPacket,
    receiver_hidden_size: int,
    inject_layer_index: int,
    projected_packet_shape: tuple[int, int],
    projector_method: str,
    injection_strategy: str,
) -> ReceiverInjectionView:
    receiver_prompt_text = build_receiver_injection_prompt(sample.question)
    receiver_view_text = (
        f"Question: {sample.question.strip()}\n"
        f"Packet length: {packet.num_packet_tokens}\n"
        f"Packet dim: {packet.packet_dim}\n"
        f"Receiver hidden size: {receiver_hidden_size}\n"
        f"Inject layer index: {inject_layer_index}\n"
        f"Projected packet shape: {projected_packet_shape}\n"
        f"Projector method: {projector_method}\n"
        f"Injection strategy: {injection_strategy}\n"
        f"Payload preview: {packet.payload_preview()}"
    )
    return ReceiverInjectionView(
        sample_id=sample.id,
        receiver_prompt_text=receiver_prompt_text,
        receiver_view_text=receiver_view_text,
        receiver_hidden_size=receiver_hidden_size,
        inject_layer_index=inject_layer_index,
        projected_packet_shape=projected_packet_shape,
        metadata={
            "projector_method": projector_method,
            "injection_strategy": injection_strategy,
        },
    )


def adapt_packet_for_receiver(
    sample: QASample,
    packet: CPMBPacket,
) -> ReceiverPacketView:
    packet_mean = round(compute_packet_mean(packet), 6)
    payload_preview = packet.payload_preview()
    receiver_prompt_text = build_receiver_prompt_from_packet(
        question=sample.question,
        packet=packet,
        packet_mean=packet_mean,
    )
    receiver_view_text = (
        f"Question: {sample.question.strip()}\n"
        f"Packet length: {packet.num_packet_tokens}\n"
        f"Packet dim: {packet.packet_dim}\n"
        f"Packet mean: {packet_mean:.6f}\n"
        f"Vcache layer: {packet.metadata.get('sender_vcache_selected_layer')}\n"
        f"Compression: {packet.metadata.get('compression_strategy')}\n"
        f"Payload preview: {payload_preview}"
    )

    return ReceiverPacketView(
        sample_id=sample.id,
        question=preview_text(sample.question),
        packet_length=packet.num_packet_tokens,
        packet_dim=packet.packet_dim,
        packet_mean=packet_mean,
        packet_payload_preview=payload_preview,
        receiver_prompt_text=receiver_prompt_text,
        receiver_view_text=receiver_view_text,
        metadata={
            "adapter": "vcache_debug_summary_prompt",
        },
    )
