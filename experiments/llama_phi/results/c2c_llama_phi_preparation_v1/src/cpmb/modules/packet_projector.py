from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

try:
    from cpmb.modules.packet_types import CPMBPacket
except ImportError:
    sys.path.append(str(Path(__file__).resolve().parents[2]))
    from cpmb.modules.packet_types import CPMBPacket


@dataclass(frozen=True)
class ProjectedPacket:
    tensor: object
    original_shape: tuple[int, int]
    projected_shape: tuple[int, int]
    receiver_hidden_size: int
    projector_method: str
    resize_mode: str


def packet_payload_to_tensor(
    packet: CPMBPacket,
    device: str,
    dtype: object,
) -> object:
    try:
        import torch
    except ImportError as exc:
        raise ImportError("torch is required for packet projection.") from exc

    if not packet.payload:
        raise ValueError("Packet payload is empty.")

    return torch.tensor(
        packet.payload,
        dtype=dtype,
        device=device,
    )


def project_packet_to_receiver_hidden_size(
    packet: CPMBPacket,
    receiver_hidden_size: int,
    device: str,
    dtype: object,
) -> ProjectedPacket:
    try:
        import torch
    except ImportError as exc:
        raise ImportError("torch is required for packet projection.") from exc

    if receiver_hidden_size <= 0:
        raise ValueError("receiver_hidden_size must be a positive integer.")

    payload_tensor = packet_payload_to_tensor(
        packet=packet,
        device=device,
        dtype=dtype,
    )
    packet_length, packet_dim = payload_tensor.shape

    if packet_dim == receiver_hidden_size:
        projected = payload_tensor
        resize_mode = "identity"
    elif packet_dim > receiver_hidden_size:
        projected = payload_tensor[:, :receiver_hidden_size]
        resize_mode = "truncate"
    else:
        pad_width = receiver_hidden_size - packet_dim
        padding = torch.zeros(
            (packet_length, pad_width),
            dtype=payload_tensor.dtype,
            device=payload_tensor.device,
        )
        projected = torch.cat([payload_tensor, padding], dim=1)
        resize_mode = "zero_pad"

    return ProjectedPacket(
        tensor=projected,
        original_shape=(packet_length, packet_dim),
        projected_shape=(int(projected.shape[0]), int(projected.shape[1])),
        receiver_hidden_size=receiver_hidden_size,
        projector_method="truncate_or_zero_pad",
        resize_mode=resize_mode,
    )


def reduce_projected_packet_mean(projected_packet: ProjectedPacket) -> object:
    return projected_packet.tensor.mean(dim=0, keepdim=True).unsqueeze(1)
