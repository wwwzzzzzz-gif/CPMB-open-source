from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class C2CFuserOutput:
    key: torch.Tensor
    value: torch.Tensor
    metrics: dict[str, torch.Tensor]


class LowRankLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, rank: int) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError("rank must be positive for LowRankLinear.")
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.rank = int(rank)
        self.down = nn.Linear(self.in_features, self.rank, bias=False)
        self.up = nn.Linear(self.rank, self.out_features, bias=True)

    @property
    def weight(self) -> torch.Tensor:
        return self.up.weight

    def forward(self, input_tensor: torch.Tensor) -> torch.Tensor:
        return self.up(self.down(input_tensor))


def build_fuser_linear(
    in_features: int,
    out_features: int,
    fuser_rank: int | None,
) -> nn.Module:
    if fuser_rank is not None and int(fuser_rank) > 0:
        return LowRankLinear(in_features, out_features, int(fuser_rank))
    return nn.Linear(in_features, out_features)


class C2CLayerFuser(nn.Module):
    """
    Project + fuse + gate block for one receiver attention layer.

    Inputs are flattened K/V projections with shape [batch, seq_len, dim].
    """

    def __init__(
        self,
        *,
        sender_key_dim: int,
        sender_value_dim: int,
        receiver_key_dim: int,
        receiver_value_dim: int,
        gate_init: float = -3.0,
        fuser_rank: int | None = None,
        normalize_kv: bool = False,
    ) -> None:
        super().__init__()
        for name, value in {
            "sender_key_dim": sender_key_dim,
            "sender_value_dim": sender_value_dim,
            "receiver_key_dim": receiver_key_dim,
            "receiver_value_dim": receiver_value_dim,
        }.items():
            if value <= 0:
                raise ValueError(f"{name} must be positive.")

        self.sender_key_dim = int(sender_key_dim)
        self.sender_value_dim = int(sender_value_dim)
        self.receiver_key_dim = int(receiver_key_dim)
        self.receiver_value_dim = int(receiver_value_dim)
        self.fuser_rank = (
            int(fuser_rank) if fuser_rank is not None and int(fuser_rank) > 0 else -1
        )
        self.normalize_kv = bool(normalize_kv)

        self.project_key = build_fuser_linear(
            self.sender_key_dim,
            self.receiver_key_dim,
            self.fuser_rank,
        )
        self.project_value = build_fuser_linear(
            self.sender_value_dim,
            self.receiver_value_dim,
            self.fuser_rank,
        )
        self.fuse_key = nn.Sequential(
            build_fuser_linear(
                self.receiver_key_dim * 2,
                self.receiver_key_dim,
                self.fuser_rank,
            ),
            nn.GELU(),
            build_fuser_linear(
                self.receiver_key_dim,
                self.receiver_key_dim,
                self.fuser_rank,
            ),
        )
        self.fuse_value = nn.Sequential(
            build_fuser_linear(
                self.receiver_value_dim * 2,
                self.receiver_value_dim,
                self.fuser_rank,
            ),
            nn.GELU(),
            build_fuser_linear(
                self.receiver_value_dim,
                self.receiver_value_dim,
                self.fuser_rank,
            ),
        )
        self.gate_key_logit = nn.Parameter(torch.tensor(float(gate_init)))
        self.gate_value_logit = nn.Parameter(torch.tensor(float(gate_init)))

    def _to_weight_dtype(self, tensor: torch.Tensor, module: nn.Module) -> torch.Tensor:
        weight = getattr(module, "weight", None)
        if weight is None:
            first_parameter = next(module.parameters(), None)
            if first_parameter is not None:
                return tensor.to(
                    device=first_parameter.device,
                    dtype=first_parameter.dtype,
                )
            return tensor
        return tensor.to(device=weight.device, dtype=weight.dtype)

    def _apply_mask(
        self,
        delta: torch.Tensor,
        sender_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        if sender_mask is None:
            return delta
        mask = sender_mask.to(device=delta.device, dtype=delta.dtype).unsqueeze(-1)
        return delta * mask

    def _normalize_last_dim(self, tensor: torch.Tensor) -> torch.Tensor:
        if not self.normalize_kv:
            return tensor
        return F.layer_norm(tensor, (int(tensor.shape[-1]),))

    def _resolve_gate(
        self,
        gate_logit: torch.Tensor,
        force_gate: float | None,
        receiver_tensor: torch.Tensor,
    ) -> torch.Tensor:
        if force_gate is None:
            gate = torch.sigmoid(gate_logit)
        else:
            gate = torch.as_tensor(
                float(force_gate),
                device=receiver_tensor.device,
                dtype=receiver_tensor.dtype,
            )
        return gate.to(device=receiver_tensor.device, dtype=receiver_tensor.dtype)

    def forward_flat(
        self,
        *,
        receiver_key: torch.Tensor,
        receiver_value: torch.Tensor,
        sender_key: torch.Tensor,
        sender_value: torch.Tensor,
        sender_mask: torch.Tensor | None = None,
        disable_fusion: bool = False,
        force_gate: float | None = None,
    ) -> C2CFuserOutput:
        fused_key, key_metrics = self.fuse_key_flat(
            receiver_key=receiver_key,
            sender_key=sender_key,
            sender_mask=sender_mask,
            disable_fusion=disable_fusion,
            force_gate=force_gate,
        )
        fused_value, value_metrics = self.fuse_value_flat(
            receiver_value=receiver_value,
            sender_value=sender_value,
            sender_mask=sender_mask,
            disable_fusion=disable_fusion,
            force_gate=force_gate,
        )
        return C2CFuserOutput(
            key=fused_key,
            value=fused_value,
            metrics={**key_metrics, **value_metrics},
        )

    def fuse_key_flat(
        self,
        *,
        receiver_key: torch.Tensor,
        sender_key: torch.Tensor,
        sender_mask: torch.Tensor | None = None,
        disable_fusion: bool = False,
        force_gate: float | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if receiver_key.ndim != 3 or sender_key.ndim != 3:
            raise RuntimeError("key tensors must have shape [batch, seq, dim].")
        if receiver_key.shape[:2] != sender_key.shape[:2]:
            raise RuntimeError(
                "receiver_key and sender_key must share [batch, seq] shape; "
                f"receiver={list(receiver_key.shape)}, sender={list(sender_key.shape)}"
            )
        if disable_fusion:
            zero = receiver_key.new_zeros(())
            return receiver_key, {"gate_k_mean": zero, "delta_k_rms": zero}

        original_device = receiver_key.device
        original_dtype = receiver_key.dtype
        residual_receiver_key = self._to_weight_dtype(receiver_key, self.project_key)
        work_receiver_key = self._normalize_last_dim(residual_receiver_key)
        work_sender_key = self._normalize_last_dim(
            self._to_weight_dtype(sender_key, self.project_key)
        )
        projected_key = self._normalize_last_dim(self.project_key(work_sender_key))
        delta_key = self.fuse_key(torch.cat([work_receiver_key, projected_key], dim=-1))
        delta_key = self._normalize_last_dim(delta_key)
        delta_key = self._apply_mask(delta_key, sender_mask)
        gate_key = self._resolve_gate(self.gate_key_logit, force_gate, work_receiver_key)
        fused_key = residual_receiver_key + gate_key * delta_key
        return fused_key.to(device=original_device, dtype=original_dtype), {
            "gate_k_mean": gate_key.float(),
            "delta_k_rms": delta_key.float().pow(2).mean().sqrt(),
        }

    def fuse_value_flat(
        self,
        *,
        receiver_value: torch.Tensor,
        sender_value: torch.Tensor,
        sender_mask: torch.Tensor | None = None,
        disable_fusion: bool = False,
        force_gate: float | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if receiver_value.ndim != 3 or sender_value.ndim != 3:
            raise RuntimeError("value tensors must have shape [batch, seq, dim].")
        if receiver_value.shape[:2] != sender_value.shape[:2]:
            raise RuntimeError(
                "receiver_value and sender_value must share [batch, seq] shape; "
                f"receiver={list(receiver_value.shape)}, sender={list(sender_value.shape)}"
            )
        if disable_fusion:
            zero = receiver_value.new_zeros(())
            return receiver_value, {"gate_v_mean": zero, "delta_v_rms": zero}

        original_device = receiver_value.device
        original_dtype = receiver_value.dtype
        residual_receiver_value = self._to_weight_dtype(
            receiver_value, self.project_value
        )
        work_receiver_value = self._normalize_last_dim(residual_receiver_value)
        work_sender_value = self._normalize_last_dim(
            self._to_weight_dtype(sender_value, self.project_value)
        )
        projected_value = self._normalize_last_dim(
            self.project_value(work_sender_value)
        )
        delta_value = self.fuse_value(
            torch.cat([work_receiver_value, projected_value], dim=-1)
        )
        delta_value = self._normalize_last_dim(delta_value)
        delta_value = self._apply_mask(delta_value, sender_mask)
        gate_value = self._resolve_gate(
            self.gate_value_logit,
            force_gate,
            work_receiver_value,
        )
        fused_value = residual_receiver_value + gate_value * delta_value
        return fused_value.to(device=original_device, dtype=original_dtype), {
            "gate_v_mean": gate_value.float(),
            "delta_v_rms": delta_value.float().pow(2).mean().sqrt(),
        }


class _ResidualMLPBlock(nn.Module):
    def __init__(self, hidden_dim: int, intermediate_dim: int, dropout: float) -> None:
        super().__init__()
        self.norm = nn.RMSNorm(hidden_dim, eps=1e-6)
        self.up = nn.Linear(hidden_dim, intermediate_dim, bias=False)
        self.down = nn.Linear(intermediate_dim, hidden_dim, bias=False)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        hidden = self.down(F.gelu(self.up(self.norm(tensor))))
        return tensor + self.dropout(hidden)


class C2CProjectorLayerFuser(nn.Module):
    """Target-aware C2C K/V projector for one receiver layer."""

    def __init__(
        self,
        *,
        sender_key_dim: int,
        sender_value_dim: int,
        receiver_key_dim: int,
        receiver_value_dim: int,
        receiver_num_key_value_heads: int,
        hidden_dim: int = 256,
        intermediate_dim: int = 256,
        dropout: float = 0.1,
        gate_init: float = 0.1,
        initial_temperature: float = 1.0,
        final_temperature: float = 0.05,
        anneal_steps: int = 2000,
        normalize_kv: bool = True,
    ) -> None:
        super().__init__()
        if hidden_dim <= 0 or intermediate_dim <= 0:
            raise ValueError("C2C projector hidden dimensions must be positive.")
        if receiver_num_key_value_heads <= 0:
            raise ValueError("receiver_num_key_value_heads must be positive.")
        if receiver_key_dim % receiver_num_key_value_heads != 0:
            raise ValueError("receiver key dim must divide evenly across KV heads.")
        if receiver_value_dim % receiver_num_key_value_heads != 0:
            raise ValueError("receiver value dim must divide evenly across KV heads.")

        self.receiver_num_key_value_heads = int(receiver_num_key_value_heads)
        self.normalize_kv = bool(normalize_kv)
        self.anneal_steps = max(int(anneal_steps), 1)
        self.initial_temperature = float(initial_temperature)
        self.final_temperature = float(final_temperature)
        self.key_in = nn.Linear(sender_key_dim + receiver_key_dim, hidden_dim)
        self.value_in = nn.Linear(sender_value_dim + receiver_value_dim, hidden_dim)
        self.key_common = _ResidualMLPBlock(hidden_dim, intermediate_dim, dropout)
        self.value_common = _ResidualMLPBlock(hidden_dim, intermediate_dim, dropout)
        self.key_projector = _ResidualMLPBlock(hidden_dim, intermediate_dim, dropout)
        self.value_projector = _ResidualMLPBlock(hidden_dim, intermediate_dim, dropout)
        self.key_scalar = _ResidualMLPBlock(hidden_dim, hidden_dim, dropout)
        self.value_scalar = _ResidualMLPBlock(hidden_dim, hidden_dim, dropout)
        self.key_out = nn.Linear(hidden_dim, receiver_key_dim)
        self.value_out = nn.Linear(hidden_dim, receiver_value_dim)
        self.key_scalar_head = nn.Linear(hidden_dim, self.receiver_num_key_value_heads)
        self.value_scalar_head = nn.Linear(hidden_dim, self.receiver_num_key_value_heads)
        self.gate_key_logit = nn.Parameter(torch.tensor(float(gate_init)))
        self.gate_value_logit = nn.Parameter(torch.tensor(float(gate_init)))
        self.register_buffer("gate_temperature", torch.tensor(float(initial_temperature)))

    def update_temperature(self, step: int) -> None:
        ratio = min(max(float(step), 0.0) / self.anneal_steps, 1.0)
        temperature = self.initial_temperature * (
            self.final_temperature / self.initial_temperature
        ) ** ratio
        self.gate_temperature.fill_(temperature)

    def _normalize(self, tensor: torch.Tensor) -> torch.Tensor:
        if not self.normalize_kv:
            return tensor
        return F.layer_norm(tensor, (int(tensor.shape[-1]),))

    def _gate(
        self,
        gate_logit: torch.Tensor,
        reference: torch.Tensor,
        force_gate: float | None,
    ) -> torch.Tensor:
        if force_gate is not None:
            return reference.new_tensor(float(force_gate))
        if self.training:
            uniform = torch.rand((), device=gate_logit.device, dtype=gate_logit.dtype)
            uniform = uniform.clamp_(1e-6, 1.0 - 1e-6)
            gumbel = -torch.log(-torch.log(uniform))
            gate = torch.sigmoid((gate_logit + gumbel) / self.gate_temperature)
        else:
            # Continuous evaluation avoids an all-off gate at logit == 0 when
            # adapting the official hard-gate design to a small QA dataset.
            gate = torch.sigmoid(gate_logit)
        return gate.to(reference)

    def _fuse_stream(
        self,
        *,
        receiver: torch.Tensor,
        sender: torch.Tensor,
        sender_mask: torch.Tensor | None,
        input_layer: nn.Linear,
        common_layer: nn.Module,
        projector_layer: nn.Module,
        scalar_layer: nn.Module,
        output_layer: nn.Linear,
        scalar_head: nn.Linear,
        gate_logit: torch.Tensor,
        disable_fusion: bool,
        force_gate: float | None,
        metric_prefix: str,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if receiver.ndim != 3 or sender.ndim != 3:
            raise RuntimeError("C2C projector tensors must be [batch, seq, dim].")
        if receiver.shape[:2] != sender.shape[:2]:
            raise RuntimeError("C2C source and target must share batch/sequence shape.")
        if disable_fusion:
            zero = receiver.new_zeros(())
            return receiver, {
                f"gate_{metric_prefix}_mean": zero,
                f"delta_{metric_prefix}_rms": zero,
            }

        parameter = next(input_layer.parameters())
        target = receiver.to(device=parameter.device, dtype=parameter.dtype)
        source = sender.to(device=parameter.device, dtype=parameter.dtype)
        hidden = input_layer(
            torch.cat([self._normalize(source), self._normalize(target)], dim=-1)
        )
        hidden = common_layer(hidden)
        projected = self._normalize(output_layer(projector_layer(hidden)))
        head_weight = torch.sigmoid(scalar_head(scalar_layer(hidden)))
        head_width = int(projected.shape[-1]) // self.receiver_num_key_value_heads
        weight = head_weight.repeat_interleave(head_width, dim=-1)
        gate = self._gate(gate_logit, target, force_gate)
        delta = gate * weight * projected
        if sender_mask is not None:
            delta = delta * sender_mask.to(delta).unsqueeze(-1)
        fused = target + delta
        return fused.to(device=receiver.device, dtype=receiver.dtype), {
            f"gate_{metric_prefix}_mean": gate.float(),
            f"delta_{metric_prefix}_rms": delta.float().pow(2).mean().sqrt(),
        }

    def forward_flat(
        self,
        *,
        receiver_key: torch.Tensor,
        receiver_value: torch.Tensor,
        sender_key: torch.Tensor,
        sender_value: torch.Tensor,
        sender_mask: torch.Tensor | None = None,
        disable_fusion: bool = False,
        force_gate: float | None = None,
    ) -> C2CFuserOutput:
        key, key_metrics = self.fuse_key_flat(
            receiver_key=receiver_key,
            sender_key=sender_key,
            sender_mask=sender_mask,
            disable_fusion=disable_fusion,
            force_gate=force_gate,
        )
        value, value_metrics = self.fuse_value_flat(
            receiver_value=receiver_value,
            sender_value=sender_value,
            sender_mask=sender_mask,
            disable_fusion=disable_fusion,
            force_gate=force_gate,
        )
        return C2CFuserOutput(key=key, value=value, metrics={**key_metrics, **value_metrics})

    def fuse_key_flat(self, **kwargs: Any) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        return self._fuse_stream(
            receiver=kwargs["receiver_key"],
            sender=kwargs["sender_key"],
            sender_mask=kwargs.get("sender_mask"),
            input_layer=self.key_in,
            common_layer=self.key_common,
            projector_layer=self.key_projector,
            scalar_layer=self.key_scalar,
            output_layer=self.key_out,
            scalar_head=self.key_scalar_head,
            gate_logit=self.gate_key_logit,
            disable_fusion=bool(kwargs.get("disable_fusion", False)),
            force_gate=kwargs.get("force_gate"),
            metric_prefix="k",
        )

    def fuse_value_flat(self, **kwargs: Any) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        return self._fuse_stream(
            receiver=kwargs["receiver_value"],
            sender=kwargs["sender_value"],
            sender_mask=kwargs.get("sender_mask"),
            input_layer=self.value_in,
            common_layer=self.value_common,
            projector_layer=self.value_projector,
            scalar_layer=self.value_scalar,
            output_layer=self.value_out,
            scalar_head=self.value_scalar_head,
            gate_logit=self.gate_value_logit,
            disable_fusion=bool(kwargs.get("disable_fusion", False)),
            force_gate=kwargs.get("force_gate"),
            metric_prefix="v",
        )


class C2CFuser(nn.Module):
    def __init__(
        self,
        layer_specs: dict[int, dict[str, int]],
        *,
        gate_init: float = -3.0,
        fuser_rank: int | None = None,
        normalize_kv: bool = False,
        fuser_type: str = "legacy_low_rank",
        projector_hidden_dim: int = 256,
        projector_intermediate_dim: int = 256,
        projector_dropout: float = 0.1,
        gate_initial_temperature: float = 1.0,
        gate_final_temperature: float = 0.05,
        gate_anneal_steps: int = 2000,
    ) -> None:
        super().__init__()
        self.layer_specs = {int(layer): dict(spec) for layer, spec in layer_specs.items()}
        self.fuser_rank = (
            int(fuser_rank) if fuser_rank is not None and int(fuser_rank) > 0 else -1
        )
        self.normalize_kv = bool(normalize_kv)
        self.fuser_type = str(fuser_type)
        if self.fuser_type not in {"legacy_low_rank", "official_mlp"}:
            raise ValueError("fuser_type must be legacy_low_rank or official_mlp.")
        self.projector_hidden_dim = int(projector_hidden_dim)
        self.projector_intermediate_dim = int(projector_intermediate_dim)
        self.layers = nn.ModuleDict(
            {
                str(layer): (
                    C2CProjectorLayerFuser(
                        sender_key_dim=spec["sender_key_dim"],
                        sender_value_dim=spec["sender_value_dim"],
                        receiver_key_dim=spec["receiver_key_dim"],
                        receiver_value_dim=spec["receiver_value_dim"],
                        receiver_num_key_value_heads=spec[
                            "receiver_num_key_value_heads"
                        ],
                        hidden_dim=self.projector_hidden_dim,
                        intermediate_dim=self.projector_intermediate_dim,
                        dropout=projector_dropout,
                        gate_init=gate_init,
                        initial_temperature=gate_initial_temperature,
                        final_temperature=gate_final_temperature,
                        anneal_steps=gate_anneal_steps,
                        normalize_kv=self.normalize_kv,
                    )
                    if self.fuser_type == "official_mlp"
                    else C2CLayerFuser(
                        sender_key_dim=spec["sender_key_dim"],
                        sender_value_dim=spec["sender_value_dim"],
                        receiver_key_dim=spec["receiver_key_dim"],
                        receiver_value_dim=spec["receiver_value_dim"],
                        gate_init=gate_init,
                        fuser_rank=self.fuser_rank,
                        normalize_kv=self.normalize_kv,
                    )
                )
                for layer, spec in self.layer_specs.items()
            }
        )

    def forward_layer(self, layer_index: int, **kwargs: Any) -> C2CFuserOutput:
        return self.layers[str(int(layer_index))].forward_flat(**kwargs)

    def fuse_key_layer(
        self,
        layer_index: int,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        return self.layers[str(int(layer_index))].fuse_key_flat(**kwargs)

    def fuse_value_layer(
        self,
        layer_index: int,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        return self.layers[str(int(layer_index))].fuse_value_flat(**kwargs)

    def gate_summary(self) -> dict[int, dict[str, float]]:
        summary: dict[int, dict[str, float]] = {}
        for layer_name, fuser in self.layers.items():
            summary[int(layer_name)] = {
                "gate_k_mean": float(
                    torch.sigmoid(fuser.gate_key_logit).detach().cpu().item()
                ),
                "gate_v_mean": float(
                    torch.sigmoid(fuser.gate_value_logit).detach().cpu().item()
                ),
            }
        return summary

    def update_temperature(self, step: int) -> None:
        for fuser in self.layers.values():
            update = getattr(fuser, "update_temperature", None)
            if update is not None:
                update(step)

    def trainable_parameters(self) -> list[nn.Parameter]:
        return [parameter for parameter in self.parameters() if parameter.requires_grad]
