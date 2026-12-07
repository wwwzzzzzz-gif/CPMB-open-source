from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F


def _safe_standardize(values: torch.Tensor) -> torch.Tensor:
    if values.numel() == 0:
        return values
    mean = values.mean()
    std = values.std(unbiased=False)
    if torch.isclose(std, torch.zeros((), device=values.device, dtype=values.dtype)):
        return values - mean
    return (values - mean) / (std + 1e-6)


@dataclass(frozen=True)
class LayerReweightConfig:
    eta_v: float
    eta_k: float
    eta_d: float


@dataclass(frozen=True)
class LayerReweightResult:
    layer_indices: list[int]
    layer_weights: torch.Tensor
    raw_scores: torch.Tensor
    metadata: dict[str, Any]


class SampleAwareLayerReweighter:
    """
    First final_v2 layer reweight module.

    This is sample-aware because the layer weights are recomputed from the
    currently selected tokens of the current sample, rather than using one
    global learned layer logit vector.
    """

    def __init__(self, config: LayerReweightConfig) -> None:
        self.config = config

    def reweight(
        self,
        selected_layer_values: dict[int, torch.Tensor],
        selected_layer_keys: dict[int, torch.Tensor],
    ) -> LayerReweightResult:
        layer_indices = sorted(selected_layer_values.keys())
        if not layer_indices:
            raise ValueError("selected_layer_values must not be empty.")

        value_strengths = []
        key_strengths = []
        key_dispersions = []
        raw_value_strengths = []
        raw_key_strengths = []
        raw_key_dispersions = []
        for layer_index in layer_indices:
            layer_values = selected_layer_values[layer_index].float()
            value_strength = layer_values.norm(dim=-1).mean()
            value_strengths.append(value_strength)
            raw_value_strengths.append(float(value_strength.detach().cpu().item()))

            layer_keys = selected_layer_keys.get(layer_index)
            if layer_keys is not None:
                layer_keys = layer_keys.float()
                key_strength = layer_keys.norm(dim=-1).mean()
                centered_keys = layer_keys - layer_keys.mean(dim=0, keepdim=True)
                key_dispersion = centered_keys.pow(2).sum(dim=-1).mean()
                key_strengths.append(key_strength)
                key_dispersions.append(key_dispersion)
                raw_key_strengths.append(float(key_strength.detach().cpu().item()))
                raw_key_dispersions.append(float(key_dispersion.detach().cpu().item()))
            else:
                zero = torch.zeros((), device=layer_values.device, dtype=layer_values.dtype)
                key_strengths.append(zero)
                key_dispersions.append(zero)
                raw_key_strengths.append(0.0)
                raw_key_dispersions.append(0.0)

        value_strength_tensor = _safe_standardize(torch.stack(value_strengths))
        key_strength_tensor = _safe_standardize(torch.stack(key_strengths))
        key_dispersion_tensor = _safe_standardize(torch.stack(key_dispersions))
        raw_scores = (
            self.config.eta_v * value_strength_tensor
            + self.config.eta_k * key_strength_tensor
            + self.config.eta_d * key_dispersion_tensor
        )
        layer_weights = torch.softmax(raw_scores, dim=0)
        return LayerReweightResult(
            layer_indices=layer_indices,
            layer_weights=layer_weights,
            raw_scores=raw_scores,
            metadata={
                "layer_indices": layer_indices,
                "layer_weights": layer_weights.detach().cpu().tolist(),
                "raw_scores": raw_scores.detach().cpu().tolist(),
                "raw_value_strengths": raw_value_strengths,
                "raw_key_strengths": raw_key_strengths,
                "raw_key_dispersions": raw_key_dispersions,
                "value_strengths": value_strength_tensor.detach().cpu().tolist(),
                "key_strengths": key_strength_tensor.detach().cpu().tolist(),
                "key_dispersions": key_dispersion_tensor.detach().cpu().tolist(),
            },
        )
