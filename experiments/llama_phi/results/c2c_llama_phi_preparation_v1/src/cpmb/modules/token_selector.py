from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Any

import torch
import torch.nn.functional as F

from cpmb.modules.packet_types import CachedSenderState


def _safe_standardize(values: torch.Tensor) -> torch.Tensor:
    if values.numel() == 0:
        return values
    mean = values.mean()
    std = values.std(unbiased=False)
    if torch.isclose(std, torch.zeros((), device=values.device, dtype=values.dtype)):
        return values - mean
    return (values - mean) / (std + 1e-6)


def _local_redundancy_score(features: torch.Tensor, radius: int) -> torch.Tensor:
    if radius <= 0 or features.shape[0] <= 1:
        return torch.zeros(features.shape[0], device=features.device, dtype=features.dtype)

    normalized = F.normalize(features.float(), dim=-1)
    scores = torch.zeros(features.shape[0], device=features.device, dtype=normalized.dtype)
    counts = torch.zeros(features.shape[0], device=features.device, dtype=normalized.dtype)

    for offset in range(1, radius + 1):
        if offset >= normalized.shape[0]:
            break
        cos_values = (normalized[:-offset] * normalized[offset:]).sum(dim=-1)
        scores[:-offset] += cos_values
        scores[offset:] += cos_values
        counts[:-offset] += 1.0
        counts[offset:] += 1.0

    counts = torch.clamp(counts, min=1.0)
    return scores / counts


@dataclass(frozen=True)
class TokenSelectorConfig:
    t_sel: int
    t_cand: int
    window_size: int
    per_window_quota: int
    redundancy_radius: int
    tau_red: float
    lambda_v: float
    lambda_q: float
    lambda_r: float
    sender_ablation_mode: str = "full"
    sender_ablation_seed: int = 42


@dataclass(frozen=True)
class TokenSelectionResult:
    candidate_layer_indices: list[int]
    selected_token_indices: torch.Tensor
    candidate_token_indices: torch.Tensor
    aggregate_scores: torch.Tensor
    v_scores: torch.Tensor
    q_scores: torch.Tensor
    redundancy_scores: torch.Tensor
    metadata: dict[str, Any]


class FinalV2TokenSelector:
    """
    First runnable final-path token selector.

    This is intentionally rule-based for the first final_v2 integration:
    - candidate layer pool comes from configured sender layers
    - V strength, K relevance, and local redundancy are all computed per sample
    - segmented coverage + global fill + redundancy-aware selection are wired in
    """

    def __init__(self, config: TokenSelectorConfig) -> None:
        if config.t_sel <= 0 or config.t_cand <= 0:
            raise ValueError("t_sel and t_cand must be positive.")
        if config.t_cand < config.t_sel:
            raise ValueError("t_cand must be >= t_sel.")
        if config.window_size <= 0 or config.per_window_quota <= 0:
            raise ValueError("window_size and per_window_quota must be positive.")
        if config.tau_red <= -1.0 or config.tau_red > 1.0:
            raise ValueError("tau_red must be in (-1, 1].")
        if config.sender_ablation_mode not in {
            "full",
            "random_token",
            "v_norm_only",
            "k_relevance_only",
            "no_k_guided",
            "no_redundancy_removal",
            "no_cross_layer_fusion",
            "mean_pooling",
        }:
            raise ValueError(
                "sender_ablation_mode must be one of: full, random_token, "
                "v_norm_only, k_relevance_only, no_k_guided, "
                "no_redundancy_removal, no_cross_layer_fusion, mean_pooling"
            )
        self.config = config

    def _sample_seed(self, sample_id: str) -> int:
        digest = hashlib.sha256(str(sample_id).encode("utf-8")).hexdigest()
        return (int(digest[:16], 16) + int(self.config.sender_ablation_seed)) % (2**63 - 1)

    def _topk_without_dedup(
        self,
        candidate_indices: torch.Tensor,
        aggregate_scores: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        ordered = candidate_indices[
            torch.argsort(aggregate_scores[candidate_indices], descending=True)
        ]
        selected = ordered[: self.config.t_sel]
        return selected, {
            "dedup_kept_count": int(selected.numel()),
            "dedup_dropped_count": max(0, int(candidate_indices.numel() - selected.numel())),
            "dedup_kept": selected.detach().cpu().tolist(),
            "dedup_dropped": ordered[self.config.t_sel :].detach().cpu().tolist(),
            "dedup_kept_preview": selected[:32].detach().cpu().tolist(),
            "dedup_dropped_preview": ordered[self.config.t_sel : self.config.t_sel + 32]
            .detach()
            .cpu()
            .tolist(),
            "deferred_count": 0,
            "filled_from_deferred_count": 0,
            "dedup_disabled": True,
        }

    def _random_selection(
        self,
        *,
        sample_id: str,
        total_tokens: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        generator_device = "cuda" if device.type == "cuda" else "cpu"
        generator = torch.Generator(device=generator_device)
        generator.manual_seed(self._sample_seed(sample_id))
        permutation = torch.randperm(total_tokens, generator=generator, device=device)
        candidate_count = min(self.config.t_cand, total_tokens)
        selected_count = min(self.config.t_sel, candidate_count)
        candidate_indices = permutation[:candidate_count]
        selected_indices = candidate_indices[:selected_count]
        metadata = {
            "coverage_preselected_count": 0,
            "global_fill_count": int(candidate_count),
            "window_count": max(
                1,
                (total_tokens + self.config.window_size - 1) // self.config.window_size,
            ),
            "candidate_pool_was_truncated": total_tokens > candidate_count,
            "dedup_kept_count": int(selected_indices.numel()),
            "dedup_dropped_count": max(0, int(candidate_indices.numel() - selected_indices.numel())),
            "dedup_kept": selected_indices.detach().cpu().tolist(),
            "dedup_dropped": candidate_indices[selected_count:].detach().cpu().tolist(),
            "dedup_kept_preview": selected_indices[:32].detach().cpu().tolist(),
            "dedup_dropped_preview": candidate_indices[selected_count : selected_count + 32]
            .detach()
            .cpu()
            .tolist(),
            "deferred_count": 0,
            "filled_from_deferred_count": 0,
            "random_selection_seed": self._sample_seed(sample_id),
        }
        return candidate_indices, selected_indices, metadata

    def _score_single_layer(
        self,
        layer_keys: torch.Tensor | None,
        layer_values: torch.Tensor,
        question_key_summary: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        v_score = _safe_standardize(layer_values.float().norm(dim=-1))

        if layer_keys is not None and question_key_summary is not None:
            q_score = _safe_standardize(
                F.cosine_similarity(
                    layer_keys.float(),
                    question_key_summary.float().unsqueeze(0).expand_as(layer_keys),
                    dim=-1,
                )
            )
        else:
            q_score = torch.zeros_like(v_score)

        r_score = _safe_standardize(
            _local_redundancy_score(
                layer_values,
                radius=self.config.redundancy_radius,
            )
        )
        return v_score, q_score, r_score

    def _build_candidate_pool(
        self,
        aggregate_scores: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        total_tokens = int(aggregate_scores.shape[0])
        if total_tokens <= self.config.t_cand:
            candidate_indices = torch.arange(
                total_tokens,
                device=aggregate_scores.device,
                dtype=torch.long,
            )
            return candidate_indices, {
                "coverage_preselected_count": int(candidate_indices.numel()),
                "global_fill_count": 0,
                "window_count": max(
                    1,
                    (total_tokens + self.config.window_size - 1) // self.config.window_size,
                ),
                "candidate_pool_was_truncated": False,
            }

        selected: list[int] = []
        seen = set()
        for start in range(0, total_tokens, self.config.window_size):
            end = min(total_tokens, start + self.config.window_size)
            window_scores = aggregate_scores[start:end]
            k = min(self.config.per_window_quota, int(window_scores.shape[0]))
            if k <= 0:
                continue
            topk = torch.topk(window_scores, k=k, dim=0).indices.tolist()
            for index in topk:
                absolute_index = start + int(index)
                if absolute_index not in seen:
                    selected.append(absolute_index)
                    seen.add(absolute_index)

        coverage_preselected_count = len(selected)
        remaining_indices = torch.argsort(aggregate_scores, descending=True).tolist()
        for index in remaining_indices:
            if len(selected) >= self.config.t_cand:
                break
            if index not in seen:
                selected.append(int(index))
                seen.add(int(index))

        selected = selected[: self.config.t_cand]
        return torch.tensor(selected, device=aggregate_scores.device, dtype=torch.long), {
            "coverage_preselected_count": coverage_preselected_count,
            "global_fill_count": max(0, len(selected) - coverage_preselected_count),
            "window_count": max(
                1,
                (total_tokens + self.config.window_size - 1) // self.config.window_size,
            ),
            "candidate_pool_was_truncated": True,
        }

    def _deduplicate_candidates(
        self,
        candidate_indices: torch.Tensor,
        aggregate_scores: torch.Tensor,
        reference_features_by_layer: dict[int, torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        if candidate_indices.numel() <= self.config.t_sel:
            selected_indices = candidate_indices[: self.config.t_sel]
            return selected_indices, {
                "dedup_kept_count": int(selected_indices.numel()),
                "dedup_dropped_count": 0,
                "dedup_kept": selected_indices.detach().cpu().tolist(),
                "dedup_dropped": [],
                "dedup_kept_preview": selected_indices.detach().cpu().tolist(),
                "dedup_dropped_preview": [],
                "deferred_count": 0,
                "filled_from_deferred_count": 0,
            }

        ordered_candidates = candidate_indices[
            torch.argsort(aggregate_scores[candidate_indices], descending=True)
        ]
        normalized_reference_by_layer = {
            layer_index: F.normalize(reference_features.float(), dim=-1)
            for layer_index, reference_features in reference_features_by_layer.items()
        }

        kept: list[int] = []
        deferred: list[int] = []
        for candidate_index in ordered_candidates.tolist():
            if len(kept) >= self.config.t_sel:
                break
            if not kept:
                kept.append(int(candidate_index))
                continue
            kept_indices = torch.tensor(
                kept,
                device=ordered_candidates.device,
                dtype=torch.long,
            )
            layer_similarities = []
            for normalized_reference in normalized_reference_by_layer.values():
                candidate_feature = normalized_reference[candidate_index]
                kept_features = normalized_reference.index_select(0, kept_indices)
                layer_similarities.append(
                    torch.max(torch.matmul(kept_features, candidate_feature)).item()
                )
            max_similarity = (
                float(sum(layer_similarities) / len(layer_similarities))
                if layer_similarities
                else 0.0
            )
            if max_similarity <= self.config.tau_red:
                kept.append(int(candidate_index))
            else:
                deferred.append(int(candidate_index))

        kept_before_fill = len(kept)
        for candidate_index in deferred:
            if len(kept) >= self.config.t_sel:
                break
            kept.append(int(candidate_index))

        kept_tensor = torch.tensor(
            kept[: self.config.t_sel],
            device=candidate_indices.device,
            dtype=torch.long,
        )
        kept_set = set(kept_tensor.detach().cpu().tolist())
        dropped = [
            int(candidate_index)
            for candidate_index in ordered_candidates.detach().cpu().tolist()
            if int(candidate_index) not in kept_set
        ]
        return kept_tensor, {
            "dedup_kept_count": int(kept_tensor.numel()),
            "dedup_dropped_count": len(dropped),
            "dedup_kept": kept_tensor.detach().cpu().tolist(),
            "dedup_dropped": dropped,
            "dedup_kept_preview": kept_tensor[:32].detach().cpu().tolist(),
            "dedup_dropped_preview": dropped[:32],
            "deferred_count": len(deferred),
            "filled_from_deferred_count": max(0, len(kept) - kept_before_fill),
        }

    def select(
        self,
        cached_sender_state: CachedSenderState,
        candidate_layer_indices: list[int],
        device: torch.device,
        dtype: torch.dtype,
    ) -> TokenSelectionResult:
        available_layers = [
            layer_index
            for layer_index in candidate_layer_indices
            if layer_index in cached_sender_state.layer_values
        ]
        if not available_layers:
            raise ValueError("No configured sender layers are available for token selection.")

        first_values = cached_sender_state.layer_values[available_layers[0]]
        total_tokens = int(first_values.shape[0])
        aggregate_layer_scores = []
        v_scores_by_layer = []
        q_scores_by_layer = []
        r_scores_by_layer = []
        reference_features_by_layer: dict[int, torch.Tensor] = {}

        for layer_index in available_layers:
            layer_values = cached_sender_state.layer_values[layer_index].to(device=device, dtype=dtype)
            layer_keys = None
            if layer_index in cached_sender_state.layer_keys:
                layer_keys = cached_sender_state.layer_keys[layer_index].to(device=device, dtype=dtype)
            question_key_summary = None
            if layer_index in cached_sender_state.question_key_summaries:
                question_key_summary = cached_sender_state.question_key_summaries[layer_index].to(
                    device=device,
                    dtype=dtype,
                )
            v_score, q_score, r_score = self._score_single_layer(
                layer_keys=layer_keys,
                layer_values=layer_values,
                question_key_summary=question_key_summary,
            )
            total_score = (
                self.config.lambda_v * v_score
                + self.config.lambda_q * q_score
                - self.config.lambda_r * r_score
            )
            aggregate_layer_scores.append(total_score)
            v_scores_by_layer.append(v_score)
            q_scores_by_layer.append(q_score)
            r_scores_by_layer.append(r_score)
            if layer_keys is not None:
                reference_features_by_layer[layer_index] = layer_keys
            else:
                reference_features_by_layer[layer_index] = layer_values

        aggregate_scores = torch.stack(aggregate_layer_scores, dim=0).mean(dim=0)
        v_scores = torch.stack(v_scores_by_layer, dim=0).mean(dim=0)
        q_scores = torch.stack(q_scores_by_layer, dim=0).mean(dim=0)
        redundancy_scores = torch.stack(r_scores_by_layer, dim=0).mean(dim=0)

        mode = self.config.sender_ablation_mode
        if mode in {"v_norm_only", "no_k_guided"}:
            aggregate_scores = v_scores
        elif mode == "k_relevance_only":
            aggregate_scores = q_scores

        if mode == "random_token":
            candidate_token_indices, selected_token_indices, random_metadata = (
                self._random_selection(
                    sample_id=cached_sender_state.sample_id,
                    total_tokens=total_tokens,
                    device=aggregate_scores.device,
                )
            )
            candidate_pool_metadata = random_metadata
            dedup_metadata = {
                key: value
                for key, value in random_metadata.items()
                if key.startswith("dedup_")
                or key in {"deferred_count", "filled_from_deferred_count"}
            }
        else:
            candidate_token_indices, candidate_pool_metadata = self._build_candidate_pool(
                aggregate_scores
            )
            if mode == "no_redundancy_removal":
                selected_token_indices, dedup_metadata = self._topk_without_dedup(
                    candidate_indices=candidate_token_indices,
                    aggregate_scores=aggregate_scores,
                )
            else:
                selected_token_indices, dedup_metadata = self._deduplicate_candidates(
                    candidate_indices=candidate_token_indices,
                    aggregate_scores=aggregate_scores,
                    reference_features_by_layer=reference_features_by_layer,
                )
        selected_final_scores = aggregate_scores[selected_token_indices]
        selected_v_scores = v_scores[selected_token_indices]
        selected_q_scores = q_scores[selected_token_indices]
        selected_redundancy_scores = redundancy_scores[selected_token_indices]

        metadata = {
            "candidate_layer_indices": available_layers,
            "candidate_layer_count": len(available_layers),
            "total_context_tokens": total_tokens,
            "candidate_token_count": int(candidate_token_indices.numel()),
            "selected_token_count": int(selected_token_indices.numel()),
            "window_size": self.config.window_size,
            "per_window_quota": self.config.per_window_quota,
            "redundancy_radius": self.config.redundancy_radius,
            "tau_red": self.config.tau_red,
            "score_weights": {
                "lambda_v": self.config.lambda_v,
                "lambda_q": self.config.lambda_q,
                "lambda_r": self.config.lambda_r,
            },
            "sender_ablation_mode": mode,
            "sender_ablation_seed": self.config.sender_ablation_seed,
            "selection_strategy": {
                "full": "k_v_redundancy_guided",
                "random_token": "random_token",
                "v_norm_only": "v_norm_only",
                "k_relevance_only": "k_relevance_only",
                "no_k_guided": "v_norm_only_without_k_guidance",
                "no_redundancy_removal": "k_v_scores_without_dedup",
                "no_cross_layer_fusion": "k_v_scores_last_layer_encoding",
                "mean_pooling": "k_v_scores_mean_pool_packet",
            }.get(mode, mode),
            "coverage_preselected_count": candidate_pool_metadata[
                "coverage_preselected_count"
            ],
            "global_fill_count": candidate_pool_metadata["global_fill_count"],
            "window_count": candidate_pool_metadata["window_count"],
            "candidate_pool_was_truncated": candidate_pool_metadata[
                "candidate_pool_was_truncated"
            ],
            **dedup_metadata,
            "redundancy_source": "local_v",
            "dedup_source": "cross_layer_keys_or_values_fallback",
            "candidate_token_indices_preview": candidate_token_indices[:32]
            .detach()
            .cpu()
            .tolist(),
            "selected_token_indices_preview": selected_token_indices[:32]
            .detach()
            .cpu()
            .tolist(),
            "v_score": selected_v_scores.detach().cpu().tolist(),
            "q_score": selected_q_scores.detach().cpu().tolist(),
            "redundancy_penalty": selected_redundancy_scores.detach().cpu().tolist(),
            "final_score": selected_final_scores.detach().cpu().tolist(),
            "score_summaries": {
                "v_score_mean": float(v_scores.mean().detach().cpu().item()),
                "q_score_mean": float(q_scores.mean().detach().cpu().item()),
                "redundancy_penalty_mean": float(
                    redundancy_scores.mean().detach().cpu().item()
                ),
                "final_score_mean": float(aggregate_scores.mean().detach().cpu().item()),
                "final_score_max": float(aggregate_scores.max().detach().cpu().item()),
            },
        }
        return TokenSelectionResult(
            candidate_layer_indices=available_layers,
            selected_token_indices=selected_token_indices,
            candidate_token_indices=candidate_token_indices,
            aggregate_scores=aggregate_scores,
            v_scores=v_scores,
            q_scores=q_scores,
            redundancy_scores=redundancy_scores,
            metadata=metadata,
        )
