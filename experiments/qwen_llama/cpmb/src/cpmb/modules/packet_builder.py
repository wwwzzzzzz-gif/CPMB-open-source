from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

from cpmb.data.input_builders import build_cpmb_sender_prompt_from_sample
from cpmb.data.sample_formats import QASample
from cpmb.modules.layer_reweighter import (
    LayerReweightConfig,
    LayerReweightResult,
    SampleAwareLayerReweighter,
)
from cpmb.modules.packet_encoder import (
    FinalV2PacketEncoder,
    PacketEncodingResult,
    QueryPoolingPacketEncoder,
)
from cpmb.modules.packet_types import CPMBPacketTensor, CachedSenderState
from cpmb.modules.sender_packet_builder import extract_context_value_caches
from cpmb.modules.token_selector import (
    FinalV2TokenSelector,
    TokenSelectionResult,
    TokenSelectorConfig,
)


DEFAULT_SENDER_LAYER_INDICES = [18, 22, 26, 30]
DEFAULT_SENDER_PATH = "simplified"
DEFAULT_T_SEL = 192
DEFAULT_T_CAND = 288
DEFAULT_SELECTION_WINDOW_SIZE = 256
DEFAULT_SELECTION_PER_WINDOW_QUOTA = 1
DEFAULT_REDUNDANCY_RADIUS = 6
DEFAULT_TAU_RED = 0.90
DEFAULT_LAMBDA_V = 0.55
DEFAULT_LAMBDA_Q = 0.30
DEFAULT_LAMBDA_R = 0.15
DEFAULT_ETA_V = 0.45
DEFAULT_ETA_K = 0.20
DEFAULT_ETA_D = 0.35
DEFAULT_SENDER_PROJECTION_RANK = 64
DEFAULT_CANDIDATE_POOL_MODE = "manual"
DEFAULT_CANDIDATE_POOL_START_RATIO = 0.35
DEFAULT_CANDIDATE_POOL_END_RATIO = 0.80
DEFAULT_PACKET_POOLING_MODE = "simple"
SENDER_ABLATION_MODES = {
    "full",
    "random_token",
    "v_norm_only",
    "k_relevance_only",
    "no_k_guided",
    "no_redundancy_removal",
    "no_cross_layer_fusion",
    "mean_pooling",
}


@dataclass(frozen=True)
class PacketBuilderBatchOutput:
    packets: list[CPMBPacketTensor]
    stacked_packet_tensor: torch.Tensor


def infer_sender_layer_input_dims(
    sender_model: Any,
    sender_layer_indices: list[int],
) -> dict[int, int]:
    config = sender_model.config
    hidden_size = int(getattr(config, "hidden_size"))
    num_attention_heads = int(getattr(config, "num_attention_heads"))
    num_key_value_heads = int(
        getattr(config, "num_key_value_heads", num_attention_heads)
    )
    head_dim = hidden_size // num_attention_heads
    flat_dim = num_key_value_heads * head_dim
    return {layer_index: flat_dim for layer_index in sender_layer_indices}


class SenderPacketBuilder(nn.Module):
    def __init__(
        self,
        loaded_sender_model: Any | None,
        sender_model_name_or_path: str,
        receiver_hidden_size: int,
        sender_layer_indices: list[int] | None = None,
        sender_layer_input_dims: dict[int, int] | None = None,
        sender_path: str = DEFAULT_SENDER_PATH,
        packet_length: int = 32,
        packet_proj_dim: int = 1024,
        max_sender_input_length: int = 4096,
        t_sel: int = DEFAULT_T_SEL,
        t_cand: int = DEFAULT_T_CAND,
        selection_window_size: int = DEFAULT_SELECTION_WINDOW_SIZE,
        selection_per_window_quota: int = DEFAULT_SELECTION_PER_WINDOW_QUOTA,
        redundancy_radius: int = DEFAULT_REDUNDANCY_RADIUS,
        tau_red: float = DEFAULT_TAU_RED,
        lambda_v: float = DEFAULT_LAMBDA_V,
        lambda_q: float = DEFAULT_LAMBDA_Q,
        lambda_r: float = DEFAULT_LAMBDA_R,
        eta_v: float = DEFAULT_ETA_V,
        eta_k: float = DEFAULT_ETA_K,
        eta_d: float = DEFAULT_ETA_D,
        sender_projection_rank: int = DEFAULT_SENDER_PROJECTION_RANK,
        candidate_pool_mode: str = DEFAULT_CANDIDATE_POOL_MODE,
        candidate_pool_start_ratio: float = DEFAULT_CANDIDATE_POOL_START_RATIO,
        candidate_pool_end_ratio: float = DEFAULT_CANDIDATE_POOL_END_RATIO,
        packet_pooling_mode: str = DEFAULT_PACKET_POOLING_MODE,
        sender_ablation_mode: str = "full",
        sender_ablation_seed: int = 42,
    ) -> None:
        super().__init__()
        if sender_path not in {"simplified", "final_v2"}:
            raise ValueError("sender_path must be one of: simplified, final_v2")
        if candidate_pool_mode not in {"manual", "auto_band"}:
            raise ValueError(
                "candidate_pool_mode must be one of: manual, auto_band"
            )
        if not 0.0 <= candidate_pool_start_ratio <= 1.0:
            raise ValueError("candidate_pool_start_ratio must be in [0, 1].")
        if not 0.0 <= candidate_pool_end_ratio <= 1.0:
            raise ValueError("candidate_pool_end_ratio must be in [0, 1].")
        if candidate_pool_end_ratio < candidate_pool_start_ratio:
            raise ValueError(
                "candidate_pool_end_ratio must be >= candidate_pool_start_ratio."
            )
        if packet_pooling_mode not in {"simple", "low_rank_v1"}:
            raise ValueError(
                "packet_pooling_mode must be one of: simple, low_rank_v1"
            )
        if sender_ablation_mode not in SENDER_ABLATION_MODES:
            raise ValueError(
                "sender_ablation_mode must be one of: "
                f"{sorted(SENDER_ABLATION_MODES)}"
            )
        self.loaded_sender_model = loaded_sender_model
        self.sender_model_name_or_path = sender_model_name_or_path
        self.sender_layer_indices = sender_layer_indices or list(DEFAULT_SENDER_LAYER_INDICES)
        self.sender_path = sender_path
        self.packet_length = packet_length
        self.packet_proj_dim = packet_proj_dim
        self.max_sender_input_length = max_sender_input_length
        self.t_sel = t_sel
        self.t_cand = t_cand
        self.selection_window_size = selection_window_size
        self.selection_per_window_quota = selection_per_window_quota
        self.redundancy_radius = redundancy_radius
        self.tau_red = tau_red
        self.lambda_v = lambda_v
        self.lambda_q = lambda_q
        self.lambda_r = lambda_r
        self.eta_v = eta_v
        self.eta_k = eta_k
        self.eta_d = eta_d
        self.sender_projection_rank = sender_projection_rank
        self.candidate_pool_mode = candidate_pool_mode
        self.candidate_pool_start_ratio = candidate_pool_start_ratio
        self.candidate_pool_end_ratio = candidate_pool_end_ratio
        self.packet_pooling_mode = packet_pooling_mode
        self.sender_ablation_mode = sender_ablation_mode
        self.sender_ablation_seed = sender_ablation_seed
        self.packet_space = "receiver_hidden" if sender_path == "simplified" else "latent"
        self.output_packet_dim = (
            receiver_hidden_size if sender_path == "simplified" else packet_proj_dim
        )

        if sender_layer_input_dims is None:
            if loaded_sender_model is None:
                raise ValueError(
                    "sender_layer_input_dims is required when loaded_sender_model is None."
                )
            sender_layer_input_dims = infer_sender_layer_input_dims(
                loaded_sender_model.model,
                self.sender_layer_indices,
            )
        else:
            missing_layers = [
                layer_index
                for layer_index in self.sender_layer_indices
                if layer_index not in sender_layer_input_dims
            ]
            if missing_layers:
                raise ValueError(
                    "sender_layer_input_dims is missing configured sender layers: "
                    f"{missing_layers}"
                )
        if self.sender_path == "simplified":
            self.packet_encoder = QueryPoolingPacketEncoder(
                sender_layer_input_dims=sender_layer_input_dims,
                packet_length=packet_length,
                packet_proj_dim=packet_proj_dim,
                receiver_hidden_size=receiver_hidden_size,
            )
            self.token_selector = None
            self.layer_reweighter = None
        else:
            self.packet_encoder = FinalV2PacketEncoder(
                sender_layer_input_dims=sender_layer_input_dims,
                packet_length=packet_length,
                packet_proj_dim=packet_proj_dim,
                receiver_hidden_size=receiver_hidden_size,
                sender_projection_rank=sender_projection_rank,
                packet_pooling_mode=packet_pooling_mode,
            )
            self.token_selector = FinalV2TokenSelector(
                TokenSelectorConfig(
                    t_sel=t_sel,
                    t_cand=t_cand,
                    window_size=selection_window_size,
                    per_window_quota=selection_per_window_quota,
                    redundancy_radius=redundancy_radius,
                    tau_red=tau_red,
                    lambda_v=lambda_v,
                    lambda_q=lambda_q,
                    lambda_r=lambda_r,
                    sender_ablation_mode=sender_ablation_mode,
                    sender_ablation_seed=sender_ablation_seed,
                )
            )
            self.layer_reweighter = SampleAwareLayerReweighter(
                LayerReweightConfig(
                    eta_v=eta_v,
                    eta_k=eta_k,
                    eta_d=eta_d,
                )
            )

    def trainable_parameters(self) -> list[nn.Parameter]:
        return [
            parameter
            for parameter in self.packet_encoder.parameters()
            if parameter.requires_grad
        ]

    def trainable_parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.trainable_parameters())

    def lightweight_state_dict(self) -> dict[str, Any]:
        return {
            "sender_path": self.sender_path,
            "candidate_pool_mode": self.candidate_pool_mode,
            "packet_pooling_mode": self.packet_pooling_mode,
            "packet_space": self.packet_space,
            "packet_output_dim": self.output_packet_dim,
            "sender_ablation_mode": self.sender_ablation_mode,
            "sender_ablation_seed": self.sender_ablation_seed,
            "packet_encoder": self.packet_encoder.state_dict(),
        }

    def load_lightweight_state_dict(self, state_dict: dict[str, Any]) -> None:
        normalized_state_dict = dict(state_dict)
        if "packet_encoder" in normalized_state_dict:
            checkpoint_sender_path = normalized_state_dict.get("sender_path")
            if checkpoint_sender_path is not None and checkpoint_sender_path != self.sender_path:
                raise ValueError(
                    "Sender checkpoint path type does not match the configured sender_path. "
                    f"checkpoint_sender_path={checkpoint_sender_path}, configured={self.sender_path}"
                )
            checkpoint_packet_pooling_mode = normalized_state_dict.get(
                "packet_pooling_mode"
            )
            if (
                checkpoint_packet_pooling_mode is not None
                and checkpoint_packet_pooling_mode != self.packet_pooling_mode
            ):
                raise ValueError(
                    "Sender checkpoint packet_pooling_mode does not match the configured "
                    "packet_pooling_mode. "
                    f"checkpoint_packet_pooling_mode={checkpoint_packet_pooling_mode}, "
                    f"configured={self.packet_pooling_mode}"
                )
            checkpoint_packet_space = normalized_state_dict.get("packet_space")
            if checkpoint_packet_space is not None and checkpoint_packet_space != self.packet_space:
                raise ValueError(
                    "Sender checkpoint packet_space does not match the configured packet_space. "
                    f"checkpoint_packet_space={checkpoint_packet_space}, configured={self.packet_space}"
                )
            normalized_state_dict = normalized_state_dict["packet_encoder"]
        elif any(key.startswith("packet_encoder.") for key in normalized_state_dict):
            normalized_state_dict = {
                key.removeprefix("packet_encoder."): value
                for key, value in normalized_state_dict.items()
                if key.startswith("packet_encoder.")
            }
        if self.sender_path == "final_v2":
            normalized_state_dict = {
                key: value
                for key, value in normalized_state_dict.items()
                if not key.startswith("output_proj.")
            }
        self.packet_encoder.load_state_dict(normalized_state_dict, strict=False)

    def _resolve_total_sender_layers(
        self,
        cached_sender_state: CachedSenderState,
    ) -> int | None:
        if self.loaded_sender_model is not None:
            model_config = getattr(self.loaded_sender_model.model, "config", None)
            total_layers = getattr(model_config, "num_hidden_layers", None)
            if total_layers is not None:
                return int(total_layers)

        metadata = cached_sender_state.metadata
        for key in (
            "sender_total_num_layers",
            "total_sender_layers",
            "sender_vcache_num_layers",
        ):
            total_layers = metadata.get(key)
            if total_layers is not None:
                return int(total_layers)

        if cached_sender_state.sender_layer_indices:
            return max(cached_sender_state.sender_layer_indices) + 1
        return None

    def _resolve_candidate_layer_pool(
        self,
        cached_sender_state: CachedSenderState,
    ) -> tuple[list[int], dict[str, Any]]:
        available_layers = sorted(
            int(layer_index) for layer_index in cached_sender_state.layer_values.keys()
        )
        manual_layers = [
            int(layer_index)
            for layer_index in self.sender_layer_indices
            if int(layer_index) in cached_sender_state.layer_values
        ]
        total_sender_layers = self._resolve_total_sender_layers(cached_sender_state)
        metadata: dict[str, Any] = {
            "candidate_pool_mode": self.candidate_pool_mode,
            "configured_sender_layers": list(self.sender_layer_indices),
            "available_cached_layers": available_layers,
            "total_sender_layers": total_sender_layers,
            "auto_band_range": None,
            "auto_candidate_pool": self.candidate_pool_mode == "auto_band",
        }

        if self.candidate_pool_mode == "manual" or total_sender_layers is None:
            resolved_layers = manual_layers
            metadata["selected_candidate_layers"] = resolved_layers
            metadata["candidate_layer_source"] = (
                "manual"
                if self.candidate_pool_mode == "manual"
                else "manual_fallback_missing_total_layers"
            )
            return resolved_layers, metadata

        start_layer = max(
            0,
            min(
                total_sender_layers - 1,
                int(total_sender_layers * self.candidate_pool_start_ratio),
            ),
        )
        end_layer = max(
            start_layer,
            min(
                total_sender_layers - 1,
                int(total_sender_layers * self.candidate_pool_end_ratio),
            ),
        )
        auto_band_layers = [
            layer_index
            for layer_index in available_layers
            if start_layer <= layer_index <= end_layer
        ]
        if not auto_band_layers:
            auto_band_layers = manual_layers or available_layers
            metadata["candidate_layer_source"] = "auto_band_fallback"
        else:
            metadata["candidate_layer_source"] = "auto_band"
        metadata["auto_band_range"] = [start_layer, end_layer]
        metadata["selected_candidate_layers"] = auto_band_layers
        return auto_band_layers, metadata

    def validate_cached_sender_state(
        self,
        sample: QASample,
        cached_sender_state: CachedSenderState,
    ) -> None:
        if cached_sender_state.sample_id != sample.id:
            raise ValueError(
                "Cached sender state sample_id does not match the requested sample. "
                f"sample.id={sample.id}, cached_sender_state.sample_id="
                f"{cached_sender_state.sample_id}"
            )

        available_layers = sorted(int(layer_index) for layer_index in cached_sender_state.layer_values.keys())
        missing_layers = [
            layer_index
            for layer_index in self.sender_layer_indices
            if layer_index not in cached_sender_state.layer_values
        ]
        if missing_layers:
            raise ValueError(
                "Cached sender state is missing configured sender layers. "
                f"expected_layers={self.sender_layer_indices}, "
                f"available_layers={available_layers}, "
                f"missing_layers={missing_layers}, sample_id={sample.id}"
            )
        if self.sender_path == "final_v2":
            missing_key_layers = [
                layer_index
                for layer_index in self.sender_layer_indices
                if layer_index not in cached_sender_state.layer_keys
            ]
            missing_question_key_layers = [
                layer_index
                for layer_index in self.sender_layer_indices
                if layer_index not in cached_sender_state.question_key_summaries
            ]
            if missing_key_layers or missing_question_key_layers:
                raise ValueError(
                    "final_v2 sender path requires v2 sender cache with K features. "
                    f"missing_key_layers={missing_key_layers}, "
                    f"missing_question_key_layers={missing_question_key_layers}, "
                    f"sample_id={sample.id}, "
                    f"cache_version={cached_sender_state.cache_version}"
                )

    def extract_sender_state(self, sample: QASample) -> CachedSenderState:
        if self.loaded_sender_model is None:
            raise RuntimeError(
                "Sender model is not loaded. "
                "Use cached sender states or disable cache-only mode."
            )
        extracted = extract_context_value_caches(
            loaded_sender_model=self.loaded_sender_model,
            question=sample.question,
            context=sample.context,
            selected_layer_indices=self.sender_layer_indices,
            max_input_length=self.max_sender_input_length,
        )
        layer_keys = {
            layer_index: tensor.detach().cpu()
            for layer_index, tensor in extracted.layer_keys.items()
        }
        layer_values = {
            layer_index: tensor.detach().cpu()
            for layer_index, tensor in extracted.layer_values.items()
        }
        return CachedSenderState(
            sample_id=sample.id,
            layer_keys=layer_keys,
            layer_values=layer_values,
            token_positions=extracted.token_positions.detach().cpu(),
            token_ids=extracted.token_ids.detach().cpu(),
            question_key_summaries={
                layer_index: tensor.detach().cpu()
                for layer_index, tensor in extracted.question_key_summaries.items()
            },
            metadata={
                "cache_version": extracted.cache_version,
                "sender_model_name_or_path": self.sender_model_name_or_path,
                "question_token_start": extracted.question_token_start,
                "question_token_length": extracted.question_token_length,
                "sender_prompt_token_length": extracted.input_token_length,
                "original_sender_prompt_token_length": extracted.original_input_token_length,
                "sender_input_token_length": extracted.input_token_length,
                "context_token_start": extracted.context_token_start,
                "original_context_token_length": extracted.original_context_token_length,
                "context_token_length": extracted.context_token_length,
                "adjusted_context_token_length": extracted.adjusted_context_token_length,
                "prompt_was_truncated": extracted.prompt_was_truncated,
                "sender_total_num_layers": extracted.num_layers,
                "sender_vcache_num_layers": extracted.num_layers,
                "sender_vcache_num_key_value_heads": extracted.num_key_value_heads,
                "sender_vcache_head_dim": extracted.head_dim,
                "sender_layer_indices": list(self.sender_layer_indices),
            },
        )

    def _prepare_layer_values(
        self,
        sample: QASample,
        cached_sender_state: CachedSenderState | None,
    ) -> CachedSenderState:
        if cached_sender_state is not None:
            self.validate_cached_sender_state(sample, cached_sender_state)
            return cached_sender_state
        return self.extract_sender_state(sample)

    def encode_cached_state(
        self,
        sample: QASample,
        cached_sender_state: CachedSenderState,
    ) -> tuple[CPMBPacketTensor, PacketEncodingResult]:
        device = next(self.packet_encoder.parameters()).device
        dtype = next(self.packet_encoder.parameters()).dtype
        if self.sender_path == "simplified":
            layer_values = {
                int(layer_index): tensor.to(device=device, dtype=dtype)
                for layer_index, tensor in cached_sender_state.layer_values.items()
            }
            encoding = self.packet_encoder(layer_values)
            metadata = {
                "sender_path": self.sender_path,
                "packet_space": self.packet_space,
                "layer_fusion_weights": encoding.layer_weights.detach().cpu().tolist(),
                "packet_encoding_metadata": encoding.metadata,
                "packet_shape": encoding.metadata.get("packet_shape"),
                "packet_pooling_mode": encoding.metadata.get("packet_pooling_mode"),
            }
        else:
            if self.token_selector is None or self.layer_reweighter is None:
                raise RuntimeError("final_v2 sender path is not fully initialized.")

            candidate_layer_indices, candidate_pool_metadata = (
                self._resolve_candidate_layer_pool(cached_sender_state)
            )
            selection_result: TokenSelectionResult = self.token_selector.select(
                cached_sender_state=cached_sender_state,
                candidate_layer_indices=candidate_layer_indices,
                device=device,
                dtype=dtype,
            )
            selected_layer_values = {
                layer_index: cached_sender_state.layer_values[layer_index]
                .to(device=device, dtype=dtype)[selection_result.selected_token_indices]
                for layer_index in selection_result.candidate_layer_indices
            }
            selected_layer_keys = {
                layer_index: cached_sender_state.layer_keys[layer_index]
                .to(device=device, dtype=dtype)[selection_result.selected_token_indices]
                for layer_index in selection_result.candidate_layer_indices
                if layer_index in cached_sender_state.layer_keys
            }
            layer_reweight_result: LayerReweightResult = self.layer_reweighter.reweight(
                selected_layer_values=selected_layer_values,
                selected_layer_keys=selected_layer_keys,
            )
            if self.sender_ablation_mode == "no_cross_layer_fusion":
                selected_layer = selection_result.candidate_layer_indices[-1]
                selected_layer_values = {selected_layer: selected_layer_values[selected_layer]}
                selected_layer_keys = (
                    {selected_layer: selected_layer_keys[selected_layer]}
                    if selected_layer in selected_layer_keys
                    else {}
                )
                layer_weights = torch.ones(1, device=device, dtype=dtype)
                layer_reweight_metadata = {
                    **layer_reweight_result.metadata,
                    "cross_layer_fusion_disabled": True,
                    "single_encoding_layer": selected_layer,
                    "original_layer_weights": layer_reweight_result.layer_weights
                    .detach()
                    .cpu()
                    .tolist(),
                }
            else:
                layer_weights = layer_reweight_result.layer_weights.to(
                    device=device,
                    dtype=dtype,
                )
                layer_reweight_metadata = layer_reweight_result.metadata
            token_scores = selection_result.aggregate_scores[
                selection_result.selected_token_indices
            ]
            selected_token_positions = selection_result.selected_token_indices.detach().cpu()
            candidate_token_positions = selection_result.candidate_token_indices.detach().cpu()
            if cached_sender_state.token_positions is not None:
                token_positions = torch.as_tensor(
                    cached_sender_state.token_positions,
                    dtype=torch.long,
                )
                selected_token_positions = token_positions.index_select(
                    0,
                    selection_result.selected_token_indices.detach().cpu(),
                )
                candidate_token_positions = token_positions.index_select(
                    0,
                    selection_result.candidate_token_indices.detach().cpu(),
                )
            encoding = self.packet_encoder(
                selected_layer_values=selected_layer_values,
                layer_weights=layer_weights,
                selected_token_indices=selection_result.selected_token_indices,
                token_scores=token_scores,
                sender_ablation_mode=self.sender_ablation_mode,
            )
            metadata = {
                "sender_path": self.sender_path,
                "sender_ablation_mode": self.sender_ablation_mode,
                "sender_ablation_seed": self.sender_ablation_seed,
                "packet_space": self.packet_space,
                "candidate_pool_mode": self.candidate_pool_mode,
                "candidate_pool_start_ratio": self.candidate_pool_start_ratio,
                "candidate_pool_end_ratio": self.candidate_pool_end_ratio,
                "candidate_pool_metadata": candidate_pool_metadata,
                "total_sender_layers": candidate_pool_metadata.get("total_sender_layers"),
                "auto_band_range": candidate_pool_metadata.get("auto_band_range"),
                "candidate_layer_indices": selection_result.candidate_layer_indices,
                "selection_metadata": selection_result.metadata,
                "layer_reweight_metadata": layer_reweight_metadata,
                "packet_encoding_metadata": encoding.metadata,
                "layer_fusion_weights": layer_weights.detach().cpu().tolist(),
                "selected_token_count": int(selection_result.selected_token_indices.numel()),
                "candidate_token_count": int(selection_result.candidate_token_indices.numel()),
                "selected_token_positions": selected_token_positions.tolist(),
                "candidate_token_positions_preview": candidate_token_positions[:32].tolist(),
                "selected_token_indices_preview": selection_result.selected_token_indices[:32]
                .detach()
                .cpu()
                .tolist(),
                "fused_token_shape": encoding.metadata.get("fused_token_shape"),
                "packet_shape": encoding.metadata.get("packet_shape"),
                "packet_latent_dim": encoding.metadata.get("packet_latent_dim"),
                "packet_pooling_mode": encoding.metadata.get("packet_pooling_mode"),
                "packet_pool_rank": encoding.metadata.get("pool_rank"),
                "auto_candidate_pool": candidate_pool_metadata.get("auto_candidate_pool"),
            }
        packet_tensor = encoding.packet.squeeze(0)
        packet = CPMBPacketTensor(
            sample_id=sample.id,
            packet=packet_tensor,
            sender_layer_indices=cached_sender_state.sender_layer_indices,
            packet_length=int(packet_tensor.shape[0]),
            packet_dim=int(packet_tensor.shape[1]),
            metadata={
                "sender_prompt_preview": build_cpmb_sender_prompt_from_sample(sample)[:240],
                "sender_model_name_or_path": self.sender_model_name_or_path,
                "sender_state_source": "cache_or_online",
                "sender_ablation_mode": self.sender_ablation_mode,
                "sender_ablation_seed": self.sender_ablation_seed,
                "packet_proj_dim": self.packet_proj_dim,
                "packet_space": self.packet_space,
                "packet_latent_dim": int(packet_tensor.shape[1])
                if self.packet_space == "latent"
                else None,
                "cache_version": cached_sender_state.cache_version,
                "question_token_start": cached_sender_state.metadata.get(
                    "question_token_start"
                ),
                "question_token_length": cached_sender_state.metadata.get(
                    "question_token_length"
                ),
                "sender_prompt_token_length": cached_sender_state.metadata.get(
                    "sender_prompt_token_length"
                ),
                "original_sender_prompt_token_length": cached_sender_state.metadata.get(
                    "original_sender_prompt_token_length"
                ),
                "sender_input_token_length": cached_sender_state.metadata.get(
                    "sender_input_token_length"
                ),
                "original_context_token_length": cached_sender_state.metadata.get(
                    "original_context_token_length"
                ),
                "context_token_length": cached_sender_state.metadata.get(
                    "context_token_length"
                ),
                "adjusted_context_token_length": cached_sender_state.metadata.get(
                    "adjusted_context_token_length"
                ),
                "prompt_was_truncated": cached_sender_state.metadata.get(
                    "prompt_was_truncated"
                ),
                **metadata,
            },
        )
        return packet, encoding

    def build_packets(
        self,
        samples: list[QASample],
        cached_sender_states: list[CachedSenderState | None] | None = None,
    ) -> PacketBuilderBatchOutput:
        prepared_states = cached_sender_states or [None] * len(samples)
        if len(prepared_states) != len(samples):
            raise ValueError("cached_sender_states must align with samples.")

        packets: list[CPMBPacketTensor] = []
        packet_tensors = []
        for sample, maybe_cached_state in zip(samples, prepared_states):
            cached_state = self._prepare_layer_values(sample, maybe_cached_state)
            packet, _ = self.encode_cached_state(sample, cached_state)
            packets.append(packet)
            packet_tensors.append(packet.packet)

        stacked_packet_tensor = torch.stack(packet_tensors, dim=0)
        return PacketBuilderBatchOutput(
            packets=packets,
            stacked_packet_tensor=stacked_packet_tensor,
        )
