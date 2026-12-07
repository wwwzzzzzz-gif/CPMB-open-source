from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn

from cpmb.data.input_builders import build_cpmb_receiver_prompt
from cpmb.eval.model_wrappers import temporary_padding_side
from cpmb.modules.low_rank_packet_adapter import LowRankPacketAdapter
from cpmb.modules.memory_adapter import CrossAttentionMemoryAdapter


RECEIVER_ABLATION_MODES = (
    "full",
    "no_receiver_injection",
    "gate_zero",
    "gate_one",
    "fixed_gate",
    "no_gate",
    "mean_packet_read",
    "linear_add",
    "no_memory_bus",
    "no_packet_to_k_projection",
    "no_packet_to_v_projection",
    "kv_shared_projection",
    "only_k_memory",
    "only_v_memory",
)
RECEIVER_GATE_MODES = ("learned", "zero", "one", "fixed")
RECEIVER_KV_MAPPING_MODES = ("separate", "shared", "only_k", "only_v")
RECEIVER_ADAPTER_SHARING_MODES = ("per_layer", "shared")


@dataclass(frozen=True)
class ReceiverBatchOutput:
    loss: torch.Tensor | None
    logits: torch.Tensor
    prompt_token_lengths: list[int]
    injection_state: dict[int, dict[str, Any]]
    training_metrics: dict[str, torch.Tensor] = field(default_factory=dict)
    hidden_states: tuple[torch.Tensor, ...] | None = None
    attention_mask: torch.Tensor | None = None


def resolve_receiver_hidden_size(model: Any) -> int:
    config = getattr(model, "config", None)
    if config is not None:
        for attr in ("hidden_size", "d_model", "n_embd"):
            value = getattr(config, attr, None)
            if isinstance(value, int) and value > 0:
                return value

    input_embeddings = model.get_input_embeddings()
    if input_embeddings is not None and hasattr(input_embeddings, "weight"):
        return int(input_embeddings.weight.shape[1])

    raise RuntimeError("Failed to resolve receiver hidden size from the model.")


def resolve_receiver_num_layers_and_blocks(model: Any) -> tuple[list[Any], str]:
    candidates = (
        ("transformer.blocks", ("transformer", "blocks")),
        ("model.transformer.blocks", ("model", "transformer", "blocks")),
        ("model.layers", ("model", "layers")),
    )
    for name, path in candidates:
        current = model
        for attr in path:
            current = getattr(current, attr, None)
            if current is None:
                break
        if current is None:
            continue
        try:
            blocks = list(current)
        except TypeError:
            continue
        if blocks:
            return blocks, name
    raise RuntimeError("Failed to locate receiver block list.")


def resolve_receiver_num_heads(model: Any) -> int:
    config = getattr(model, "config", None)
    if config is not None:
        for attr in ("n_heads", "num_attention_heads", "n_head"):
            value = getattr(config, attr, None)
            if isinstance(value, int) and value > 0:
                return value
    raise RuntimeError("Failed to resolve receiver attention head count.")


def resolve_layer_index(layer_index: int, num_layers: int) -> int:
    resolved = layer_index
    if resolved < 0:
        resolved = num_layers + resolved
    if resolved < 0 or resolved >= num_layers:
        raise IndexError(
            f"Layer index out of range: layer_index={layer_index}, num_layers={num_layers}"
        )
    return resolved


class ReceiverPacketReader(nn.Module):
    def __init__(
        self,
        receiver_model: Any,
        inject_layer_indices: list[int],
        packet_input_dim: int,
        reader_path: str = "legacy",
        receiver_projection_rank: int = 64,
        receiver_use_token_gate: bool = True,
        receiver_ablation_mode: str = "full",
        receiver_gate_mode: str = "learned",
        receiver_kv_mapping: str = "separate",
        receiver_adapter_sharing: str = "per_layer",
    ) -> None:
        super().__init__()
        if reader_path not in {"legacy", "final_v2"}:
            raise ValueError("reader_path must be one of: legacy, final_v2")
        if packet_input_dim <= 0:
            raise ValueError("packet_input_dim must be positive.")
        if receiver_projection_rank <= 0:
            raise ValueError("receiver_projection_rank must be positive.")
        if receiver_ablation_mode not in RECEIVER_ABLATION_MODES:
            raise ValueError(
                "receiver_ablation_mode must be one of: "
                f"{', '.join(RECEIVER_ABLATION_MODES)}"
            )
        if receiver_gate_mode not in RECEIVER_GATE_MODES:
            raise ValueError(
                "receiver_gate_mode must be one of: "
                f"{', '.join(RECEIVER_GATE_MODES)}"
            )
        if receiver_kv_mapping not in RECEIVER_KV_MAPPING_MODES:
            raise ValueError(
                "receiver_kv_mapping must be one of: "
                f"{', '.join(RECEIVER_KV_MAPPING_MODES)}"
            )
        if receiver_adapter_sharing not in RECEIVER_ADAPTER_SHARING_MODES:
            raise ValueError(
                "receiver_adapter_sharing must be one of: "
                f"{', '.join(RECEIVER_ADAPTER_SHARING_MODES)}"
            )

        # Keep the frozen receiver backbone outside the registered submodule tree.
        self.__dict__["_receiver_model_holder"] = [receiver_model]
        self.hidden_size = resolve_receiver_hidden_size(receiver_model)
        self.num_heads = resolve_receiver_num_heads(receiver_model)
        self.blocks, self.block_container_name = resolve_receiver_num_layers_and_blocks(
            receiver_model
        )
        self.inject_layer_indices = [
            resolve_layer_index(layer_index, len(self.blocks))
            for layer_index in inject_layer_indices
        ]
        self.reader_path = reader_path
        self.packet_input_dim = packet_input_dim
        self.receiver_projection_rank = receiver_projection_rank
        self.receiver_use_token_gate = receiver_use_token_gate
        self.receiver_ablation_mode = receiver_ablation_mode
        self.receiver_gate_mode = receiver_gate_mode
        self.receiver_kv_mapping = receiver_kv_mapping
        self.receiver_adapter_sharing = receiver_adapter_sharing

        if self.reader_path == "legacy":
            if self.receiver_adapter_sharing == "shared":
                self.adapters = nn.ModuleDict(
                    {
                        "shared": CrossAttentionMemoryAdapter(
                            hidden_size=self.hidden_size,
                            num_heads=self.num_heads,
                            ablation_mode=self.receiver_ablation_mode,
                            gate_mode=self.receiver_gate_mode,
                            kv_mapping=self.receiver_kv_mapping,
                        )
                    }
                )
            else:
                self.adapters = nn.ModuleDict(
                    {
                        str(layer_index): CrossAttentionMemoryAdapter(
                            hidden_size=self.hidden_size,
                            num_heads=self.num_heads,
                            ablation_mode=self.receiver_ablation_mode,
                            gate_mode=self.receiver_gate_mode,
                            kv_mapping=self.receiver_kv_mapping,
                        )
                        for layer_index in self.inject_layer_indices
                    }
                )
            if self.packet_input_dim != self.hidden_size:
                self.packet_projectors = nn.ModuleDict(
                    {
                        str(layer_index): nn.Linear(
                            self.packet_input_dim,
                            self.hidden_size,
                            bias=False,
                        )
                        for layer_index in self.inject_layer_indices
                    }
                )
            else:
                self.packet_projectors = nn.ModuleDict()
        else:
            if self.receiver_adapter_sharing == "shared":
                self.adapters = nn.ModuleDict(
                    {
                        "shared": LowRankPacketAdapter(
                            hidden_size=self.hidden_size,
                            num_heads=self.num_heads,
                            packet_latent_dim=self.packet_input_dim,
                            projection_rank=self.receiver_projection_rank,
                            use_token_gate=self.receiver_use_token_gate,
                            ablation_mode=self.receiver_ablation_mode,
                            gate_mode=self.receiver_gate_mode,
                            kv_mapping=self.receiver_kv_mapping,
                        )
                    }
                )
            else:
                self.adapters = nn.ModuleDict(
                    {
                        str(layer_index): LowRankPacketAdapter(
                            hidden_size=self.hidden_size,
                            num_heads=self.num_heads,
                            packet_latent_dim=self.packet_input_dim,
                            projection_rank=self.receiver_projection_rank,
                            use_token_gate=self.receiver_use_token_gate,
                            ablation_mode=self.receiver_ablation_mode,
                            gate_mode=self.receiver_gate_mode,
                            kv_mapping=self.receiver_kv_mapping,
                        )
                        for layer_index in self.inject_layer_indices
                    }
                )
            self.packet_projectors = nn.ModuleDict()

    @property
    def receiver_model(self) -> Any:
        return self.__dict__["_receiver_model_holder"][0]

    def trainable_parameters(self) -> list[nn.Parameter]:
        modules: list[nn.Module] = [self.adapters]
        if len(self.packet_projectors) > 0:
            modules.append(self.packet_projectors)
        parameters: list[nn.Parameter] = []
        for module in modules:
            parameters.extend(
                [
                    parameter
                    for parameter in module.parameters()
                    if parameter.requires_grad
                ]
            )
        return parameters

    def trainable_parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.trainable_parameters())

    def lightweight_state_dict(self) -> dict[str, Any]:
        return {
            "reader_path": self.reader_path,
            "packet_input_dim": self.packet_input_dim,
            "receiver_projection_rank": self.receiver_projection_rank,
            "receiver_use_token_gate": self.receiver_use_token_gate,
            "receiver_ablation_mode": self.receiver_ablation_mode,
            "receiver_gate_mode": self.receiver_gate_mode,
            "receiver_kv_mapping": self.receiver_kv_mapping,
            "receiver_adapter_sharing": self.receiver_adapter_sharing,
            "adapters": self.adapters.state_dict(),
            "packet_projectors": self.packet_projectors.state_dict(),
        }

    def load_lightweight_state_dict(self, state_dict: dict[str, Any]) -> None:
        normalized_state_dict = dict(state_dict)

        if "adapters" in normalized_state_dict:
            checkpoint_reader_path = normalized_state_dict.get("reader_path")
            if checkpoint_reader_path is not None and checkpoint_reader_path != self.reader_path:
                raise ValueError(
                    "Receiver checkpoint reader_path does not match the configured reader_path. "
                    f"checkpoint_reader_path={checkpoint_reader_path}, configured={self.reader_path}"
                )
            checkpoint_packet_input_dim = normalized_state_dict.get("packet_input_dim")
            if (
                checkpoint_packet_input_dim is not None
                and int(checkpoint_packet_input_dim) != self.packet_input_dim
            ):
                raise ValueError(
                    "Receiver checkpoint packet_input_dim does not match the configured "
                    "packet_input_dim. "
                    f"checkpoint_packet_input_dim={checkpoint_packet_input_dim}, "
                    f"configured={self.packet_input_dim}"
                )
            checkpoint_receiver_projection_rank = normalized_state_dict.get(
                "receiver_projection_rank"
            )
            if (
                checkpoint_receiver_projection_rank is not None
                and int(checkpoint_receiver_projection_rank)
                != self.receiver_projection_rank
            ):
                raise ValueError(
                    "Receiver checkpoint receiver_projection_rank does not match the "
                    "configured receiver_projection_rank. "
                    f"checkpoint_receiver_projection_rank={checkpoint_receiver_projection_rank}, "
                    f"configured={self.receiver_projection_rank}"
                )
            self.adapters.load_state_dict(normalized_state_dict["adapters"], strict=False)
            if len(self.packet_projectors) > 0:
                packet_projectors_state = normalized_state_dict.get(
                    "packet_projectors",
                    {},
                )
                self.packet_projectors.load_state_dict(
                    packet_projectors_state,
                    strict=False,
                )
            return

        if any(key.startswith("adapters.") for key in normalized_state_dict):
            normalized_adapters_state = {
                key.removeprefix("adapters."): value
                for key, value in normalized_state_dict.items()
                if key.startswith("adapters.")
            }
            self.adapters.load_state_dict(normalized_adapters_state, strict=False)
            return

        self.adapters.load_state_dict(normalized_state_dict, strict=False)

    def _project_packet_for_legacy_adapter(
        self,
        layer_index: int,
        packet_batch: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> tuple[torch.Tensor, list[int] | None]:
        if str(layer_index) not in self.packet_projectors:
            return packet_batch, None

        projector = self.packet_projectors[str(layer_index)]
        projected_packet = packet_batch
        proj_device = projector.weight.device
        proj_dtype = projector.weight.dtype
        if projected_packet.device != proj_device or projected_packet.dtype != proj_dtype:
            projected_packet = projected_packet.to(device=proj_device, dtype=proj_dtype)
        projected_packet = projector(projected_packet)
        if (
            projected_packet.device != hidden_states.device
            or projected_packet.dtype != hidden_states.dtype
        ):
            projected_packet = projected_packet.to(
                device=hidden_states.device,
                dtype=hidden_states.dtype,
            )
        return projected_packet, list(projected_packet.shape)

    def _register_hooks(
        self,
        packet_batch: torch.Tensor,
    ) -> tuple[list[Any], dict[int, dict[str, Any]], dict[int, dict[str, torch.Tensor]]]:
        injection_state: dict[int, dict[str, Any]] = {
            layer_index: {
                "called": False,
                "reader_path": self.reader_path,
                "packet_input_shape": list(packet_batch.shape),
                "packet_projected_shape": None,
                "projected_query_shape": None,
                "projected_key_shape": None,
                "projected_value_shape": None,
                "delta_memory_shape": None,
                "updated_hidden_shape": None,
                "gate_value": None,
                "gate_shape": None,
                "token_gate_enabled": self.reader_path == "final_v2"
                and self.receiver_use_token_gate,
                "receiver_ablation_mode": self.receiver_ablation_mode,
                "receiver_gate_mode": self.receiver_gate_mode,
                "receiver_kv_mapping": self.receiver_kv_mapping,
                "receiver_adapter_sharing": self.receiver_adapter_sharing,
            }
            for layer_index in self.inject_layer_indices
        }
        differentiable_state: dict[int, dict[str, torch.Tensor]] = {}
        hook_handles = []

        for layer_index in self.inject_layer_indices:
            adapter_key = "shared" if self.receiver_adapter_sharing == "shared" else str(layer_index)
            adapter = self.adapters[adapter_key]

            def hook(
                _module: Any,
                _inputs: Any,
                output: Any,
                *,
                adapter: nn.Module = adapter,
                layer_index: int = layer_index,
            ) -> Any:
                hidden_states = output[0] if isinstance(output, tuple) else output
                injection_state[layer_index]["hidden_shape_before"] = list(
                    hidden_states.shape
                )
                if self.reader_path == "legacy":
                    legacy_packet_batch, projected_shape = self._project_packet_for_legacy_adapter(
                        layer_index=layer_index,
                        packet_batch=packet_batch,
                        hidden_states=hidden_states,
                    )
                    adapter_output = adapter(hidden_states, legacy_packet_batch)
                    injection_state[layer_index]["packet_projected_shape"] = projected_shape
                    injection_state[layer_index]["delta_memory_shape"] = list(
                        adapter_output.delta_memory.shape
                    )
                    injection_state[layer_index]["updated_hidden_shape"] = list(
                        adapter_output.updated_hidden_states.shape
                    )
                    injection_state[layer_index]["gate_value"] = float(
                        adapter_output.gate_value.detach().cpu().item()
                    )
                    injection_state[layer_index]["gate_activation_ratio"] = float(
                        adapter_output.gate_value.detach().cpu().item()
                    )
                    if adapter_output.attention_entropy is not None:
                        injection_state[layer_index]["packet_attention_entropy"] = float(
                            adapter_output.attention_entropy.detach().cpu().item()
                        )
                    if adapter_output.attention_max_weight is not None:
                        injection_state[layer_index]["packet_attention_max_weight"] = float(
                            adapter_output.attention_max_weight.detach().cpu().item()
                        )
                    injection_state[layer_index]["injection_norm"] = float(
                        adapter_output.injection_norm.detach().cpu().item()
                    )
                    injection_state[layer_index]["hidden_norm"] = float(
                        adapter_output.hidden_norm.detach().cpu().item()
                    )
                    injection_state[layer_index]["injection_hidden_ratio"] = float(
                        adapter_output.injection_hidden_ratio.detach().cpu().item()
                    )
                    differentiable_state[layer_index] = {
                        "gate_mean": adapter_output.gate_value,
                        "gate_activation_ratio": adapter_output.gate_value,
                        "delta_rms": adapter_output.delta_memory.float().pow(2).mean().sqrt(),
                        "injection_norm": adapter_output.injection_norm,
                        "hidden_norm": adapter_output.hidden_norm,
                        "injection_hidden_ratio": adapter_output.injection_hidden_ratio,
                    }
                    updated_hidden_states = adapter_output.updated_hidden_states
                else:
                    adapter_output = adapter(hidden_states, packet_batch)
                    injection_state[layer_index]["projected_query_shape"] = list(
                        adapter_output.projected_query_shape
                    )
                    injection_state[layer_index]["projected_key_shape"] = list(
                        adapter_output.projected_key_shape
                    )
                    injection_state[layer_index]["projected_value_shape"] = list(
                        adapter_output.projected_value_shape
                    )
                    injection_state[layer_index]["delta_memory_shape"] = list(
                        adapter_output.delta_memory.shape
                    )
                    injection_state[layer_index]["updated_hidden_shape"] = list(
                        adapter_output.updated_hidden_states.shape
                    )
                    injection_state[layer_index]["gate_value"] = float(
                        adapter_output.gate_summary.detach().cpu().item()
                    )
                    if adapter_output.gate_values is not None:
                        injection_state[layer_index]["gate_shape"] = list(
                            adapter_output.gate_values.shape
                        )
                        gate_activation_ratio = (
                            (adapter_output.gate_values > 0.5)
                            .float()
                            .mean()
                        )
                        injection_state[layer_index]["gate_activation_ratio"] = float(
                            gate_activation_ratio.detach().cpu().item()
                        )
                    else:
                        gate_activation_ratio = adapter_output.gate_summary
                        injection_state[layer_index]["gate_activation_ratio"] = float(
                            adapter_output.gate_summary.detach().cpu().item()
                        )
                    if adapter_output.attention_entropy is not None:
                        injection_state[layer_index]["packet_attention_entropy"] = float(
                            adapter_output.attention_entropy.detach().cpu().item()
                        )
                    if adapter_output.attention_max_weight is not None:
                        injection_state[layer_index]["packet_attention_max_weight"] = float(
                            adapter_output.attention_max_weight.detach().cpu().item()
                        )
                    injection_state[layer_index]["injection_norm"] = float(
                        adapter_output.injection_norm.detach().cpu().item()
                    )
                    injection_state[layer_index]["hidden_norm"] = float(
                        adapter_output.hidden_norm.detach().cpu().item()
                    )
                    injection_state[layer_index]["injection_hidden_ratio"] = float(
                        adapter_output.injection_hidden_ratio.detach().cpu().item()
                    )
                    differentiable_state[layer_index] = {
                        "gate_mean": adapter_output.gate_summary,
                        "gate_activation_ratio": gate_activation_ratio,
                        "delta_rms": adapter_output.delta_memory.float().pow(2).mean().sqrt(),
                        "injection_norm": adapter_output.injection_norm,
                        "hidden_norm": adapter_output.hidden_norm,
                        "injection_hidden_ratio": adapter_output.injection_hidden_ratio,
                    }
                    updated_hidden_states = adapter_output.updated_hidden_states

                injection_state[layer_index]["called"] = True
                if isinstance(output, tuple):
                    return (updated_hidden_states,) + output[1:]
                return updated_hidden_states

            hook_handles.append(self.blocks[layer_index].register_forward_hook(hook))

        return hook_handles, injection_state, differentiable_state

    def _aggregate_training_metrics(
        self,
        differentiable_state: dict[int, dict[str, torch.Tensor]],
        packet_batch: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        metrics: dict[str, torch.Tensor] = {
            "packet_rms": packet_batch.float().pow(2).mean().sqrt(),
        }
        if not differentiable_state:
            return metrics

        gate_means = []
        gate_activation_ratios = []
        delta_rms_values = []
        injection_norm_values = []
        hidden_norm_values = []
        injection_hidden_ratios = []
        for layer_metrics in differentiable_state.values():
            gate_means.append(layer_metrics["gate_mean"].float())
            gate_activation_ratios.append(layer_metrics["gate_activation_ratio"].float())
            delta_rms_values.append(layer_metrics["delta_rms"].float())
            injection_norm_values.append(layer_metrics["injection_norm"].float())
            hidden_norm_values.append(layer_metrics["hidden_norm"].float())
            injection_hidden_ratios.append(layer_metrics["injection_hidden_ratio"].float())

        metrics["gate_mean"] = torch.stack(gate_means).mean()
        metrics["gate_activation_ratio"] = torch.stack(gate_activation_ratios).mean()
        metrics["delta_rms"] = torch.stack(delta_rms_values).mean()
        metrics["injection_norm"] = torch.stack(injection_norm_values).mean()
        metrics["hidden_norm"] = torch.stack(hidden_norm_values).mean()
        metrics["injection_hidden_ratio"] = torch.stack(injection_hidden_ratios).mean()
        return metrics

    def _encode_batch_texts(
        self,
        tokenizer: Any,
        texts: list[str],
        length_texts: list[str],
        max_input_length: int,
        device: str,
        padding_side: str,
    ) -> tuple[dict[str, torch.Tensor], list[int]]:
        prompt_lengths = [
            len(tokenizer(prompt, add_special_tokens=True)["input_ids"])
            for prompt in length_texts
        ]
        with temporary_padding_side(tokenizer, padding_side):
            encoded = tokenizer(
                texts,
                return_tensors="pt",
                padding=True,
                truncation=False,
            )
        max_length = int(encoded["input_ids"].shape[1])
        if max_length > max_input_length:
            raise RuntimeError(
                "Receiver batch exceeds max_input_length before forward. "
                f"max_length={max_length}, max_input_length={max_input_length}"
            )
        encoded = {key: value.to(device) for key, value in encoded.items()}
        return encoded, prompt_lengths

    def build_train_texts(
        self,
        questions: list[str],
        answers: list[str],
        eos_token: str,
    ) -> tuple[list[str], list[str]]:
        prompt_texts = [build_cpmb_receiver_prompt(question) for question in questions]
        full_texts = [
            f"{prompt}{answer.strip()}{eos_token}"
            for prompt, answer in zip(prompt_texts, answers)
        ]
        return prompt_texts, full_texts

    def forward_train_batch(
        self,
        tokenizer: Any,
        device: str,
        questions: list[str],
        answers: list[str],
        packet_batch: torch.Tensor,
        max_input_length: int,
    ) -> ReceiverBatchOutput:
        if tokenizer.eos_token is None:
            raise ValueError("Receiver tokenizer must define eos_token for CE training.")
        prompt_texts, full_texts = self.build_train_texts(
            questions,
            answers,
            eos_token=tokenizer.eos_token,
        )
        encoded, prompt_token_lengths = self._encode_batch_texts(
            tokenizer=tokenizer,
            texts=full_texts,
            length_texts=prompt_texts,
            max_input_length=max_input_length,
            device=device,
            padding_side="right",
        )
        labels = encoded["input_ids"].clone()
        labels[encoded["attention_mask"] == 0] = -100
        for row_index, prompt_length in enumerate(prompt_token_lengths):
            labels[row_index, :prompt_length] = -100

        hook_handles, injection_state, differentiable_state = self._register_hooks(packet_batch)
        try:
            outputs = self.receiver_model(
                **encoded,
                labels=labels,
                use_cache=False,
                return_dict=True,
            )
        finally:
            for handle in hook_handles:
                handle.remove()

        return ReceiverBatchOutput(
            loss=outputs.loss,
            logits=outputs.logits,
            prompt_token_lengths=prompt_token_lengths,
            injection_state=injection_state,
            training_metrics=self._aggregate_training_metrics(
                differentiable_state=differentiable_state,
                packet_batch=packet_batch,
            ),
        )

    def generate_batch(
        self,
        tokenizer: Any,
        device: str,
        questions: list[str],
        packet_batch: torch.Tensor,
        max_input_length: int,
        max_new_tokens: int,
    ) -> tuple[list[str], ReceiverBatchOutput]:
        prompt_texts = [build_cpmb_receiver_prompt(question) for question in questions]
        encoded, prompt_token_lengths = self._encode_batch_texts(
            tokenizer=tokenizer,
            texts=prompt_texts,
            length_texts=prompt_texts,
            max_input_length=max_input_length,
            device=device,
            padding_side="left",
        )

        hook_handles, injection_state, differentiable_state = self._register_hooks(packet_batch)
        try:
            outputs = self.receiver_model(
                **encoded,
                use_cache=False,
                return_dict=True,
            )
            generated = self.receiver_model.generate(
                **encoded,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        finally:
            for handle in hook_handles:
                handle.remove()

        predictions = []
        for row_index, prompt_length in enumerate(prompt_token_lengths):
            generated_tokens = generated[row_index][prompt_length:]
            predictions.append(
                tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()
            )

        return predictions, ReceiverBatchOutput(
            loss=None,
            logits=outputs.logits,
            prompt_token_lengths=prompt_token_lengths,
            injection_state=injection_state,
            training_metrics=self._aggregate_training_metrics(
                differentiable_state=differentiable_state,
                packet_batch=packet_batch,
            ),
        )

    @torch.no_grad()
    def extract_hidden_batch(
        self,
        tokenizer: Any,
        device: str,
        questions: list[str],
        packet_batch: torch.Tensor,
        max_input_length: int,
    ) -> ReceiverBatchOutput:
        prompt_texts = [build_cpmb_receiver_prompt(question) for question in questions]
        encoded, prompt_token_lengths = self._encode_batch_texts(
            tokenizer=tokenizer,
            texts=prompt_texts,
            length_texts=prompt_texts,
            max_input_length=max_input_length,
            device=device,
            padding_side="left",
        )

        hook_handles, injection_state, differentiable_state = self._register_hooks(packet_batch)
        try:
            outputs = self.receiver_model(
                **encoded,
                use_cache=False,
                output_hidden_states=True,
                return_dict=True,
            )
        finally:
            for handle in hook_handles:
                handle.remove()

        if outputs.hidden_states is None:
            raise RuntimeError("Receiver model did not return hidden_states.")

        return ReceiverBatchOutput(
            loss=None,
            logits=outputs.logits,
            prompt_token_lengths=prompt_token_lengths,
            injection_state=injection_state,
            training_metrics=self._aggregate_training_metrics(
                differentiable_state=differentiable_state,
                packet_batch=packet_batch,
            ),
            hidden_states=outputs.hidden_states,
            attention_mask=encoded.get("attention_mask"),
        )
