from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn

from cpmb.data.input_builders import build_cpmb_receiver_prompt
from cpmb.eval.model_wrappers import temporary_padding_side
from cpmb.modules.low_rank_packet_adapter import LowRankPacketAdapter
from cpmb.modules.memory_adapter import CrossAttentionMemoryAdapter


@dataclass(frozen=True)
class ReceiverBatchOutput:
    loss: torch.Tensor | None
    logits: torch.Tensor
    prompt_token_lengths: list[int]
    injection_state: dict[int, dict[str, Any]]
    training_metrics: dict[str, torch.Tensor] = field(default_factory=dict)
    hidden_states: tuple[torch.Tensor, ...] | None = None
    attention_mask: torch.Tensor | None = None
    generation_stats: list[dict[str, Any]] = field(default_factory=list)
    answerability_logits: torch.Tensor | None = None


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
    ) -> None:
        super().__init__()
        if reader_path not in {"legacy", "final_v2"}:
            raise ValueError("reader_path must be one of: legacy, final_v2")
        if packet_input_dim <= 0:
            raise ValueError("packet_input_dim must be positive.")
        if receiver_projection_rank <= 0:
            raise ValueError("receiver_projection_rank must be positive.")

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

        if self.reader_path == "legacy":
            self.adapters = nn.ModuleDict(
                {
                    str(layer_index): CrossAttentionMemoryAdapter(
                        hidden_size=self.hidden_size,
                        num_heads=self.num_heads,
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
            self.adapters = nn.ModuleDict(
                {
                    str(layer_index): LowRankPacketAdapter(
                        hidden_size=self.hidden_size,
                        num_heads=self.num_heads,
                        packet_latent_dim=self.packet_input_dim,
                        projection_rank=self.receiver_projection_rank,
                        use_token_gate=self.receiver_use_token_gate,
                    )
                    for layer_index in self.inject_layer_indices
                }
            )
            self.packet_projectors = nn.ModuleDict()

    def enable_answerability_head(self, device: str) -> None:
        # Zero initialization keeps the classifier initialization independent of training seed.
        with torch.random.fork_rng(devices=[]):
            head = nn.Linear(self.hidden_size, 1, dtype=torch.float32).to(device)
        nn.init.zeros_(head.weight)
        nn.init.zeros_(head.bias)
        self.answerability_head = head

    def score_answerability(self, outputs: Any, positions: list[int]) -> torch.Tensor | None:
        head = getattr(self, "answerability_head", None)
        if head is None:
            return None
        hidden = torch.stack([row[pos] for row, pos in zip(outputs.hidden_states[-1], positions, strict=True)])
        return head(hidden.float()).squeeze(-1)

    @property
    def receiver_model(self) -> Any:
        return self.__dict__["_receiver_model_holder"][0]

    def trainable_parameters(self) -> list[nn.Parameter]:
        modules: list[nn.Module] = [self.adapters]
        if len(self.packet_projectors) > 0:
            modules.append(self.packet_projectors)
        if hasattr(self, "answerability_head"):
            modules.append(self.answerability_head)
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
            "adapters": self.adapters.state_dict(),
            "packet_projectors": self.packet_projectors.state_dict(),
            **({"answerability_head": self.answerability_head.state_dict()} if hasattr(self, "answerability_head") else {}),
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
            self.adapters.load_state_dict(normalized_state_dict["adapters"])
            if "answerability_head" in normalized_state_dict:
                device = next(self.adapters.parameters()).device
                self.enable_answerability_head(device)
                self.answerability_head.load_state_dict(normalized_state_dict["answerability_head"])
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
            self.adapters.load_state_dict(normalized_adapters_state)
            return

        self.adapters.load_state_dict(normalized_state_dict)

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
            }
            for layer_index in self.inject_layer_indices
        }
        differentiable_state: dict[int, dict[str, torch.Tensor]] = {}
        hook_handles = []

        for layer_index in self.inject_layer_indices:
            adapter = self.adapters[str(layer_index)]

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
                    differentiable_state[layer_index] = {
                        "gate_mean": adapter_output.gate_value,
                        "gate_activation_ratio": adapter_output.gate_value,
                        "delta_rms": adapter_output.delta_memory.float().pow(2).mean().sqrt(),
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
                    differentiable_state[layer_index] = {
                        "gate_mean": adapter_output.gate_summary,
                        "gate_activation_ratio": gate_activation_ratio,
                        "delta_rms": adapter_output.delta_memory.float().pow(2).mean().sqrt(),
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
        for layer_metrics in differentiable_state.values():
            gate_means.append(layer_metrics["gate_mean"].float())
            gate_activation_ratios.append(layer_metrics["gate_activation_ratio"].float())
            delta_rms_values.append(layer_metrics["delta_rms"].float())

        metrics["gate_mean"] = torch.stack(gate_means).mean()
        metrics["gate_activation_ratio"] = torch.stack(gate_activation_ratios).mean()
        metrics["delta_rms"] = torch.stack(delta_rms_values).mean()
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
    ) -> tuple[list[str], list[str]]:
        prompt_texts = [build_cpmb_receiver_prompt(question) for question in questions]
        full_texts = [
            f"{prompt}{answer.strip()}"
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
        prompt_texts, full_texts = self.build_train_texts(questions, answers)
        if getattr(self, "supervise_answer_eos", False):
            full_texts = [text + tokenizer.eos_token for text in full_texts]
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

        if getattr(self, "supervise_answer_eos", False):
            for index, start in enumerate(prompt_token_lengths):
                end = int(encoded["attention_mask"][index].sum().item()) - 1
                if end <= start or labels[index, end].item() != tokenizer.eos_token_id:
                    raise RuntimeError("Expected supervised answer tokens followed by EOS")

        hook_handles, injection_state, differentiable_state = self._register_hooks(packet_batch)
        try:
            outputs = self.receiver_model(
                **encoded,
                labels=labels,
                output_hidden_states=hasattr(self, "answerability_head"),
                use_cache=False,
                return_dict=True,
            )
        finally:
            for handle in hook_handles:
                handle.remove()

        return ReceiverBatchOutput(
            loss=outputs.loss,
            answerability_logits=self.score_answerability(outputs, [length - 1 for length in prompt_token_lengths]),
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
                output_hidden_states=hasattr(self, "answerability_head"),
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
        generation_stats = []
        answerability_logits = self.score_answerability(outputs, [encoded["input_ids"].shape[1] - 1] * len(questions))
        for row_index, prompt_length in enumerate(prompt_token_lengths):
            generated_tokens = generated[row_index][prompt_length:]
            continuation = generated[row_index][encoded["input_ids"].shape[1]:].tolist()
            eos_index = next((i for i, token in enumerate(continuation) if token == tokenizer.eos_token_id), None)
            generation_stats.append({
                "generated_tokens": len(continuation) if eos_index is None else eos_index,
                "ended_with_eos": eos_index is not None,
                "hit_token_cap": eos_index is None and len(continuation) == max_new_tokens,
            })
            if answerability_logits is not None:
                generation_stats[-1]["unanswerable_probability"] = answerability_logits[row_index].sigmoid().item()
            predictions.append(
                tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()
            )

        return predictions, ReceiverBatchOutput(
            loss=None,
            logits=outputs.logits,
            prompt_token_lengths=prompt_token_lengths,
            injection_state=injection_state,
            generation_stats=generation_stats,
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
