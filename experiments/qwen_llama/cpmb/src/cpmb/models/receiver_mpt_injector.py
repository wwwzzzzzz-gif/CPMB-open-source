from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    from cpmb.eval.model_wrappers import LoadedCausalLM
    from cpmb.modules.packet_projector import (
        ProjectedPacket,
        project_packet_to_receiver_hidden_size,
        reduce_projected_packet_mean,
    )
    from cpmb.modules.receiver_packet_adapter import build_receiver_injection_prompt
    from cpmb.modules.packet_types import CPMBPacket
except ImportError:
    sys.path.append(str(Path(__file__).resolve().parents[2]))
    from cpmb.eval.model_wrappers import LoadedCausalLM
    from cpmb.modules.packet_projector import (
        ProjectedPacket,
        project_packet_to_receiver_hidden_size,
        reduce_projected_packet_mean,
    )
    from cpmb.modules.receiver_packet_adapter import build_receiver_injection_prompt
    from cpmb.modules.packet_types import CPMBPacket


@dataclass(frozen=True)
class ReceiverModelSpec:
    hidden_size: int
    num_layers: int
    resolved_inject_layer_index: int
    layer_container_name: str


@dataclass(frozen=True)
class InjectionRunResult:
    inject_layer_index: int
    receiver_hidden_size: int
    projected_packet_shape: tuple[int, int]
    projected_packet_preview: list[list[float]]
    projector_method: str
    projector_resize_mode: str
    injection_strategy: str
    injection_success: bool
    prompt_token_length: int
    forward_logits_shape: tuple[int, ...] | None
    prediction: str


def preview_tensor_rows(
    tensor: Any,
    max_rows: int = 2,
    max_cols: int = 4,
) -> list[list[float]]:
    rows = tensor[:max_rows, :max_cols].detach().cpu().tolist()
    return [[round(float(value), 6) for value in row] for row in rows]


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


def discover_layer_container(model: Any) -> tuple[list[Any], str]:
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
            layers = list(current)
        except TypeError:
            continue
        if layers:
            return layers, name

    raise RuntimeError(
        "Failed to discover receiver layer container. "
        "Expected an MPT-style `transformer.blocks` layout or a compatible list of layers."
    )


def resolve_inject_layer_index(inject_layer_index: int, num_layers: int) -> int:
    resolved = inject_layer_index
    if resolved < 0:
        resolved = num_layers + resolved
    if resolved < 0 or resolved >= num_layers:
        raise IndexError(
            "inject_layer_index is out of range. "
            f"inject_layer_index={inject_layer_index}, num_layers={num_layers}"
        )
    return resolved


class ReceiverMPTInjector:
    def __init__(
        self,
        loaded_receiver_model: LoadedCausalLM,
        model_name_or_path: str,
        inject_layer_index: int,
    ) -> None:
        self.loaded_receiver_model = loaded_receiver_model
        self.model_name_or_path = model_name_or_path
        self.layers, layer_container_name = discover_layer_container(
            loaded_receiver_model.model
        )
        hidden_size = resolve_receiver_hidden_size(loaded_receiver_model.model)
        resolved_inject_layer_index = resolve_inject_layer_index(
            inject_layer_index,
            len(self.layers),
        )
        self.model_spec = ReceiverModelSpec(
            hidden_size=hidden_size,
            num_layers=len(self.layers),
            resolved_inject_layer_index=resolved_inject_layer_index,
            layer_container_name=layer_container_name,
        )

    def project_packet(self, packet: CPMBPacket) -> ProjectedPacket:
        model = self.loaded_receiver_model.model
        first_parameter = next(model.parameters(), None)
        dtype = first_parameter.dtype if first_parameter is not None else None
        if dtype is None:
            try:
                import torch
            except ImportError as exc:
                raise ImportError("torch is required for receiver injection.") from exc
            dtype = torch.float32

        return project_packet_to_receiver_hidden_size(
            packet=packet,
            receiver_hidden_size=self.model_spec.hidden_size,
            device=self.loaded_receiver_model.device,
            dtype=dtype,
        )

    def _encode_prompt(
        self,
        prompt: str,
        max_input_length: int,
    ) -> tuple[dict[str, Any], int]:
        tokenizer = self.loaded_receiver_model.tokenizer
        encoded = tokenizer(
            prompt,
            return_tensors="pt",
            truncation=False,
        )
        encoded = {
            key: value.to(self.loaded_receiver_model.device)
            for key, value in encoded.items()
        }
        prompt_token_length = int(encoded["input_ids"].shape[1])
        if prompt_token_length > max_input_length:
            raise RuntimeError(
                "Receiver prompt exceeds max_input_length before injection. "
                f"prompt_length={prompt_token_length}, "
                f"max_input_length={max_input_length}"
            )
        return encoded, prompt_token_length

    def _build_injection_hook(
        self,
        injection_bias: Any,
        state: dict[str, Any],
    ) -> Any:
        def hook(_module: Any, _inputs: Any, output: Any) -> Any:
            if isinstance(output, tuple):
                if not output:
                    raise RuntimeError("Target layer returned an empty tuple.")
                hidden_states = output[0]
            else:
                hidden_states = output

            if hidden_states.ndim != 3:
                raise RuntimeError(
                    "Expected receiver hidden states to be 3D `[batch, seq, hidden]`. "
                    f"Got shape: {tuple(hidden_states.shape)}"
                )

            adjusted_hidden_states = hidden_states + injection_bias.to(
                device=hidden_states.device,
                dtype=hidden_states.dtype,
            )
            state["hook_called"] = True
            state["hidden_shape"] = tuple(int(dim) for dim in adjusted_hidden_states.shape)

            if isinstance(output, tuple):
                return (adjusted_hidden_states,) + output[1:]
            return adjusted_hidden_states

        return hook

    def run_injection(
        self,
        prompt: str,
        packet: CPMBPacket,
        max_input_length: int,
        max_new_tokens: int,
        generate: bool,
    ) -> InjectionRunResult:
        try:
            import torch
        except ImportError as exc:
            raise ImportError("torch is required for receiver injection.") from exc

        projected_packet = self.project_packet(packet)
        injection_bias = reduce_projected_packet_mean(projected_packet)
        encoded, prompt_token_length = self._encode_prompt(
            prompt=prompt,
            max_input_length=max_input_length,
        )

        state: dict[str, Any] = {
            "hook_called": False,
            "hidden_shape": None,
        }
        target_layer = self.layers[self.model_spec.resolved_inject_layer_index]
        hook_handle = target_layer.register_forward_hook(
            self._build_injection_hook(injection_bias, state)
        )

        try:
            with torch.no_grad():
                outputs = self.loaded_receiver_model.model(
                    **encoded,
                    use_cache=False,
                    return_dict=True,
                )
        finally:
            hook_handle.remove()

        logits = getattr(outputs, "logits", None)
        forward_logits_shape = (
            tuple(int(dim) for dim in logits.shape) if logits is not None else None
        )

        prediction = ""
        if generate:
            generate_state: dict[str, Any] = {
                "hook_called": False,
                "hidden_shape": None,
            }
            generate_hook_handle = target_layer.register_forward_hook(
                self._build_injection_hook(injection_bias, generate_state)
            )
            try:
                with torch.no_grad():
                    generated = self.loaded_receiver_model.model.generate(
                        **encoded,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                        pad_token_id=self.loaded_receiver_model.tokenizer.pad_token_id,
                        eos_token_id=self.loaded_receiver_model.tokenizer.eos_token_id,
                    )
            finally:
                generate_hook_handle.remove()

            if not generate_state["hook_called"]:
                raise RuntimeError("Receiver injection hook was not triggered during generate().")

            generated_tokens = generated[0][prompt_token_length:]
            prediction = self.loaded_receiver_model.tokenizer.decode(
                generated_tokens,
                skip_special_tokens=True,
            ).strip()

        return InjectionRunResult(
            inject_layer_index=self.model_spec.resolved_inject_layer_index,
            receiver_hidden_size=self.model_spec.hidden_size,
            projected_packet_shape=projected_packet.projected_shape,
            projected_packet_preview=preview_tensor_rows(projected_packet.tensor),
            projector_method=projected_packet.projector_method,
            projector_resize_mode=projected_packet.resize_mode,
            injection_strategy="add_projected_packet_mean_to_block_output",
            injection_success=bool(state["hook_called"]),
            prompt_token_length=prompt_token_length,
            forward_logits_shape=forward_logits_shape,
            prediction=prediction,
        )

    def run_injection_for_question(
        self,
        question: str,
        packet: CPMBPacket,
        max_input_length: int,
        max_new_tokens: int,
        generate: bool,
    ) -> InjectionRunResult:
        return self.run_injection(
            prompt=build_receiver_injection_prompt(question),
            packet=packet,
            max_input_length=max_input_length,
            max_new_tokens=max_new_tokens,
            generate=generate,
        )
