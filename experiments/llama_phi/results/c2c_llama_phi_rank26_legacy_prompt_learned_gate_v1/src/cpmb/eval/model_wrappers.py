from __future__ import annotations

from dataclasses import dataclass
from contextlib import contextmanager
import os
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class LoadedCausalLM:
    tokenizer: Any
    model: Any
    device: str


def is_local_model_path(model_name_or_path: str) -> bool:
    return Path(model_name_or_path).expanduser().exists()


def resolve_model_name_or_path(model_name_or_path: str) -> str:
    model_path = Path(model_name_or_path).expanduser()
    if model_path.exists():
        return str(model_path.resolve())
    return model_name_or_path


def should_use_local_files_only(model_name_or_path: str) -> bool:
    offline_enabled = any(
        os.environ.get(env_name, "0") == "1"
        for env_name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")
    )
    return offline_enabled or is_local_model_path(model_name_or_path)


def resolve_device(device: str) -> str:
    try:
        import torch
    except ImportError as exc:
        raise ImportError("torch is required for model loading and generation.") from exc

    normalized = device.lower()
    if normalized not in {"auto", "cpu", "cuda"}:
        raise ValueError("--device must be one of: auto, cpu, cuda")

    if normalized == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"

    if normalized == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but no CUDA device is available.")

    return normalized


def resolve_torch_dtype(torch_dtype_name: str | None, resolved_device: str) -> Any:
    import torch

    if torch_dtype_name is None:
        return torch.float16 if resolved_device == "cuda" else None

    normalized = torch_dtype_name.lower()
    if normalized in {"auto", "default", "none"}:
        return torch.float16 if resolved_device == "cuda" else None
    if normalized in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if normalized in {"fp16", "float16", "half"}:
        return torch.float16
    if normalized in {"fp32", "float32"}:
        return torch.float32
    raise ValueError(
        "torch_dtype_name must be one of: auto, default, none, bf16, bfloat16, "
        "fp16, float16, half, fp32, float32"
    )


def load_causal_lm(
    model_name_or_path: str,
    device: str = "auto",
    torch_dtype_name: str | None = None,
) -> LoadedCausalLM:
    try:
        import torch
        from transformers import AutoModelForCausalLM
    except ImportError as exc:
        raise ImportError(
            "transformers and torch are required for text communication inference."
        ) from exc

    resolved_device = resolve_device(device)
    resolved_model_name_or_path = resolve_model_name_or_path(model_name_or_path)
    local_files_only = should_use_local_files_only(model_name_or_path)
    tokenizer = load_tokenizer(resolved_model_name_or_path)
    torch_dtype = resolve_torch_dtype(torch_dtype_name, resolved_device)
    model = AutoModelForCausalLM.from_pretrained(
        resolved_model_name_or_path,
        torch_dtype=torch_dtype,
        trust_remote_code=True,
        local_files_only=local_files_only,
    )
    model.to(resolved_device)
    model.eval()

    return LoadedCausalLM(
        tokenizer=tokenizer,
        model=model,
        device=resolved_device,
    )


def load_tokenizer(model_name_or_path: str) -> Any:
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise ImportError("transformers is required for tokenizer loading.") from exc

    resolved_model_name_or_path = resolve_model_name_or_path(model_name_or_path)
    local_files_only = should_use_local_files_only(model_name_or_path)
    tokenizer = AutoTokenizer.from_pretrained(
        resolved_model_name_or_path,
        use_fast=True,
        trust_remote_code=True,
        local_files_only=local_files_only,
    )
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


@contextmanager
def temporary_padding_side(tokenizer: Any, padding_side: str):
    """
    Decoder-only models such as Mistral are sensitive to padding direction:
    training is simpler with right padding, while generation is safer with left
    padding for batched prompts. Keep the change local to the call site.
    """

    original_padding_side = getattr(tokenizer, "padding_side", None)
    if original_padding_side is not None:
        tokenizer.padding_side = padding_side
    try:
        yield tokenizer
    finally:
        if original_padding_side is not None:
            tokenizer.padding_side = original_padding_side


def get_token_length(tokenizer: Any, text: str) -> int:
    encoded = tokenizer(text, add_special_tokens=True)
    return len(encoded["input_ids"])


def generate_text(
    loaded_model: LoadedCausalLM,
    prompt: str,
    max_input_length: int,
    max_new_tokens: int,
) -> str:
    import torch

    tokenizer = loaded_model.tokenizer
    encoded = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=False,
    )
    encoded = {key: value.to(loaded_model.device) for key, value in encoded.items()}
    prompt_length = encoded["input_ids"].shape[1]
    if prompt_length > max_input_length:
        raise RuntimeError(
            "Prompt length exceeds max_input_length before generation. "
            f"prompt_length={prompt_length}, max_input_length={max_input_length}"
        )

    with torch.no_grad():
        generated = loaded_model.model.generate(
            **encoded,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    generated_tokens = generated[0][prompt_length:]
    generated_text = tokenizer.decode(generated_tokens, skip_special_tokens=True)
    return generated_text.strip()
