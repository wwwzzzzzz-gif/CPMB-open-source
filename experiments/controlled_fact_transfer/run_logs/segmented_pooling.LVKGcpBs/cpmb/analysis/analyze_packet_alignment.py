from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

try:
    from cpmb.data.input_builders import (
        build_cpmb_receiver_prompt,
        build_cpmb_sender_prompt,
        build_text_comm_prompt,
    )
    from cpmb.data.sample_formats import QASample
    from cpmb.utils.config import get_project_paths
    from cpmb.utils.prompt_budgeting import fit_prompt_with_variable_text_to_budget
except ImportError:
    sys.path.append(str(Path(__file__).resolve().parents[2]))
    from cpmb.data.input_builders import (
        build_cpmb_receiver_prompt,
        build_cpmb_sender_prompt,
        build_text_comm_prompt,
    )
    from cpmb.data.sample_formats import QASample
    from cpmb.utils.config import get_project_paths
    from cpmb.utils.prompt_budgeting import fit_prompt_with_variable_text_to_budget


torch = None
DataLoader = None
Subset = None
CPMBTrainDataset = None
TrainBatch = None
cpmb_collate_fn = None
CPMBModel = None


DEFAULT_OUTPUT_DIR = (
    "artifacts/analysis/packet_alignment/qasper_llama_mistral_v03"
)
DEFAULT_SENDER_MODEL = "meta-llama/Llama-3.1-8B-Instruct"
DEFAULT_RECEIVER_MODEL = "mistralai/Mistral-7B-Instruct-v0.3"


def import_runtime_dependencies() -> None:
    global torch
    global DataLoader
    global Subset
    global CPMBTrainDataset
    global TrainBatch
    global cpmb_collate_fn
    global CPMBModel

    try:
        import torch as torch_module
        from torch.utils.data import DataLoader as DataLoaderClass
        from torch.utils.data import Subset as SubsetClass

        from cpmb.data.train_dataset import (
            CPMBTrainDataset as CPMBTrainDatasetClass,
            TrainBatch as TrainBatchClass,
            cpmb_collate_fn as cpmb_collate_function,
        )
        from cpmb.models.cpmb_model import CPMBModel as CPMBModelClass
    except ImportError as exc:
        raise ImportError(
            "torch and the CPMB runtime modules are required to run packet "
            "alignment. Install the project ML dependencies, or use --help for "
            "argument inspection only."
        ) from exc

    torch = torch_module
    DataLoader = DataLoaderClass
    Subset = SubsetClass
    CPMBTrainDataset = CPMBTrainDatasetClass
    TrainBatch = TrainBatchClass
    cpmb_collate_fn = cpmb_collate_function
    CPMBModel = CPMBModelClass


@dataclass(frozen=True)
class AlignmentRunConfig:
    data_path: str
    checkpoint_path: str
    sender_model_path: str
    receiver_model_path: str
    output_dir: str
    packet_cache_dir: str | None
    use_sender_cache_only: bool
    max_samples: int | None
    sample_mode: str
    shuffle_samples: bool
    sample_seed: int
    pooling_mode: str
    batch_size: int
    max_context_tokens: int
    max_text_comm_tokens: int
    max_receiver_input_length: int
    sender_layers: list[int]
    receiver_layers: list[int]
    receiver_inject_layer_indices: list[int]
    sender_path: str
    reader_path: str
    packet_length: int
    packet_proj_dim: int
    t_sel: int
    t_cand: int
    candidate_pool_mode: str
    candidate_pool_start_ratio: float
    candidate_pool_end_ratio: float
    selection_window_size: int
    selection_per_window_quota: int
    redundancy_radius: int
    tau_red: float
    lambda_v: float
    lambda_q: float
    lambda_r: float
    eta_v: float
    eta_k: float
    eta_d: float
    sender_projection_rank: int
    packet_pooling_mode: str
    receiver_projection_rank: int
    receiver_use_token_gate: bool
    dtype: str
    device: str
    seed: int
    ridge_alpha: float
    save_representations: bool
    plot: bool
    include_no_comm: bool
    include_receiver_cpmb_hidden: bool
    include_shuffled_packet: bool
    save_debug_prompts: bool
    debug_samples: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def parse_layer_indices(raw_value: str) -> list[int]:
    values = [int(item.strip()) for item in raw_value.split(",") if item.strip()]
    if not values:
        raise ValueError("Layer list must not be empty.")
    return values


def resolve_default_data_path() -> Path:
    paths = get_project_paths()
    candidates = (
        paths.data.truncated / "qasper" / "qasper_validation_trunc16384.jsonl",
        paths.data.truncated / "qasper" / "qasper_val_trunc16384.jsonl",
        paths.data.truncated / "qasper" / "qasper_validation_trunc4096.jsonl",
        paths.data.truncated / "qasper" / "qasper_test_trunc4096.jsonl",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[0]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Analyze cross-model alignment between sender V-cache, CPMB packets, "
            "and receiver text-communication hidden states."
        )
    )
    parser.add_argument("--data_path", type=Path, default=resolve_default_data_path())
    parser.add_argument("--checkpoint_path", type=Path, required=True)
    parser.add_argument("--sender_model_path", type=str, default=DEFAULT_SENDER_MODEL)
    parser.add_argument("--receiver_model_path", type=str, default=DEFAULT_RECEIVER_MODEL)
    parser.add_argument("--output_dir", type=Path, default=Path(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--packet_cache_dir", type=Path, default=None)
    parser.add_argument("--use_sender_cache_only", action="store_true")
    parser.add_argument("--max_samples", type=int, default=64)
    parser.add_argument("--shuffle_samples", action="store_true", default=False)
    parser.add_argument("--sample_seed", type=int, default=None)
    parser.add_argument("--sample_mode", choices=("first", "random"), default="first")
    parser.add_argument("--pooling_mode", choices=("mean", "last_token"), default="mean")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--max_context_tokens", type=int, default=16384)
    parser.add_argument("--max_text_comm_tokens", type=int, default=None)
    parser.add_argument("--max_receiver_input_length", type=int, default=4096)
    parser.add_argument("--sender_layers", type=str, default="12,16,20,24")
    parser.add_argument("--receiver_layers", type=str, default="12,16,20,24")
    parser.add_argument("--receiver_inject_layer_indices", type=str, default="10,18,26")
    parser.add_argument("--sender_path", choices=("simplified", "final_v2"), default="final_v2")
    parser.add_argument("--reader_path", choices=("legacy", "final_v2"), default="final_v2")
    parser.add_argument("--packet_length", type=int, default=32)
    parser.add_argument("--packet_proj_dim", type=int, default=256)
    parser.add_argument("--t_sel", type=int, default=192)
    parser.add_argument("--t_cand", type=int, default=288)
    parser.add_argument(
        "--candidate_pool_mode",
        choices=("manual", "auto_band"),
        default="auto_band",
    )
    parser.add_argument("--candidate_pool_start_ratio", type=float, default=0.35)
    parser.add_argument("--candidate_pool_end_ratio", type=float, default=0.80)
    parser.add_argument("--selection_window_size", "--w", dest="selection_window_size", type=int, default=256)
    parser.add_argument("--selection_per_window_quota", "--k_b", dest="selection_per_window_quota", type=int, default=1)
    parser.add_argument("--redundancy_radius", "--r", dest="redundancy_radius", type=int, default=6)
    parser.add_argument("--tau_red", type=float, default=0.90)
    parser.add_argument("--lambda_v", type=float, default=0.55)
    parser.add_argument("--lambda_q", type=float, default=0.30)
    parser.add_argument("--lambda_r", type=float, default=0.15)
    parser.add_argument("--eta_v", type=float, default=0.45)
    parser.add_argument("--eta_k", type=float, default=0.20)
    parser.add_argument("--eta_d", type=float, default=0.35)
    parser.add_argument("--sender_projection_rank", "--r_f", dest="sender_projection_rank", type=int, default=64)
    parser.add_argument(
        "--packet_pooling_mode",
        choices=("simple", "low_rank_v1", "segmented_low_rank_v1"),
        default="low_rank_v1",
    )
    parser.add_argument("--receiver_projection_rank", type=int, default=64)
    parser.add_argument("--receiver_use_token_gate", type=int, choices=(0, 1), default=1)
    parser.add_argument("--dtype", choices=("auto", "fp32", "fp16", "bf16"), default="bf16")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ridge_alpha", type=float, default=1.0)
    parser.add_argument("--save_representations", action="store_true", default=True)
    parser.add_argument("--no_save_representations", dest="save_representations", action="store_false")
    parser.add_argument("--plot", action="store_true", default=True)
    parser.add_argument("--no_plot", dest="plot", action="store_false")
    parser.add_argument("--include_no_comm", action="store_true", default=True)
    parser.add_argument("--no_no_comm", dest="include_no_comm", action="store_false")
    parser.add_argument("--include_receiver_cpmb_hidden", action="store_true", default=True)
    parser.add_argument(
        "--no_receiver_cpmb_hidden",
        dest="include_receiver_cpmb_hidden",
        action="store_false",
    )
    parser.add_argument("--include_shuffled_packet", action="store_true", default=True)
    parser.add_argument("--no_shuffled_packet", dest="include_shuffled_packet", action="store_false")
    parser.add_argument("--save_debug_prompts", action="store_true", default=False)
    parser.add_argument("--debug_samples", type=int, default=2)
    return parser


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_torch_dtype(dtype: str, device: str) -> torch.dtype | None:
    if dtype == "auto":
        return None
    if dtype == "fp32":
        return torch.float32
    if dtype == "fp16":
        return torch.float16
    if dtype == "bf16":
        return torch.bfloat16
    raise ValueError(f"Unsupported dtype: {dtype}")


def cast_loaded_backbones(model: CPMBModel, dtype: str) -> None:
    target_dtype = resolve_torch_dtype(dtype, model.loaded_receiver_model.device)
    if target_dtype is None:
        return
    if model.loaded_sender_model is not None:
        model.loaded_sender_model.model.to(dtype=target_dtype)
    model.loaded_receiver_model.model.to(dtype=target_dtype)


def validate_config(config: AlignmentRunConfig) -> None:
    if config.batch_size != 1:
        raise ValueError("Only --batch_size 1 is supported for this analysis path.")
    if config.max_samples is not None and config.max_samples <= 0:
        raise ValueError("--max_samples must be positive when provided.")
    if config.sample_mode not in {"first", "random"}:
        raise ValueError("--sample_mode must be one of: first, random.")
    if config.pooling_mode not in {"mean", "last_token"}:
        raise ValueError("--pooling_mode must be one of: mean, last_token.")
    if config.debug_samples < 0:
        raise ValueError("--debug_samples must be non-negative.")
    if config.max_context_tokens <= 0 or config.max_text_comm_tokens <= 0:
        raise ValueError("Token budgets must be positive.")
    if config.max_receiver_input_length <= 0:
        raise ValueError("--max_receiver_input_length must be positive.")
    if config.ridge_alpha < 0.0:
        raise ValueError("--ridge_alpha must be non-negative.")
    if not Path(config.data_path).is_file():
        raise FileNotFoundError(f"Input data does not exist: {config.data_path}")
    if not Path(config.checkpoint_path).is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {config.checkpoint_path}")
    if config.use_sender_cache_only:
        if config.packet_cache_dir is None:
            raise ValueError("--use_sender_cache_only requires --packet_cache_dir.")
        if not Path(config.packet_cache_dir).is_dir():
            raise FileNotFoundError(
                f"Packet cache dir does not exist: {config.packet_cache_dir}"
            )


def mean_pool_sequence(sequence: torch.Tensor) -> torch.Tensor:
    if sequence.ndim != 2:
        raise RuntimeError(f"Expected [seq, dim] tensor, got {tuple(sequence.shape)}")
    return sequence.float().mean(dim=0)


def pool_cached_sender_v(
    cached_sender_state: Any,
    sender_layers: list[int],
) -> torch.Tensor:
    layer_vectors = []
    available_layers = sorted(int(layer) for layer in cached_sender_state.layer_values.keys())
    for layer_index in sender_layers:
        resolved_layer = layer_index
        if resolved_layer < 0 and available_layers:
            resolved_layer = available_layers[resolved_layer]
        if resolved_layer not in cached_sender_state.layer_values:
            raise KeyError(
                "Cached sender state is missing a requested raw V layer. "
                f"requested={layer_index}, available={available_layers}, "
                f"sample_id={cached_sender_state.sample_id}"
            )
        layer_vectors.append(
            mean_pool_sequence(cached_sender_state.layer_values[resolved_layer])
        )
    return torch.stack(layer_vectors, dim=0).mean(dim=0).detach().cpu()


def build_single_sample_batch(
    sample_id: str,
    question: str,
    context: str,
    answer: str,
    cached_sender_state: Any | None,
) -> TrainBatch:
    return TrainBatch(
        sample_ids=[sample_id],
        questions=[question],
        contexts=[context],
        answers=[answer],
        cached_sender_states=[cached_sender_state],
        teacher_topk_entries=[None],
    )


def get_or_extract_sender_state(model: CPMBModel, batch: TrainBatch) -> Any:
    cached_sender_state = batch.cached_sender_states[0]
    if cached_sender_state is not None:
        return cached_sender_state
    sample = QASample(
        sample_id=batch.sample_ids[0],
        question=batch.questions[0],
        context=batch.contexts[0],
        answer=batch.answers[0],
    )
    return model.sender_packet_builder.extract_sender_state(sample)


def project_packet_to_receiver_space(
    reader: ReceiverPacketReader,
    packet_batch: torch.Tensor,
) -> torch.Tensor | None:
    projected_by_layer = []
    for layer_index in reader.inject_layer_indices:
        adapter = reader.adapters[str(layer_index)]
        packet_for_projection = packet_batch
        if reader.reader_path == "legacy":
            projector_key = str(layer_index)
            if projector_key in reader.packet_projectors:
                projector = reader.packet_projectors[projector_key]
                packet_for_projection = packet_for_projection.to(
                    device=projector.weight.device,
                    dtype=projector.weight.dtype,
                )
                projected = projector(packet_for_projection)
            elif packet_for_projection.shape[-1] == reader.hidden_size:
                projected = packet_for_projection
            else:
                continue
        else:
            if not hasattr(adapter, "vz_down_proj") or not hasattr(adapter, "vz_up_proj"):
                continue
            proj_device = adapter.vz_down_proj.weight.device
            proj_dtype = adapter.vz_down_proj.weight.dtype
            packet_for_projection = packet_for_projection.to(
                device=proj_device,
                dtype=proj_dtype,
            )
            projected = adapter.vz_up_proj(adapter.vz_down_proj(packet_for_projection))
        projected_by_layer.append(projected.float())

    if not projected_by_layer:
        return None
    return torch.stack(projected_by_layer, dim=0).mean(dim=0).mean(dim=1).detach().cpu()


def make_shuffled_packet(
    packet_batch: torch.Tensor,
    sample_index: int,
    seed: int,
) -> torch.Tensor:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed) * 1_000_003 + int(sample_index))
    permutation = torch.randperm(packet_batch.shape[1], generator=generator).to(
        packet_batch.device
    )
    return packet_batch.index_select(1, permutation)


def resolve_hidden_state_index(layer_index: int, hidden_state_count: int) -> int:
    num_layers = hidden_state_count - 1
    resolved = layer_index
    if resolved < 0:
        resolved = num_layers + resolved
    if resolved < 0 or resolved >= num_layers:
        raise IndexError(
            f"Receiver layer index out of range: layer={layer_index}, num_layers={num_layers}"
        )
    return resolved + 1


def pool_hidden_layers(
    hidden_states: tuple[torch.Tensor, ...],
    attention_mask: torch.Tensor,
    receiver_layers: list[int],
    pooling_mode: str,
) -> torch.Tensor:
    mask = attention_mask.to(device=hidden_states[0].device)
    pooled_layers = []
    for layer_index in receiver_layers:
        hidden_index = resolve_hidden_state_index(layer_index, len(hidden_states))
        layer_hidden = hidden_states[hidden_index].float()
        layer_mask = mask.to(device=layer_hidden.device, dtype=layer_hidden.dtype)
        if pooling_mode == "mean":
            pooled = (
                (layer_hidden * layer_mask.unsqueeze(-1)).sum(dim=1)
                / layer_mask.sum(dim=1, keepdim=True).clamp_min(1.0)
            )
        elif pooling_mode == "last_token":
            token_positions = torch.arange(
                layer_mask.shape[1],
                device=layer_mask.device,
            ).unsqueeze(0)
            last_indices = (token_positions * layer_mask.long()).max(dim=1).values
            batch_indices = torch.arange(layer_hidden.shape[0], device=layer_hidden.device)
            pooled = layer_hidden[batch_indices, last_indices]
        else:
            raise ValueError(f"Unsupported pooling_mode: {pooling_mode}")
        pooled_layers.append(pooled.detach().cpu())
    return torch.stack(pooled_layers, dim=0).mean(dim=0)


def extract_receiver_hidden_pool(
    loaded_receiver_model: Any,
    prompt: str,
    receiver_layers: list[int],
    max_input_length: int,
    pooling_mode: str,
) -> torch.Tensor:
    tokenizer = loaded_receiver_model.tokenizer
    encoded = tokenizer(prompt, return_tensors="pt", truncation=False)
    prompt_length = int(encoded["input_ids"].shape[1])
    if prompt_length > max_input_length:
        raise RuntimeError(
            "Receiver prompt exceeds max_input_length before hidden extraction. "
            f"prompt_length={prompt_length}, max_input_length={max_input_length}"
        )
    encoded = {key: value.to(loaded_receiver_model.device) for key, value in encoded.items()}

    with torch.no_grad():
        outputs = loaded_receiver_model.model(
            **encoded,
            use_cache=False,
            output_hidden_states=True,
            return_dict=True,
        )

    hidden_states = outputs.hidden_states
    if hidden_states is None:
        raise RuntimeError("Receiver model did not return hidden_states.")
    attention_mask = encoded.get("attention_mask")
    if attention_mask is None:
        attention_mask = torch.ones_like(encoded["input_ids"])
    return pool_hidden_layers(
        hidden_states=hidden_states,
        attention_mask=attention_mask,
        receiver_layers=receiver_layers,
        pooling_mode=pooling_mode,
    )[0]


def extract_receiver_cpmb_hidden_pool(
    model: CPMBModel,
    question: str,
    packet_batch: torch.Tensor,
    receiver_layers: list[int],
    max_input_length: int,
    pooling_mode: str,
) -> tuple[torch.Tensor, Any]:
    receiver_output = model.receiver_packet_reader.extract_hidden_batch(
        tokenizer=model.loaded_receiver_model.tokenizer,
        device=model.loaded_receiver_model.device,
        questions=[question],
        packet_batch=packet_batch,
        max_input_length=max_input_length,
    )
    if receiver_output.hidden_states is None:
        raise RuntimeError("receiver CPMB hidden extraction returned no hidden states.")
    attention_mask = receiver_output.attention_mask
    if attention_mask is None:
        hidden_shape = receiver_output.hidden_states[0].shape[:2]
        attention_mask = torch.ones(hidden_shape, device=receiver_output.hidden_states[0].device)
    pooled = pool_hidden_layers(
        hidden_states=receiver_output.hidden_states,
        attention_mask=attention_mask,
        receiver_layers=receiver_layers,
        pooling_mode=pooling_mode,
    )
    return pooled[0], receiver_output


def build_text_comm_prompt_to_budget(
    question: str,
    context: str,
    tokenizer: Any,
    max_input_length: int,
) -> str:
    prepared = fit_prompt_with_variable_text_to_budget(
        build_prompt=lambda adjusted_context: build_text_comm_prompt(
            question,
            adjusted_context,
        ),
        variable_text=context,
        tokenizer=tokenizer,
        max_input_length=max_input_length,
        variable_name="context",
    )
    return prepared.prompt


def count_prompt_tokens(tokenizer: Any, prompt: str) -> int:
    return len(tokenizer(prompt, add_special_tokens=True)["input_ids"])


def build_debug_prompt_record(
    sample_id: str,
    question: str,
    context: str,
    sender_prompt: str,
    receiver_text_prompt: str,
    receiver_no_comm_prompt: str,
    tokenizer: Any,
    packet_metadata: dict[str, Any],
) -> dict[str, Any]:
    return {
        "sample_id": sample_id,
        "question": question,
        "sender_prompt": sender_prompt[:1000],
        "receiver_text_prompt": receiver_text_prompt[:1000],
        "receiver_no_comm_prompt": receiver_no_comm_prompt[:1000],
        "sender_prompt_token_length": packet_metadata.get("sender_prompt_token_length"),
        "receiver_text_prompt_token_length": count_prompt_tokens(
            tokenizer,
            receiver_text_prompt,
        ),
        "receiver_no_comm_prompt_token_length": count_prompt_tokens(
            tokenizer,
            receiver_no_comm_prompt,
        ),
        "context_token_length": packet_metadata.get("context_token_length"),
        "prompt_was_truncated": packet_metadata.get("prompt_was_truncated"),
    }


def linear_cka(x: torch.Tensor, y: torch.Tensor) -> float:
    if x.shape[0] != y.shape[0]:
        raise ValueError("CKA inputs must have the same sample count.")
    if x.shape[0] < 2:
        return float("nan")
    x = x.double()
    y = y.double()
    x = x - x.mean(dim=0, keepdim=True)
    y = y - y.mean(dim=0, keepdim=True)
    xty = x.T @ y
    xtx = x.T @ x
    yty = y.T @ y
    numerator = (xty * xty).sum()
    denominator = torch.linalg.matrix_norm(xtx) * torch.linalg.matrix_norm(yty)
    if float(denominator.item()) == 0.0:
        return float("nan")
    return float((numerator / denominator).item())


def cosine_retrieval_metrics(
    query: torch.Tensor,
    target: torch.Tensor,
) -> dict[str, float]:
    if query.shape != target.shape:
        raise ValueError(
            "Direct retrieval requires query and target dimensions to match. "
            f"query={tuple(query.shape)}, target={tuple(target.shape)}"
        )
    n = int(query.shape[0])
    if n == 0:
        return {}
    query_norm = torch.nn.functional.normalize(query.float(), dim=1)
    target_norm = torch.nn.functional.normalize(target.float(), dim=1)
    similarities = query_norm @ target_norm.T
    ranks = []
    for row_index in range(n):
        order = torch.argsort(similarities[row_index], descending=True)
        rank = int((order == row_index).nonzero(as_tuple=False)[0].item()) + 1
        ranks.append(rank)
    positive = similarities.diag()
    if n > 1:
        negative = similarities.clone()
        negative.fill_diagonal_(-float("inf"))
        hardest_negative = negative.max(dim=1).values
        hardest_negative_mean = float(hardest_negative.mean().item())
    else:
        hardest_negative_mean = float("nan")
    top5_k = min(5, n)
    return {
        "top1": float(sum(rank <= 1 for rank in ranks) / n),
        "top5": float(sum(rank <= top5_k for rank in ranks) / n),
        "mrr": float(sum(1.0 / rank for rank in ranks) / n),
        "mean_positive_cosine": float(positive.mean().item()),
        "mean_hardest_negative_cosine": hardest_negative_mean,
        "n_eval": float(n),
    }


def split_train_eval_indices(n: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    if n < 2:
        return torch.arange(n), torch.arange(0)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    permutation = torch.randperm(n, generator=generator)
    train_count = max(1, min(n - 1, n // 2))
    return permutation[:train_count], permutation[train_count:]


def linear_aligned_retrieval_metrics(
    query: torch.Tensor,
    target: torch.Tensor,
    seed: int,
    ridge_alpha: float,
) -> dict[str, float]:
    if query.shape[0] != target.shape[0]:
        raise ValueError("Linear aligned retrieval inputs must share sample count.")
    train_indices, eval_indices = split_train_eval_indices(int(query.shape[0]), seed)
    if int(eval_indices.numel()) == 0:
        return {}

    x_train = query[train_indices].double()
    y_train = target[train_indices].double()
    x_eval = query[eval_indices].double()
    y_eval = target[eval_indices].float()
    x_mean = x_train.mean(dim=0, keepdim=True)
    y_mean = y_train.mean(dim=0, keepdim=True)
    x_centered = x_train - x_mean
    y_centered = y_train - y_mean
    x_eval_centered = x_eval - x_mean

    if x_centered.shape[1] <= x_centered.shape[0]:
        identity = torch.eye(x_centered.shape[1], dtype=x_centered.dtype)
        lhs = x_centered.T @ x_centered + float(ridge_alpha) * identity
        rhs = x_centered.T @ y_centered
        try:
            weights = torch.linalg.solve(lhs, rhs)
        except RuntimeError:
            weights = torch.linalg.pinv(lhs) @ rhs
        predicted = (x_eval_centered @ weights + y_mean).float()
    else:
        identity = torch.eye(x_centered.shape[0], dtype=x_centered.dtype)
        lhs = x_centered @ x_centered.T + float(ridge_alpha) * identity
        try:
            dual_coefficients = torch.linalg.solve(lhs, y_centered)
        except RuntimeError:
            dual_coefficients = torch.linalg.pinv(lhs) @ y_centered
        predicted = (
            x_eval_centered @ x_centered.T @ dual_coefficients + y_mean
        ).float()
    return cosine_retrieval_metrics(predicted, y_eval)


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def json_safe(value: Any) -> Any:
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_safe(item) for item in value]
    return value


def save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(json_safe(payload), handle, ensure_ascii=False, indent=2)


def maybe_stack(values: list[torch.Tensor]) -> torch.Tensor | None:
    if not values:
        return None
    return torch.stack(values, dim=0).cpu()


def find_retrieval_row(
    retrieval_rows: list[dict[str, Any]],
    representation: str,
    mode: str,
) -> dict[str, Any] | None:
    for row in retrieval_rows:
        if row.get("representation") == representation and row.get("mode") == mode:
            return row
    return None


def compute_alignment_gains(
    cka_rows: list[dict[str, Any]],
    retrieval_rows: list[dict[str, Any]],
) -> tuple[dict[str, float], list[str]]:
    gains: dict[str, float] = {}
    skipped: list[str] = []
    cka_by_name = {row["representation"]: row["cka"] for row in cka_rows}
    if "receiver_cpmb_hidden" in cka_by_name and "receiver_no_comm_hidden" in cka_by_name:
        gains["cka_receiver_cpmb_minus_no_comm"] = (
            cka_by_name["receiver_cpmb_hidden"] - cka_by_name["receiver_no_comm_hidden"]
        )
    else:
        skipped.append("cka gain requires receiver_cpmb_hidden and receiver_no_comm_hidden")

    cpmb_direct = find_retrieval_row(
        retrieval_rows,
        representation="receiver_cpmb_hidden",
        mode="direct",
    )
    no_comm_direct = find_retrieval_row(
        retrieval_rows,
        representation="receiver_no_comm_hidden",
        mode="direct",
    )
    if cpmb_direct is not None and no_comm_direct is not None:
        gains["direct_top1_receiver_cpmb_minus_no_comm"] = (
            cpmb_direct["top1"] - no_comm_direct["top1"]
        )
        gains["direct_mrr_receiver_cpmb_minus_no_comm"] = (
            cpmb_direct["mrr"] - no_comm_direct["mrr"]
        )
    else:
        skipped.append(
            "direct retrieval gains require direct rows for receiver_cpmb_hidden "
            "and receiver_no_comm_hidden"
        )
    return gains, skipped


def compute_metrics(
    representations: dict[str, torch.Tensor | None],
    seed: int,
    ridge_alpha: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    target = representations["receiver_text_hidden"]
    if target is None:
        raise RuntimeError("receiver_text_hidden is required for metrics.")
    cka_rows = []
    retrieval_rows = []
    metrics_json: dict[str, Any] = {"cka": {}, "retrieval": {}}

    candidate_names = [
        "raw_sender_v",
        "cpmb_packet_raw_pool",
        "cpmb_packet_receiver_pool",
        "receiver_cpmb_hidden",
        "receiver_no_comm_hidden",
        "shuffled_packet",
    ]
    for name in candidate_names:
        value = representations.get(name)
        if value is None:
            continue
        cka_value = linear_cka(value, target)
        cka_row = {
            "representation": name,
            "target": "receiver_text_hidden",
            "cka": cka_value,
            "n_samples": int(value.shape[0]),
            "dim": int(value.shape[1]),
            "target_dim": int(target.shape[1]),
        }
        cka_rows.append(cka_row)
        metrics_json["cka"][name] = cka_row

        retrieval_entries = []
        if value.shape[1] == target.shape[1]:
            direct = cosine_retrieval_metrics(value, target)
            direct_row = {
                "representation": name,
                "target": "receiver_text_hidden",
                "mode": "direct",
                **direct,
            }
            retrieval_rows.append(direct_row)
            retrieval_entries.append(direct_row)

        aligned = linear_aligned_retrieval_metrics(
            value,
            target,
            seed=seed,
            ridge_alpha=ridge_alpha,
        )
        if aligned:
            aligned_row = {
                "representation": name,
                "target": "receiver_text_hidden",
                "mode": "linear_aligned_retrieval",
                **aligned,
            }
            retrieval_rows.append(aligned_row)
            retrieval_entries.append(aligned_row)
        metrics_json["retrieval"][name] = retrieval_entries

    gains, skipped_gains = compute_alignment_gains(cka_rows, retrieval_rows)
    metrics_json["alignment_gains"] = gains
    if skipped_gains:
        metrics_json["alignment_gain_notes"] = skipped_gains

    return cka_rows, retrieval_rows, metrics_json


def plot_cka_bar(cka_rows: list[dict[str, Any]], output_path: Path) -> str:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        return f"skipped: matplotlib unavailable ({exc})"

    labels = [row["representation"] for row in cka_rows]
    values = [row["cka"] if row["cka"] == row["cka"] else 0.0 for row in cka_rows]
    fig, axis = plt.subplots(figsize=(10, 4.8))
    axis.bar(labels, values, color="#3b82f6")
    axis.set_ylabel("Linear CKA")
    axis.set_ylim(0.0, max(1.0, max(values, default=0.0) * 1.1))
    axis.tick_params(axis="x", rotation=30)
    axis.set_title("Alignment to receiver_text_hidden")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return "written"


def prepare_for_tsne(tensor: torch.Tensor, target_dim: int) -> torch.Tensor:
    x = tensor.float()
    x = (x - x.mean(dim=0, keepdim=True)) / x.std(dim=0, keepdim=True).clamp_min(1e-6)
    if x.shape[1] <= target_dim:
        return x
    _, _, v = torch.pca_lowrank(x, q=target_dim)
    return x @ v[:, :target_dim]


def plot_tsne(
    representations: dict[str, torch.Tensor | None],
    output_path: Path,
    seed: int,
) -> str:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.manifold import TSNE
    except ImportError as exc:
        return f"skipped: sklearn/matplotlib unavailable ({exc})"

    candidate_names = [
        "raw_sender_v",
        "cpmb_packet_receiver_pool",
        "receiver_no_comm_hidden",
        "receiver_cpmb_hidden",
        "receiver_text_hidden",
    ]
    names = [name for name in candidate_names if representations.get(name) is not None]
    if "cpmb_packet_receiver_pool" not in names and representations.get("cpmb_packet_raw_pool") is not None:
        names.insert(1, "cpmb_packet_raw_pool")
    tensors = [representations[name] for name in names]
    if len(tensors) < 2 or any(tensor is None for tensor in tensors):
        return "skipped: missing required representations"
    assert all(tensor is not None for tensor in tensors)
    n_samples = int(tensors[0].shape[0])
    total_points = n_samples * len(tensors)
    if n_samples < 2 or total_points < 6:
        return "skipped: not enough samples for t-SNE"

    target_dim = min(50, n_samples - 1, *(int(tensor.shape[1]) for tensor in tensors))
    if target_dim < 2:
        return "skipped: common PCA dimension is < 2"
    projected = [prepare_for_tsne(tensor, target_dim) for tensor in tensors]
    combined = torch.cat(projected, dim=0).numpy()
    perplexity = min(30, max(2, total_points // 4))
    tsne = TSNE(
        n_components=2,
        perplexity=perplexity,
        init="pca",
        learning_rate="auto",
        random_state=seed,
    )
    coords = tsne.fit_transform(combined)

    fig, axis = plt.subplots(figsize=(8, 6))
    start = 0
    colors = ["#475569", "#16a34a", "#f59e0b", "#7c3aed", "#dc2626", "#0891b2"]
    markers = ["o", "s", "^", "D", "P", "X"]
    for name, color, marker in zip(names, colors, markers):
        end = start + n_samples
        axis.scatter(
            coords[start:end, 0],
            coords[start:end, 1],
            s=26,
            label=name,
            alpha=0.82,
            color=color,
            marker=marker,
        )
        start = end
    axis.set_xticks([])
    axis.set_yticks([])
    axis.legend(frameon=False)
    axis.set_title("Packet Alignment t-SNE")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return "written"


def select_sample_indices(total_samples: int, config: AlignmentRunConfig) -> list[int]:
    indices = list(range(total_samples))
    if config.sample_mode == "random" or config.shuffle_samples:
        random.Random(config.sample_seed).shuffle(indices)
    if config.max_samples is not None:
        indices = indices[: config.max_samples]
    return indices


def extract_all_representations(
    model: CPMBModel,
    config: AlignmentRunConfig,
) -> tuple[
    dict[str, torch.Tensor | None],
    list[str],
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, Any],
]:
    base_dataset = CPMBTrainDataset(
        input_path=config.data_path,
        packet_cache_dir=config.packet_cache_dir,
        require_sender_cache=config.use_sender_cache_only,
        max_samples=None,
    )
    sample_indices = select_sample_indices(len(base_dataset), config)
    dataset = Subset(base_dataset, sample_indices)
    print(
        "[packet_alignment] selected_samples="
        f"{len(sample_indices)}/{len(base_dataset)} "
        f"sample_mode={config.sample_mode} "
        f"shuffle_samples={int(config.shuffle_samples)} "
        f"sample_seed={config.sample_seed}",
        flush=True,
    )
    loader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=False,
        collate_fn=cpmb_collate_fn,
    )

    sample_ids = []
    sample_metadata = []
    raw_sender_v = []
    cpmb_packet_raw_pool = []
    cpmb_packet_receiver_pool = []
    receiver_text_hidden = []
    receiver_no_comm_hidden = []
    receiver_cpmb_hidden = []
    shuffled_packet = []
    debug_prompts = []
    extraction_metadata: dict[str, Any] = {
        "receiver_cpmb_hidden_available": bool(config.include_receiver_cpmb_hidden),
        "receiver_cpmb_hidden_unavailable_reason": None,
    }

    for sample_index, batch in enumerate(loader):
        sender_state = get_or_extract_sender_state(model, batch)
        batch_with_state = build_single_sample_batch(
            sample_id=batch.sample_ids[0],
            question=batch.questions[0],
            context=batch.contexts[0],
            answer=batch.answers[0],
            cached_sender_state=sender_state,
        )
        with torch.no_grad():
            packet_output = model.build_packet_batch(batch_with_state)
        packet_batch = packet_output.stacked_packet_tensor
        packet_receiver_pool = project_packet_to_receiver_space(
            model.receiver_packet_reader,
            packet_batch,
        )

        text_prompt = build_text_comm_prompt_to_budget(
            question=batch.questions[0],
            context=batch.contexts[0],
            tokenizer=model.loaded_receiver_model.tokenizer,
            max_input_length=config.max_text_comm_tokens,
        )
        no_comm_prompt = build_cpmb_receiver_prompt(batch.questions[0])
        receiver_text_hidden.append(
            extract_receiver_hidden_pool(
                loaded_receiver_model=model.loaded_receiver_model,
                prompt=text_prompt,
                receiver_layers=config.receiver_layers,
                max_input_length=config.max_text_comm_tokens,
                pooling_mode=config.pooling_mode,
            )
        )
        if config.include_no_comm:
            receiver_no_comm_hidden.append(
                extract_receiver_hidden_pool(
                    loaded_receiver_model=model.loaded_receiver_model,
                    prompt=no_comm_prompt,
                    receiver_layers=config.receiver_layers,
                    max_input_length=config.max_receiver_input_length,
                    pooling_mode=config.pooling_mode,
                )
            )
        receiver_cpmb_output = None
        if extraction_metadata["receiver_cpmb_hidden_available"]:
            try:
                pooled_cpmb_hidden, receiver_cpmb_output = extract_receiver_cpmb_hidden_pool(
                    model=model,
                    question=batch.questions[0],
                    packet_batch=packet_batch,
                    receiver_layers=config.receiver_layers,
                    max_input_length=config.max_receiver_input_length,
                    pooling_mode=config.pooling_mode,
                )
                receiver_cpmb_hidden.append(pooled_cpmb_hidden)
            except Exception as exc:
                extraction_metadata["receiver_cpmb_hidden_available"] = False
                extraction_metadata["receiver_cpmb_hidden_unavailable_reason"] = (
                    f"{type(exc).__name__}: {exc}"
                )
                receiver_cpmb_hidden = []
                print(
                    "[packet_alignment] receiver_cpmb_hidden unavailable: "
                    f"{extraction_metadata['receiver_cpmb_hidden_unavailable_reason']}",
                    flush=True,
                )

        raw_sender_v.append(pool_cached_sender_v(sender_state, config.sender_layers))
        cpmb_packet_raw_pool.append(packet_batch[0].float().mean(dim=0).detach().cpu())
        if packet_receiver_pool is not None:
            cpmb_packet_receiver_pool.append(packet_receiver_pool[0])

        if config.include_shuffled_packet:
            shuffled = make_shuffled_packet(packet_batch, sample_index, config.seed)
            shuffled_receiver_pool = project_packet_to_receiver_space(
                model.receiver_packet_reader,
                shuffled,
            )
            if shuffled_receiver_pool is not None:
                shuffled_packet.append(shuffled_receiver_pool[0])
            else:
                shuffled_packet.append(shuffled[0].float().mean(dim=0).detach().cpu())

        packet_metadata = packet_output.packets[0].metadata
        if config.save_debug_prompts and len(debug_prompts) < config.debug_samples:
            debug_prompts.append(
                build_debug_prompt_record(
                    sample_id=batch.sample_ids[0],
                    question=batch.questions[0],
                    context=batch.contexts[0],
                    sender_prompt=build_cpmb_sender_prompt(
                        batch.questions[0],
                        batch.contexts[0],
                    ),
                    receiver_text_prompt=text_prompt,
                    receiver_no_comm_prompt=no_comm_prompt,
                    tokenizer=model.loaded_receiver_model.tokenizer,
                    packet_metadata=packet_metadata,
                )
            )
        sample_ids.append(batch.sample_ids[0])
        sample_metadata.append(
            {
                "sample_id": batch.sample_ids[0],
                "sender_prompt_token_length": packet_metadata.get("sender_prompt_token_length"),
                "context_token_length": packet_metadata.get("context_token_length"),
                "prompt_was_truncated": packet_metadata.get("prompt_was_truncated"),
                "packet_shape": list(packet_batch.shape),
                "packet_space": packet_metadata.get("packet_space"),
                "sender_path": packet_metadata.get("sender_path"),
                "packet_pooling_mode": packet_metadata.get("packet_pooling_mode"),
                "receiver_projected_packet_available": packet_receiver_pool is not None,
                "receiver_cpmb_hidden_available": receiver_cpmb_output is not None,
            }
        )
        if (sample_index + 1) % 8 == 0:
            print(f"[packet_alignment] processed_samples={sample_index + 1}", flush=True)

    representations = {
        "raw_sender_v": maybe_stack(raw_sender_v),
        "cpmb_packet_raw_pool": maybe_stack(cpmb_packet_raw_pool),
        "cpmb_packet_receiver_pool": maybe_stack(cpmb_packet_receiver_pool),
        "receiver_text_hidden": maybe_stack(receiver_text_hidden),
        "receiver_no_comm_hidden": maybe_stack(receiver_no_comm_hidden),
        "receiver_cpmb_hidden": maybe_stack(receiver_cpmb_hidden),
        "shuffled_packet": maybe_stack(shuffled_packet),
    }
    if representations["receiver_cpmb_hidden"] is None:
        extraction_metadata["receiver_cpmb_hidden_available"] = False
        if extraction_metadata["receiver_cpmb_hidden_unavailable_reason"] is None:
            extraction_metadata["receiver_cpmb_hidden_unavailable_reason"] = (
                "receiver CPMB hidden extraction was disabled or produced no tensors"
            )
    return representations, sample_ids, sample_metadata, debug_prompts, extraction_metadata


def build_config(args: argparse.Namespace) -> AlignmentRunConfig:
    output_dir = args.output_dir.expanduser().resolve()
    data_path = args.data_path.expanduser().resolve()
    checkpoint_path = args.checkpoint_path.expanduser().resolve()
    packet_cache_dir = (
        args.packet_cache_dir.expanduser().resolve()
        if args.packet_cache_dir is not None
        else None
    )
    max_text_comm_tokens = (
        args.max_text_comm_tokens
        if args.max_text_comm_tokens is not None
        else args.max_context_tokens
    )
    sample_seed = args.sample_seed if args.sample_seed is not None else args.seed
    return AlignmentRunConfig(
        data_path=str(data_path),
        checkpoint_path=str(checkpoint_path),
        sender_model_path=args.sender_model_path,
        receiver_model_path=args.receiver_model_path,
        output_dir=str(output_dir),
        packet_cache_dir=str(packet_cache_dir) if packet_cache_dir is not None else None,
        use_sender_cache_only=bool(args.use_sender_cache_only),
        max_samples=args.max_samples,
        sample_mode=args.sample_mode,
        shuffle_samples=bool(args.shuffle_samples),
        sample_seed=sample_seed,
        pooling_mode=args.pooling_mode,
        batch_size=args.batch_size,
        max_context_tokens=args.max_context_tokens,
        max_text_comm_tokens=max_text_comm_tokens,
        max_receiver_input_length=args.max_receiver_input_length,
        sender_layers=parse_layer_indices(args.sender_layers),
        receiver_layers=parse_layer_indices(args.receiver_layers),
        receiver_inject_layer_indices=parse_layer_indices(args.receiver_inject_layer_indices),
        sender_path=args.sender_path,
        reader_path=args.reader_path,
        packet_length=args.packet_length,
        packet_proj_dim=args.packet_proj_dim,
        t_sel=args.t_sel,
        t_cand=args.t_cand,
        candidate_pool_mode=args.candidate_pool_mode,
        candidate_pool_start_ratio=args.candidate_pool_start_ratio,
        candidate_pool_end_ratio=args.candidate_pool_end_ratio,
        selection_window_size=args.selection_window_size,
        selection_per_window_quota=args.selection_per_window_quota,
        redundancy_radius=args.redundancy_radius,
        tau_red=args.tau_red,
        lambda_v=args.lambda_v,
        lambda_q=args.lambda_q,
        lambda_r=args.lambda_r,
        eta_v=args.eta_v,
        eta_k=args.eta_k,
        eta_d=args.eta_d,
        sender_projection_rank=args.sender_projection_rank,
        packet_pooling_mode=args.packet_pooling_mode,
        receiver_projection_rank=args.receiver_projection_rank,
        receiver_use_token_gate=bool(args.receiver_use_token_gate),
        dtype=args.dtype,
        device=args.device,
        seed=args.seed,
        ridge_alpha=args.ridge_alpha,
        save_representations=bool(args.save_representations),
        plot=bool(args.plot),
        include_no_comm=bool(args.include_no_comm),
        include_receiver_cpmb_hidden=bool(args.include_receiver_cpmb_hidden),
        include_shuffled_packet=bool(args.include_shuffled_packet),
        save_debug_prompts=bool(args.save_debug_prompts),
        debug_samples=args.debug_samples,
    )


def main() -> None:
    args = build_arg_parser().parse_args()
    config = build_config(args)
    validate_config(config)
    import_runtime_dependencies()
    set_global_seed(config.seed)
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_json(output_dir / "run_config.json", config.to_dict())

    print(f"[packet_alignment] config: {json.dumps(config.to_dict(), ensure_ascii=False)}")
    model = CPMBModel(
        sender_model_name_or_path=config.sender_model_path,
        receiver_model_name_or_path=config.receiver_model_path,
        device=config.device,
        packet_cache_dir=config.packet_cache_dir,
        use_sender_cache_only=config.use_sender_cache_only,
        sender_path=config.sender_path,
        reader_path=config.reader_path,
        sender_layer_indices=config.sender_layers,
        receiver_inject_layer_indices=config.receiver_inject_layer_indices,
        packet_length=config.packet_length,
        packet_proj_dim=config.packet_proj_dim,
        t_sel=config.t_sel,
        t_cand=config.t_cand,
        candidate_pool_mode=config.candidate_pool_mode,
        candidate_pool_start_ratio=config.candidate_pool_start_ratio,
        candidate_pool_end_ratio=config.candidate_pool_end_ratio,
        selection_window_size=config.selection_window_size,
        selection_per_window_quota=config.selection_per_window_quota,
        redundancy_radius=config.redundancy_radius,
        tau_red=config.tau_red,
        lambda_v=config.lambda_v,
        lambda_q=config.lambda_q,
        lambda_r=config.lambda_r,
        eta_v=config.eta_v,
        eta_k=config.eta_k,
        eta_d=config.eta_d,
        sender_projection_rank=config.sender_projection_rank,
        packet_pooling_mode=config.packet_pooling_mode,
        receiver_projection_rank=config.receiver_projection_rank,
        receiver_use_token_gate=config.receiver_use_token_gate,
        max_sender_input_length=config.max_context_tokens,
    )
    cast_loaded_backbones(model, config.dtype)
    checkpoint = model.load_trainable_checkpoint(config.checkpoint_path)
    model.eval()

    (
        representations,
        sample_ids,
        sample_metadata,
        debug_prompts,
        extraction_metadata,
    ) = extract_all_representations(
        model=model,
        config=config,
    )
    save_json(output_dir / "sample_ids.json", sample_ids)
    if config.save_debug_prompts:
        save_json(output_dir / "debug_prompts.json", debug_prompts)

    cka_rows, retrieval_rows, metrics_payload = compute_metrics(
        representations=representations,
        seed=config.seed,
        ridge_alpha=config.ridge_alpha,
    )
    receiver_projected_available = representations["cpmb_packet_receiver_pool"] is not None
    receiver_cpmb_hidden_available = representations["receiver_cpmb_hidden"] is not None
    checkpoint_metadata = {
        "step": checkpoint.get("step"),
        "epoch": checkpoint.get("epoch"),
        "sender_path": checkpoint.get("sender_path"),
        "reader_path": checkpoint.get("reader_path"),
        "packet_space": checkpoint.get("packet_space"),
        "packet_pooling_mode": checkpoint.get("packet_pooling_mode"),
    }
    metrics_payload.update(
        {
            "sample_count": len(sample_ids),
            "receiver_projected_packet_available": receiver_projected_available,
            "receiver_cpmb_hidden_available": receiver_cpmb_hidden_available,
            "receiver_cpmb_hidden_unavailable_reason": extraction_metadata.get(
                "receiver_cpmb_hidden_unavailable_reason"
            ),
            "pooling_mode": config.pooling_mode,
            "checkpoint_metadata": checkpoint_metadata,
            "sample_metadata": sample_metadata,
        }
    )

    write_csv(
        output_dir / "cka_metrics.csv",
        cka_rows,
        ["representation", "target", "cka", "n_samples", "dim", "target_dim"],
    )
    write_csv(
        output_dir / "retrieval_metrics.csv",
        retrieval_rows,
        [
            "representation",
            "target",
            "mode",
            "top1",
            "top5",
            "mrr",
            "mean_positive_cosine",
            "mean_hardest_negative_cosine",
            "n_eval",
        ],
    )

    plot_status = {}
    if config.plot:
        plot_status["cka_bar"] = plot_cka_bar(
            cka_rows,
            output_dir / "cka_bar.png",
        )
        plot_status["tsne_packet_alignment"] = plot_tsne(
            representations,
            output_dir / "tsne_packet_alignment.png",
            seed=config.seed,
        )
    metrics_payload["plot_status"] = plot_status

    if config.save_representations:
        torch.save(
            {
                "sample_ids": sample_ids,
                "raw_sender_v": representations["raw_sender_v"],
                "cpmb_packet_raw_pool": representations["cpmb_packet_raw_pool"],
                "cpmb_packet_receiver_pool": representations["cpmb_packet_receiver_pool"],
                "receiver_text_hidden": representations["receiver_text_hidden"],
                "receiver_no_comm_hidden": representations["receiver_no_comm_hidden"],
                "receiver_cpmb_hidden": representations["receiver_cpmb_hidden"],
                "shuffled_packet": representations["shuffled_packet"],
                "metadata": {
                    "config": config.to_dict(),
                    "sample_metadata": sample_metadata,
                    "receiver_projected_packet_available": receiver_projected_available,
                    "receiver_cpmb_hidden_available": receiver_cpmb_hidden_available,
                    "pooling_mode": config.pooling_mode,
                    "sample_mode": config.sample_mode,
                    "shuffle_samples": config.shuffle_samples,
                    "sample_seed": config.sample_seed,
                    "receiver_layers": config.receiver_layers,
                    "receiver_inject_layer_indices": config.receiver_inject_layer_indices,
                    "checkpoint_metadata": checkpoint_metadata,
                },
            },
            output_dir / "representations.pt",
        )

    save_json(output_dir / "metrics.json", metrics_payload)
    print(f"[packet_alignment] wrote outputs to: {output_dir}")


if __name__ == "__main__":
    main()
