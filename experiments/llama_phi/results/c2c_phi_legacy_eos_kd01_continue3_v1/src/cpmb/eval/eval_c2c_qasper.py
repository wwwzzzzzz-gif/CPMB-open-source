from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path
from typing import Any

try:
    from cpmb.data.dataset_loader import load_jsonl_dataset
    from cpmb.data.sample_formats import QASample
    from cpmb.eval.answer_postprocess import (
        ANSWER_POSTPROCESS_STOP_PATTERNS,
        postprocess_generated_answer,
    )
    from cpmb.eval.metrics import score_prediction
    from cpmb.eval.model_wrappers import load_tokenizer
    from cpmb.data.c2c_qasper_prompts import (
        PROMPT_STYLE_RECEIVER_QUESTION_ONLY,
        PROMPT_STYLE_SENDER_CONTEXT_QUESTION,
        RECEIVER_CONTEXT_MODES,
        compose_qasper_c2c_prompt,
        normalize_receiver_context_mode,
        receiver_prompt_style_for_mode,
    )
    from cpmb.utils.config import get_project_paths
except ImportError:
    sys.path.append(str(Path(__file__).resolve().parents[2]))
    from cpmb.data.dataset_loader import load_jsonl_dataset
    from cpmb.data.sample_formats import QASample
    from cpmb.eval.answer_postprocess import (
        ANSWER_POSTPROCESS_STOP_PATTERNS,
        postprocess_generated_answer,
    )
    from cpmb.eval.metrics import score_prediction
    from cpmb.eval.model_wrappers import load_tokenizer
    from cpmb.data.c2c_qasper_prompts import (
        PROMPT_STYLE_RECEIVER_QUESTION_ONLY,
        PROMPT_STYLE_SENDER_CONTEXT_QUESTION,
        RECEIVER_CONTEXT_MODES,
        compose_qasper_c2c_prompt,
        normalize_receiver_context_mode,
        receiver_prompt_style_for_mode,
    )
    from cpmb.utils.config import get_project_paths


DEFAULT_SENDER_MODEL_NAME = "meta-llama/Llama-3.1-8B-Instruct"
DEFAULT_RECEIVER_MODEL_NAME = "mistralai/Mistral-7B-Instruct-v0.3"
UNTRAINED_FUSER_WARNING = "untrained fuser; smoke only; not a valid baseline score"


def resolve_default_input_path(split: str = "test") -> Path:
    paths = get_project_paths()
    primary = paths.data.truncated / "qasper" / f"qasper_{split}_trunc16384.jsonl"
    if primary.is_file():
        return primary
    fallback = paths.data.truncated / "qasper" / f"qasper_{split}_trunc4096.jsonl"
    if fallback.is_file():
        return fallback
    return primary


def parse_layer_indices(raw_value: str | list[int] | tuple[int, ...]) -> list[int]:
    if isinstance(raw_value, str):
        values = [int(item.strip()) for item in raw_value.split(",") if item.strip()]
    else:
        values = [int(item) for item in raw_value]
    if not values:
        raise ValueError("Layer index list must not be empty.")
    return values


def build_qasper_prompt_text_and_question_span(
    sample: QASample,
    *,
    prompt_style: str = PROMPT_STYLE_SENDER_CONTEXT_QUESTION,
) -> tuple[str, tuple[int, int]]:
    prompt = compose_qasper_c2c_prompt(
        context=sample.context.strip(),
        question=sample.question.strip(),
        prompt_style=prompt_style,
    )
    return prompt.text, prompt.question_span


def _token_length(tokenizer: Any, text: str) -> int:
    return len(
        tokenizer(
            text,
            add_special_tokens=True,
            truncation=False,
        )["input_ids"]
    )


def build_length_limited_debug_prompt(
    *,
    sample: QASample,
    tokenizer: Any,
    max_length: int,
    side_name: str,
    prompt_style: str,
) -> tuple[str, tuple[int, int], int, int, bool]:
    original_context = sample.context.strip()
    question = sample.question.strip()
    if not question:
        raise ValueError(f"Qasper C2C requires a non-empty question: sample_id={sample.id}")
    prompt_context = (
        ""
        if prompt_style == PROMPT_STYLE_RECEIVER_QUESTION_ONLY
        else original_context
    )
    context_before = (
        0
        if prompt_style == PROMPT_STYLE_RECEIVER_QUESTION_ONLY
        else len(original_context)
    )

    def prompt_for_context(context: str) -> tuple[str, tuple[int, int]]:
        prompt = compose_qasper_c2c_prompt(
            context=context.strip(),
            question=question,
            prompt_style=prompt_style,
            context_char_length_before_truncation=context_before,
        )
        return prompt.text, prompt.question_span

    prompt_text, question_span = prompt_for_context(prompt_context)
    before_length = _token_length(tokenizer, prompt_text)
    if before_length <= int(max_length):
        return prompt_text, question_span, before_length, before_length, False

    if prompt_style == PROMPT_STYLE_RECEIVER_QUESTION_ONLY:
        raise RuntimeError(
            "Qasper C2C receiver question segment exceeds input length in "
            f"question_only mode: sample_id={sample.id}, side={side_name}, "
            f"length={before_length}, max_length={max_length}"
        )

    minimal_text, _minimal_span = prompt_for_context("")
    minimal_length = _token_length(tokenizer, minimal_text)
    if minimal_length > int(max_length):
        raise RuntimeError(
            "Qasper C2C question segment exceeds input length after removing context. "
            f"sample_id={sample.id}, side={side_name}, "
            f"question_length={minimal_length}, max_length={max_length}"
        )

    low = 0
    high = len(prompt_context)
    best_context = ""
    best_length = minimal_length
    while low <= high:
        mid = (low + high) // 2
        candidate = prompt_context[:mid].rstrip()
        candidate_text, _candidate_span = prompt_for_context(candidate)
        candidate_length = _token_length(tokenizer, candidate_text)
        if candidate_length <= int(max_length):
            best_context = candidate
            best_length = candidate_length
            low = mid + 1
        else:
            high = mid - 1
    prompt_text, question_span = prompt_for_context(best_context)
    return prompt_text, question_span, before_length, best_length, True


def samples_from_batch(batch: Any) -> list[QASample]:
    return [
        QASample(
            sample_id=sample_id,
            question=question,
            context=context,
            answer=answer,
        )
        for sample_id, question, context, answer in zip(
            batch.sample_ids,
            batch.questions,
            batch.contexts,
            batch.answers,
        )
    ]


def _token_offsets(tokenizer: Any, text: str) -> tuple[list[int], list[tuple[int, int]]]:
    encoded = tokenizer(
        text,
        add_special_tokens=True,
        return_offsets_mapping=True,
        truncation=False,
    )
    if "offset_mapping" not in encoded:
        raise RuntimeError("DEBUG_C2C_SPAN requires a fast tokenizer with offset mapping.")
    return (
        [int(token_id) for token_id in encoded["input_ids"]],
        [(int(start), int(end)) for start, end in encoded["offset_mapping"]],
    )


def _token_indices_for_char_span(
    offsets: list[tuple[int, int]],
    char_span: tuple[int, int],
) -> list[int]:
    start, end = int(char_span[0]), int(char_span[1])
    return [
        index
        for index, (token_start, token_end) in enumerate(offsets)
        if (token_start, token_end) != (0, 0)
        and max(token_start, start) < min(token_end, end)
    ]


def _decode_token_span(tokenizer: Any, token_ids: list[int], token_indices: list[int]) -> str:
    if not token_indices:
        return ""
    selected_ids = [token_ids[index] for index in token_indices]
    return tokenizer.decode(selected_ids, skip_special_tokens=True)


def run_span_debug(
    *,
    samples: list[QASample],
    sender_model_name_or_path: str,
    receiver_model_name_or_path: str,
    max_sender_input_length: int,
    max_receiver_input_length: int,
    receiver_context_mode: str,
    max_debug_samples: int,
) -> None:
    receiver_context_mode = normalize_receiver_context_mode(receiver_context_mode)
    receiver_prompt_style = receiver_prompt_style_for_mode(receiver_context_mode)
    sender_tokenizer = load_tokenizer(sender_model_name_or_path)
    receiver_tokenizer = load_tokenizer(receiver_model_name_or_path)
    for sample in samples[:max_debug_samples]:
        (
            sender_prompt_text,
            sender_question_span,
            sender_length_before,
            sender_length_after,
            sender_truncated,
        ) = build_length_limited_debug_prompt(
            sample=sample,
            tokenizer=sender_tokenizer,
            max_length=max_sender_input_length,
            side_name="sender",
            prompt_style=PROMPT_STYLE_SENDER_CONTEXT_QUESTION,
        )
        (
            receiver_prompt_text,
            receiver_question_span,
            receiver_length_before,
            receiver_length_after,
            receiver_truncated,
        ) = build_length_limited_debug_prompt(
            sample=sample,
            tokenizer=receiver_tokenizer,
            max_length=max_receiver_input_length,
            side_name="receiver",
            prompt_style=receiver_prompt_style,
        )
        sender_ids, sender_offsets = _token_offsets(sender_tokenizer, sender_prompt_text)
        receiver_ids, receiver_offsets = _token_offsets(receiver_tokenizer, receiver_prompt_text)
        sender_question_token_indices = _token_indices_for_char_span(
            sender_offsets,
            sender_question_span,
        )
        receiver_question_token_indices = _token_indices_for_char_span(
            receiver_offsets,
            receiver_question_span,
        )
        sender_token_span = (
            [sender_question_token_indices[0], sender_question_token_indices[-1] + 1]
            if sender_question_token_indices
            else [0, 0]
        )
        receiver_token_span = (
            [receiver_question_token_indices[0], receiver_question_token_indices[-1] + 1]
            if receiver_question_token_indices
            else [0, 0]
        )
        payload = {
            "sample_id": sample.id,
            "receiver_context_mode": receiver_context_mode,
            "sender_prompt_preview": sender_prompt_text[:300],
            "receiver_prompt_preview": receiver_prompt_text[:300],
            "question_text": sample.question,
            "context_char_length": len(sample.context),
            "receiver_saw_context": receiver_context_mode == "full_context",
            "sender_context_truncated": sender_truncated,
            "receiver_context_truncated": receiver_truncated,
            "sender_length_before_truncation": sender_length_before,
            "sender_length_after_truncation": sender_length_after,
            "receiver_length_before_truncation": receiver_length_before,
            "receiver_length_after_truncation": receiver_length_after,
            "sender_question_char_span": list(sender_question_span),
            "receiver_question_char_span": list(receiver_question_span),
            "sender_question_token_span": sender_token_span,
            "receiver_question_token_span": receiver_token_span,
            "sender_question_token_count": len(sender_question_token_indices),
            "receiver_question_token_count": len(receiver_question_token_indices),
            "sender_span_decode": _decode_token_span(
                sender_tokenizer,
                sender_ids,
                sender_question_token_indices,
            ),
            "receiver_span_decode": _decode_token_span(
                receiver_tokenizer,
                receiver_ids,
                receiver_question_token_indices,
            ),
        }
        print(f"[eval_c2c_qasper][span_debug] {json.dumps(payload, ensure_ascii=False)}")


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def set_global_seed(seed: int) -> None:
    import torch

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_checkpoint_config(path: Path | None) -> dict[str, Any]:
    import torch

    if path is None:
        return {}
    resolved = path.expanduser().resolve()
    if resolved.is_dir():
        resolved = resolved / "checkpoint_final.pt"
    if not resolved.is_file():
        raise FileNotFoundError(f"C2C checkpoint does not exist: {resolved}")
    checkpoint = torch.load(resolved, map_location="cpu")
    return dict(checkpoint)


def resolve_checkpoint_path(path: Path | None) -> Path | None:
    if path is None:
        return None
    resolved = path.expanduser().resolve()
    if resolved.is_dir():
        resolved = resolved / "checkpoint_final.pt"
    return resolved


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser("Evaluate Qasper C2C baseline.")
    parser.add_argument("--input_path", type=Path, default=None)
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--dataset", type=str, default="qasper")
    parser.add_argument("--sender_model_name_or_path", type=str, default=DEFAULT_SENDER_MODEL_NAME)
    parser.add_argument("--receiver_model_name_or_path", type=str, default=DEFAULT_RECEIVER_MODEL_NAME)
    parser.add_argument("--checkpoint_path", type=Path, default=None)
    parser.add_argument("--allow_untrained_fuser", action="store_true")
    parser.add_argument("--output_path", type=Path, required=True)
    parser.add_argument("--summary_output_path", type=Path, required=True)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sender_layer_indices", type=str, default="12,16,20,24")
    parser.add_argument("--receiver_layer_indices", type=str, default="10,18,26")
    parser.add_argument("--fuser_rank", "--c2c_fuser_rank", dest="fuser_rank", type=int, default=64)
    parser.add_argument("--fuser_type", choices=("legacy_low_rank", "official_mlp"), default="legacy_low_rank")
    parser.add_argument("--projector_hidden_dim", type=int, default=256)
    parser.add_argument("--projector_intermediate_dim", type=int, default=256)
    parser.add_argument("--projector_dropout", type=float, default=0.1)
    parser.add_argument("--layer_mapping_strategy", choices=("legacy_even", "last_aligned"), default="legacy_even")
    parser.add_argument("--gate_initial_temperature", type=float, default=1.0)
    parser.add_argument("--gate_final_temperature", type=float, default=0.05)
    parser.add_argument("--gate_anneal_steps", type=int, default=2000)
    parser.add_argument("--c2c_total_kv_pairs", "--total_kv_pairs", dest="c2c_total_kv_pairs", type=int, default=-1)
    parser.add_argument("--c2c_target_comm_bytes_bf16", type=int, default=-1)
    parser.add_argument("--c2c_comm_ratio_to_cpmb", type=float, default=1.0)
    parser.add_argument("--cpmb_slots", type=int, default=32)
    parser.add_argument("--cpmb_latent_dim", type=int, default=256)
    parser.add_argument(
        "--c2c_token_selection_strategy",
        "--token_selection_strategy",
        dest="c2c_token_selection_strategy",
        choices=("uniform_stride", "first"),
        default="uniform_stride",
    )
    parser.add_argument("--max_context_tokens", type=int, default=16384)
    parser.add_argument("--max_sender_input_length", type=int, default=16384)
    parser.add_argument("--max_receiver_input_length", type=int, default=16384)
    parser.add_argument("--max_new_tokens", type=int, default=64)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--bf16", type=int, choices=(0, 1), default=1)
    parser.add_argument(
        "--normalize_kv",
        type=int,
        choices=(0, 1),
        default=0,
        help="Fallback for checkpoints created before normalize_kv was recorded.",
    )
    parser.add_argument("--disable_fusion", type=int, choices=(0, 1), default=0)
    parser.add_argument("--force_gate", type=float, default=None)
    parser.add_argument(
        "--receiver_context_mode",
        choices=RECEIVER_CONTEXT_MODES,
        default=os.environ.get("C2C_RECEIVER_CONTEXT_MODE", "full_context"),
    )
    parser.add_argument(
        "--answer_postprocess",
        type=int,
        choices=(0, 1),
        default=int(os.environ.get("QASPER_ANSWER_POSTPROCESS", "1")),
    )
    parser.add_argument("--span_debug_only", action="store_true")
    parser.add_argument("--span_debug_count", type=int, default=3)
    return parser


def resolve_c2c_config(args: argparse.Namespace, checkpoint: dict[str, Any]) -> dict[str, Any]:
    sender_layers = checkpoint.get(
        "sender_layers",
        parse_layer_indices(args.sender_layer_indices),
    )
    receiver_layers = checkpoint.get(
        "receiver_layers",
        parse_layer_indices(args.receiver_layer_indices),
    )
    return {
        "sender_layers": [int(layer) for layer in sender_layers],
        "receiver_layers": [int(layer) for layer in receiver_layers],
        "fuser_rank": int(checkpoint.get("fuser_rank", args.fuser_rank) or -1),
        "fuser_type": str(checkpoint.get("fuser_type", args.fuser_type)),
        "projector_hidden_dim": int(checkpoint.get("projector_hidden_dim", args.projector_hidden_dim)),
        "projector_intermediate_dim": int(checkpoint.get("projector_intermediate_dim", args.projector_intermediate_dim)),
        "projector_dropout": float(checkpoint.get("projector_dropout", args.projector_dropout)),
        "layer_mapping_strategy": str(checkpoint.get("layer_mapping_strategy", args.layer_mapping_strategy)),
        "gate_initial_temperature": float(checkpoint.get("gate_initial_temperature", args.gate_initial_temperature)),
        "gate_final_temperature": float(checkpoint.get("gate_final_temperature", args.gate_final_temperature)),
        "gate_anneal_steps": int(checkpoint.get("gate_anneal_steps", args.gate_anneal_steps)),
        "c2c_total_kv_pairs": int(
            checkpoint.get("c2c_total_kv_pairs", args.c2c_total_kv_pairs) or -1
        ),
        "c2c_target_comm_bytes_bf16": int(
            checkpoint.get(
                "c2c_target_comm_bytes_bf16",
                args.c2c_target_comm_bytes_bf16,
            )
            or -1
        ),
        "c2c_comm_ratio_to_cpmb": float(
            checkpoint.get("c2c_comm_ratio_to_cpmb", args.c2c_comm_ratio_to_cpmb)
            or -1.0
        ),
        "cpmb_slots": int(checkpoint.get("cpmb_slots", args.cpmb_slots) or args.cpmb_slots),
        "cpmb_latent_dim": int(
            checkpoint.get("cpmb_latent_dim", args.cpmb_latent_dim)
            or args.cpmb_latent_dim
        ),
        "c2c_token_selection_strategy": str(
            checkpoint.get(
                "c2c_token_selection_strategy",
                args.c2c_token_selection_strategy,
            )
        ),
        "normalize_kv": bool(checkpoint.get("normalize_kv", args.normalize_kv)),
    }


def main() -> None:
    args = build_arg_parser().parse_args()
    args.receiver_context_mode = normalize_receiver_context_mode(args.receiver_context_mode)
    input_path = (
        args.input_path.expanduser().resolve()
        if args.input_path is not None
        else resolve_default_input_path(args.split).resolve()
    )
    debug_c2c_span = os.environ.get("DEBUG_C2C_SPAN", "0") == "1"
    if debug_c2c_span:
        debug_samples = load_jsonl_dataset(input_path)
        if args.max_samples is not None:
            debug_samples = debug_samples[: args.max_samples]
        run_span_debug(
            samples=debug_samples,
            sender_model_name_or_path=args.sender_model_name_or_path,
            receiver_model_name_or_path=args.receiver_model_name_or_path,
            max_sender_input_length=args.max_sender_input_length,
            max_receiver_input_length=args.max_receiver_input_length,
            receiver_context_mode=args.receiver_context_mode,
            max_debug_samples=max(args.span_debug_count, 0),
        )
        if args.span_debug_only:
            return

    import torch
    from torch.utils.data import DataLoader

    from cpmb.data.train_dataset import CPMBTrainDataset, cpmb_collate_fn
    from cpmb.models.c2c_qasper_model import QasperC2CModel

    set_global_seed(args.seed)
    if args.batch_size != 1:
        raise ValueError("Qasper C2C eval currently requires --batch_size 1.")
    checkpoint_path = resolve_checkpoint_path(args.checkpoint_path)
    if checkpoint_path is None and not args.allow_untrained_fuser:
        raise ValueError(
            "--checkpoint_path is required for meaningful C2C eval. "
            "Use --allow_untrained_fuser only for import/flow smoke tests."
        )
    checkpoint_loaded = False
    warning = None
    if checkpoint_path is None:
        checkpoint = {}
        warning = UNTRAINED_FUSER_WARNING
    elif checkpoint_path.is_file():
        checkpoint = load_checkpoint_config(checkpoint_path)
        checkpoint_loaded = True
    elif args.allow_untrained_fuser:
        checkpoint = {}
        warning = UNTRAINED_FUSER_WARNING
        print(
            "[eval_c2c_qasper] "
            f"warning: {warning}; checkpoint_path does not exist: {checkpoint_path}",
            file=sys.stderr,
        )
    else:
        raise FileNotFoundError(f"C2C checkpoint does not exist: {checkpoint_path}")
    c2c_config = resolve_c2c_config(args, checkpoint)
    dataset = CPMBTrainDataset(input_path, max_samples=args.max_samples)

    model = QasperC2CModel(
        sender_model_name_or_path=args.sender_model_name_or_path,
        receiver_model_name_or_path=args.receiver_model_name_or_path,
        device=args.device,
        sender_layer_indices=c2c_config["sender_layers"],
        receiver_layer_indices=c2c_config["receiver_layers"],
        max_sender_input_length=args.max_sender_input_length,
        max_receiver_input_length=args.max_receiver_input_length,
        disable_fusion=bool(args.disable_fusion),
        force_gate=args.force_gate,
        receiver_context_mode=args.receiver_context_mode,
        fuser_rank=c2c_config["fuser_rank"],
        fuser_type=c2c_config["fuser_type"],
        projector_hidden_dim=c2c_config["projector_hidden_dim"],
        projector_intermediate_dim=c2c_config["projector_intermediate_dim"],
        projector_dropout=c2c_config["projector_dropout"],
        layer_mapping_strategy=c2c_config["layer_mapping_strategy"],
        gate_initial_temperature=c2c_config["gate_initial_temperature"],
        gate_final_temperature=c2c_config["gate_final_temperature"],
        gate_anneal_steps=c2c_config["gate_anneal_steps"],
        c2c_total_kv_pairs=c2c_config["c2c_total_kv_pairs"],
        c2c_target_comm_bytes_bf16=c2c_config["c2c_target_comm_bytes_bf16"],
        c2c_comm_ratio_to_cpmb=c2c_config["c2c_comm_ratio_to_cpmb"],
        cpmb_slots=c2c_config["cpmb_slots"],
        cpmb_latent_dim=c2c_config["cpmb_latent_dim"],
        c2c_token_selection_strategy=c2c_config["c2c_token_selection_strategy"],
        normalize_kv=c2c_config["normalize_kv"],
        torch_dtype_name="bf16" if args.bf16 else "fp16",
    )
    loaded_checkpoint = {}
    if checkpoint_loaded:
        loaded_checkpoint = model.load_trainable_checkpoint(checkpoint_path)
    model.eval()
    if args.force_gate is not None:
        assert model.force_gate == args.force_gate and not model.disable_fusion
        print(f"FIXED_GATE_RUNTIME K=V={model.force_gate}; checkpoint weights unchanged", flush=True)

    checkpoint_receiver_context_mode = loaded_checkpoint.get("receiver_context_mode")
    checkpoint_eval_warning = None
    if checkpoint_loaded:
        checkpoint_receiver_context_mode = checkpoint_receiver_context_mode or "full_context"
        if checkpoint_receiver_context_mode != args.receiver_context_mode:
            checkpoint_eval_warning = (
                "checkpoint_receiver_context_mode != eval_receiver_context_mode; "
                "mismatch diagnostic only, not recommended for main tables"
            )

    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    args.summary_output_path.parent.mkdir(parents=True, exist_ok=True)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=cpmb_collate_fn,
    )

    total = 0
    invalid = 0
    raw_exact_match_sum = 0.0
    raw_f1_sum = 0.0
    exact_match_sum = 0.0
    f1_sum = 0.0
    postprocess_changed_count = 0
    num_truncated_eval_examples = 0
    max_observed_receiver_length_before_truncation = 0
    max_observed_sender_length_before_truncation = 0
    truncation_strategy = "preserve_question_answer_truncate_context_prefix"
    metric_sums: dict[str, float] = {
        "alignment_coverage_mean": 0.0,
        "total_selected_kv_pairs": 0.0,
        "total_selected_vectors": 0.0,
        "estimated_comm_bytes_bf16": 0.0,
        "actual_estimated_comm_bytes_bf16": 0.0,
        "effective_c2c_tokens": 0.0,
        "effective_c2c_layers": 0.0,
        "effective_c2c_bytes": 0.0,
    }
    with args.output_path.open("w", encoding="utf-8") as handle:
        for batch in loader:
            samples = samples_from_batch(batch)
            with torch.no_grad():
                output = model.generate(samples, max_new_tokens=args.max_new_tokens)
            for key in metric_sums:
                metric_sums[key] += float(output.metrics.get(key, 0.0)) * len(samples)
            num_truncated_eval_examples += int(
                output.metrics.get("num_truncated_examples", 0)
            )
            max_observed_receiver_length_before_truncation = max(
                max_observed_receiver_length_before_truncation,
                int(
                    output.metrics.get(
                        "max_observed_receiver_length_before_truncation",
                        0,
                    )
                ),
            )
            max_observed_sender_length_before_truncation = max(
                max_observed_sender_length_before_truncation,
                int(
                    output.metrics.get(
                        "max_observed_sender_length_before_truncation",
                        0,
                    )
                ),
            )
            truncation_strategy = str(
                output.metrics.get("truncation_strategy", truncation_strategy)
            )
            for sample, raw_prediction in zip(samples, output.predictions):
                prediction = (
                    postprocess_generated_answer(raw_prediction)
                    if bool(args.answer_postprocess)
                    else raw_prediction
                )
                postprocess_changed = prediction != raw_prediction
                raw_metrics = score_prediction(raw_prediction, sample.answer)
                metrics = score_prediction(prediction, sample.answer)
                is_invalid = not prediction.strip()
                total += 1
                invalid += int(is_invalid)
                raw_exact_match_sum += raw_metrics.exact_match
                raw_f1_sum += raw_metrics.f1
                exact_match_sum += metrics.exact_match
                f1_sum += metrics.f1
                postprocess_changed_count += int(postprocess_changed)
                handle.write(
                    json.dumps(
                        {
                            "id": sample.id,
                            "question": sample.question,
                            "raw_prediction": raw_prediction,
                            "prediction": prediction,
                            "gold_answer": sample.answer,
                            "raw_exact_match": raw_metrics.exact_match,
                            "raw_f1": raw_metrics.f1,
                            "exact_match": metrics.exact_match,
                            "f1": metrics.f1,
                            "invalid": is_invalid,
                            "postprocess_changed": postprocess_changed,
                            **model.get_prompt_config_summary(),
                            "prompt_token_length": output.prompt_token_lengths[0],
                            "alignment_coverage": output.metrics.get(
                                "alignment_coverage_mean",
                                0.0,
                            ),
                            "total_selected_kv_pairs": output.metrics.get(
                                "total_selected_kv_pairs",
                                0.0,
                            ),
                            "estimated_comm_bytes_bf16": output.metrics.get(
                                "estimated_comm_bytes_bf16",
                                0.0,
                            ),
                            "effective_c2c_tokens": output.metrics.get(
                                "effective_c2c_tokens",
                                0.0,
                            ),
                            "effective_c2c_layers": output.metrics.get(
                                "effective_c2c_layers",
                                0.0,
                            ),
                            "effective_c2c_bytes": output.metrics.get(
                                "effective_c2c_bytes",
                                0.0,
                            ),
                            "context_truncated": bool(
                                output.metrics.get("num_truncated_examples", 0)
                            ),
                            "truncation_strategy": output.metrics.get(
                                "truncation_strategy",
                                truncation_strategy,
                            ),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

    metric_means = {
        key: value / total if total else 0.0 for key, value in metric_sums.items()
    }
    output_dir = args.output_path.parent
    c2c_summary_config = {
        **c2c_config,
        **model.get_prompt_config_summary(),
        "disable_fusion": bool(args.disable_fusion),
        "force_gate": args.force_gate,
        "allow_untrained_fuser": bool(args.allow_untrained_fuser),
        "checkpoint_loaded": bool(checkpoint_loaded),
        "warning": warning,
        "checkpoint_eval_warning": checkpoint_eval_warning,
        "checkpoint_receiver_context_mode": checkpoint_receiver_context_mode,
        "eval_receiver_context_mode": args.receiver_context_mode,
        "checkpoint_method": loaded_checkpoint.get("method"),
        "checkpoint_step": loaded_checkpoint.get("step"),
    }
    summary = {
        "dataset": args.dataset,
        "split": args.split,
        "mode": "c2c",
        "method": loaded_checkpoint.get("method", "qasper_c2c_v01"),
        "sender_model": args.sender_model_name_or_path,
        "receiver_model": args.receiver_model_name_or_path,
        "max_context_tokens": int(args.max_context_tokens),
        "max_sender_input_length": int(args.max_sender_input_length),
        "max_receiver_input_length": int(args.max_receiver_input_length),
        "max_new_tokens": int(args.max_new_tokens),
        "batch_size": int(args.batch_size),
        **model.get_prompt_config_summary(),
        "total": total,
        "count": total,
        "raw_exact_match": raw_exact_match_sum / total if total else 0.0,
        "raw_f1": raw_f1_sum / total if total else 0.0,
        "exact_match": exact_match_sum / total if total else 0.0,
        "f1": f1_sum / total if total else 0.0,
        "invalid": invalid,
        "postprocess_enabled": bool(args.answer_postprocess),
        "postprocess_changed_count": int(postprocess_changed_count),
        "postprocess_changed_ratio": (
            postprocess_changed_count / total if total else 0.0
        ),
        "postprocess_stop_patterns": list(ANSWER_POSTPROCESS_STOP_PATTERNS),
        "output_dir": str(output_dir),
        "output_path": str(args.output_path),
        "summary_output_path": str(args.summary_output_path),
        "input_path": str(input_path),
        "checkpoint_path": str(checkpoint_path) if checkpoint_path is not None else None,
        "checkpoint_loaded": bool(checkpoint_loaded),
        "allow_untrained_fuser": bool(args.allow_untrained_fuser),
        "warning": warning,
        **model.get_sender_cache_summary(),
        "checkpoint_eval_warning": checkpoint_eval_warning,
        "checkpoint_receiver_context_mode": checkpoint_receiver_context_mode,
        "eval_receiver_context_mode": args.receiver_context_mode,
        "num_truncated_eval_examples": int(num_truncated_eval_examples),
        "num_truncated_sender_examples": int(
            model.get_cumulative_truncation_summary().get(
                "num_truncated_sender_examples",
                0,
            )
        ),
        "num_truncated_receiver_examples": int(
            model.get_cumulative_truncation_summary().get(
                "num_truncated_receiver_examples",
                0,
            )
        ),
        "max_observed_receiver_length_before_truncation": int(
            max_observed_receiver_length_before_truncation
        ),
        "max_observed_sender_length_before_truncation": int(
            max_observed_sender_length_before_truncation
        ),
        "truncation_strategy": truncation_strategy,
        "c2c_config": c2c_summary_config,
        "cpmb_reference_bytes": int(args.cpmb_slots) * int(args.cpmb_latent_dim) * 2,
        "c2c_comm_ratio_to_cpmb": c2c_config["c2c_comm_ratio_to_cpmb"],
        **metric_means,
    }
    write_json(args.summary_output_path, summary)
    results_path = output_dir / "results.json"
    if results_path != args.summary_output_path:
        write_json(results_path, summary)
    print(
        "[eval_c2c_qasper] "
        f"split={args.split} total={total} "
        f"raw_f1={summary['raw_f1']:.6f} post_f1={summary['f1']:.6f} "
        f"em={summary['exact_match']:.6f} "
        f"invalid={invalid} output={output_dir}"
    )


if __name__ == "__main__":
    main()
