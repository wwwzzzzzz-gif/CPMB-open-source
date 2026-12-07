from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

try:
    from cpmb.data.dataset_loader import load_jsonl_dataset
    from cpmb.data.input_builders import (
        ARC_CHALLENGE_PROMPT_STYLE,
        build_cpmb_receiver_prompt,
        build_cpmb_teacher_prompt,
    )
    from cpmb.data.train_dataset import CPMBTrainDataset, cpmb_collate_fn
    from cpmb.eval.model_wrappers import LoadedCausalLM, load_causal_lm, resolve_device
    from cpmb.models.cpmb_model import CPMBModel
    from cpmb.utils.prompt_budgeting import fit_prompt_with_variable_text_to_budget
except ImportError:
    sys.path.append(str(Path(__file__).resolve().parents[2]))
    from cpmb.data.dataset_loader import load_jsonl_dataset
    from cpmb.data.input_builders import (
        ARC_CHALLENGE_PROMPT_STYLE,
        build_cpmb_receiver_prompt,
        build_cpmb_teacher_prompt,
    )
    from cpmb.data.train_dataset import CPMBTrainDataset, cpmb_collate_fn
    from cpmb.eval.model_wrappers import LoadedCausalLM, load_causal_lm, resolve_device
    from cpmb.models.cpmb_model import CPMBModel
    from cpmb.utils.prompt_budgeting import fit_prompt_with_variable_text_to_budget


OPTION_LABELS = ("A", "B", "C", "D")
DEFAULT_SENDER_LAYER_INDICES = "12,16,20,24"
DEFAULT_RECEIVER_INJECT_LAYER_INDICES = "10,18,26"


def parse_layer_indices(raw_value: str) -> list[int]:
    layer_indices = [int(item.strip()) for item in raw_value.split(",") if item.strip()]
    if not layer_indices:
        raise ValueError("Layer index list must not be empty.")
    return layer_indices


def extract_mcqa_label(text: str) -> str:
    normalized = text.strip().upper()
    match = re.search(r"\b([ABCD])\b", normalized)
    return match.group(1) if match else ""


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def answer_logprob_from_logits(
    logits: torch.Tensor,
    full_input_ids: torch.Tensor,
    prompt_token_length: int,
) -> float:
    answer_token_ids = full_input_ids[prompt_token_length:]
    if int(answer_token_ids.numel()) == 0:
        raise RuntimeError("No answer tokens found after the prompt.")

    score = torch.zeros((), device=logits.device, dtype=torch.float32)
    for answer_offset, token_id in enumerate(answer_token_ids.tolist()):
        logit_index = prompt_token_length - 1 + answer_offset
        if logit_index < 0 or logit_index >= logits.shape[0]:
            raise RuntimeError(
                "Answer logit index is out of range: "
                f"logit_index={logit_index}, logits_seq_len={logits.shape[0]}"
            )
        token_logprobs = F.log_softmax(logits[logit_index].float(), dim=-1)
        score = score + token_logprobs[int(token_id)]
    return float(score.detach().cpu().item())


def tokenize_text(tokenizer: Any, text: str, device: str | None = None) -> dict[str, torch.Tensor]:
    encoded = tokenizer(text, return_tensors="pt", truncation=False)
    if device is None:
        return encoded
    return {key: value.to(device) for key, value in encoded.items()}


def score_prompt_options(
    loaded_model: LoadedCausalLM,
    prompt: str,
    option_labels: tuple[str, ...],
    max_input_length: int,
) -> tuple[dict[str, float], dict[str, Any]]:
    tokenizer = loaded_model.tokenizer
    prompt_ids = tokenizer(prompt, return_tensors="pt", truncation=False)
    prompt_token_length = int(prompt_ids["input_ids"].shape[1])
    scores: dict[str, float] = {}
    max_full_token_length = 0

    for option in option_labels:
        full_text = f"{prompt}{option}"
        full_ids = tokenize_text(tokenizer, full_text, device=loaded_model.device)
        full_token_length = int(full_ids["input_ids"].shape[1])
        max_full_token_length = max(max_full_token_length, full_token_length)
        if full_token_length <= prompt_token_length:
            raise RuntimeError(
                "Full option text produced no answer tokens. "
                f"option={option}, prompt_token_length={prompt_token_length}, "
                f"full_token_length={full_token_length}"
            )
        if full_token_length > max_input_length:
            raise RuntimeError(
                "Prompt + option exceeds max_input_length. "
                f"option={option}, full_token_length={full_token_length}, "
                f"max_input_length={max_input_length}"
            )
        with torch.no_grad():
            outputs = loaded_model.model(
                **full_ids,
                use_cache=False,
                return_dict=True,
            )
        scores[option] = answer_logprob_from_logits(
            logits=outputs.logits[0],
            full_input_ids=full_ids["input_ids"][0],
            prompt_token_length=prompt_token_length,
        )

    metadata = {
        "prompt_token_length": prompt_token_length,
        "max_full_token_length": max_full_token_length,
    }
    return scores, metadata


def build_text_teacher_prompt_with_budget(
    question: str,
    context: str,
    tokenizer: Any,
    max_input_length: int,
) -> tuple[str, dict[str, Any]]:
    original_prompt = build_cpmb_teacher_prompt(question, context)
    original_prompt_token_length = len(
        tokenizer(original_prompt, add_special_tokens=True)["input_ids"]
    )
    original_context_token_length = len(
        tokenizer(context, add_special_tokens=True)["input_ids"]
    )
    prepared = fit_prompt_with_variable_text_to_budget(
        build_prompt=lambda adjusted_context: (
            f"{build_cpmb_teacher_prompt(question, adjusted_context)}A"
        ),
        variable_text=context,
        tokenizer=tokenizer,
        max_input_length=max_input_length,
        variable_name="context",
    )
    adjusted_context_token_length = len(
        tokenizer(
            prepared.adjusted_variable_text,
            add_special_tokens=True,
        )["input_ids"]
    )
    prompt = build_cpmb_teacher_prompt(question, prepared.adjusted_variable_text)
    return prompt, {
        "original_prompt_token_length": original_prompt_token_length,
        "adjusted_prompt_token_length": prepared.prompt_token_length,
        "original_context_token_length": original_context_token_length,
        "adjusted_context_token_length": adjusted_context_token_length,
        "prompt_was_truncated": prepared.prompt_was_truncated,
    }


def evaluate_baseline_mode(
    mode: str,
    input_path: Path,
    receiver_model_name_or_path: str,
    device: str,
    max_input_length: int,
    max_samples: int | None,
    output_path: Path,
) -> dict[str, Any]:
    loaded_model = load_causal_lm(receiver_model_name_or_path, device=resolve_device(device))
    samples = load_jsonl_dataset(input_path)
    if max_samples is not None:
        samples = samples[:max_samples]

    correct = 0
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for sample in samples:
            if mode == "no_comm":
                prompt = build_cpmb_receiver_prompt(sample.question)
                prompt_metadata = {
                    "prompt_was_truncated": False,
                    "original_context_token_length": 0,
                    "adjusted_context_token_length": 0,
                }
            elif mode == "text_teacher":
                prompt, prompt_metadata = build_text_teacher_prompt_with_budget(
                    question=sample.question,
                    context=sample.context,
                    tokenizer=loaded_model.tokenizer,
                    max_input_length=max_input_length,
                )
            else:
                raise ValueError(f"Unsupported baseline mode: {mode}")

            option_scores, score_metadata = score_prompt_options(
                loaded_model=loaded_model,
                prompt=prompt,
                option_labels=OPTION_LABELS,
                max_input_length=max_input_length,
            )
            prediction = max(option_scores, key=option_scores.get)
            gold = extract_mcqa_label(sample.answer)
            is_correct = prediction == gold
            correct += int(is_correct)
            handle.write(
                json.dumps(
                    {
                        "id": sample.id,
                        "mode": mode,
                        "question": sample.question,
                        "gold_answer": gold,
                        "prediction": prediction,
                        "correct": is_correct,
                        "option_logprobs": option_scores,
                        "prompt_preview": prompt[:600],
                        **prompt_metadata,
                        **score_metadata,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    total = len(samples)
    return {
        "mode": mode,
        "scoring_mode": "option_logprob",
        "total": total,
        "correct": correct,
        "accuracy": correct / total if total else 0.0,
        "invalid": 0,
        "output_path": str(output_path),
        "receiver_model_name_or_path": receiver_model_name_or_path,
        "max_input_length": max_input_length,
    }


def score_packet_options(
    model: CPMBModel,
    batch: Any,
    packet_batch: torch.Tensor,
    max_receiver_input_length: int,
) -> tuple[dict[str, float], dict[str, Any]]:
    tokenizer = model.loaded_receiver_model.tokenizer
    device = model.loaded_receiver_model.device
    question = batch.questions[0]
    scores: dict[str, float] = {}
    score_metadata: dict[str, Any] = {}

    for option in OPTION_LABELS:
        receiver_output = model.receiver_packet_reader.forward_train_batch(
            tokenizer=tokenizer,
            device=device,
            questions=[question],
            answers=[option],
            packet_batch=packet_batch,
            max_input_length=max_receiver_input_length,
        )
        prompt_texts, full_texts = model.receiver_packet_reader.build_train_texts(
            questions=[question],
            answers=[option],
        )
        full_ids = tokenize_text(tokenizer, full_texts[0], device=device)
        scores[option] = answer_logprob_from_logits(
            logits=receiver_output.logits[0],
            full_input_ids=full_ids["input_ids"][0],
            prompt_token_length=receiver_output.prompt_token_lengths[0],
        )
        score_metadata.setdefault(
            "prompt_token_length",
            receiver_output.prompt_token_lengths[0],
        )
        score_metadata.setdefault("prompt_preview", prompt_texts[0][:600])
        score_metadata["last_injection_state"] = receiver_output.injection_state

    return scores, score_metadata


def evaluate_packet_student_mode(
    input_path: Path,
    sender_model_name_or_path: str,
    receiver_model_name_or_path: str,
    checkpoint_path: Path,
    packet_cache_dir: Path,
    device: str,
    max_receiver_input_length: int,
    max_sender_input_length: int,
    max_samples: int | None,
    output_path: Path,
    sender_path: str,
    reader_path: str,
    sender_layer_indices: list[int],
    receiver_inject_layer_indices: list[int],
    packet_length: int,
    packet_proj_dim: int,
    t_sel: int,
    t_cand: int,
    candidate_pool_mode: str,
    candidate_pool_start_ratio: float,
    candidate_pool_end_ratio: float,
    selection_window_size: int,
    selection_per_window_quota: int,
    redundancy_radius: int,
    tau_red: float,
    lambda_v: float,
    lambda_q: float,
    lambda_r: float,
    eta_v: float,
    eta_k: float,
    eta_d: float,
    sender_projection_rank: int,
    packet_pooling_mode: str,
    receiver_projection_rank: int,
    receiver_use_token_gate: bool,
) -> dict[str, Any]:
    dataset = CPMBTrainDataset(
        input_path=input_path,
        packet_cache_dir=packet_cache_dir,
        require_sender_cache=True,
        max_samples=max_samples,
    )
    loader = DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=cpmb_collate_fn)

    model = CPMBModel(
        sender_model_name_or_path=sender_model_name_or_path,
        receiver_model_name_or_path=receiver_model_name_or_path,
        device=device,
        packet_cache_dir=str(packet_cache_dir),
        use_sender_cache_only=True,
        sender_path=sender_path,
        reader_path=reader_path,
        sender_layer_indices=sender_layer_indices,
        receiver_inject_layer_indices=receiver_inject_layer_indices,
        packet_length=packet_length,
        packet_proj_dim=packet_proj_dim,
        t_sel=t_sel,
        t_cand=t_cand,
        candidate_pool_mode=candidate_pool_mode,
        candidate_pool_start_ratio=candidate_pool_start_ratio,
        candidate_pool_end_ratio=candidate_pool_end_ratio,
        selection_window_size=selection_window_size,
        selection_per_window_quota=selection_per_window_quota,
        redundancy_radius=redundancy_radius,
        tau_red=tau_red,
        lambda_v=lambda_v,
        lambda_q=lambda_q,
        lambda_r=lambda_r,
        eta_v=eta_v,
        eta_k=eta_k,
        eta_d=eta_d,
        sender_projection_rank=sender_projection_rank,
        packet_pooling_mode=packet_pooling_mode,
        receiver_projection_rank=receiver_projection_rank,
        receiver_use_token_gate=receiver_use_token_gate,
        max_sender_input_length=max_sender_input_length,
    )
    model.load_trainable_checkpoint(str(checkpoint_path))
    model.eval()

    correct = 0
    total = 0
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for batch in loader:
            with torch.no_grad():
                packet_output = model.build_packet_batch(batch)
                option_scores, score_metadata = score_packet_options(
                    model=model,
                    batch=batch,
                    packet_batch=packet_output.stacked_packet_tensor,
                    max_receiver_input_length=max_receiver_input_length,
                )
            prediction = max(option_scores, key=option_scores.get)
            gold = extract_mcqa_label(batch.answers[0])
            is_correct = prediction == gold
            correct += int(is_correct)
            total += 1
            packet = packet_output.packets[0]
            handle.write(
                json.dumps(
                    {
                        "id": batch.sample_ids[0],
                        "mode": "packet_student",
                        "question": batch.questions[0],
                        "gold_answer": gold,
                        "prediction": prediction,
                        "correct": is_correct,
                        "option_logprobs": option_scores,
                        "packet_length": packet.packet_length,
                        "packet_dim": packet.packet_dim,
                        "sender_path": packet.metadata.get("sender_path"),
                        "reader_path": model.get_runtime_info().reader_path,
                        "candidate_layer_indices": packet.metadata.get(
                            "candidate_layer_indices"
                        ),
                        "selected_token_count": packet.metadata.get(
                            "selected_token_count"
                        ),
                        "candidate_token_count": packet.metadata.get(
                            "candidate_token_count"
                        ),
                        **score_metadata,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    return {
        "mode": "packet_student",
        "scoring_mode": "option_logprob",
        "total": total,
        "correct": correct,
        "accuracy": correct / total if total else 0.0,
        "invalid": 0,
        "output_path": str(output_path),
        "sender_model_name_or_path": sender_model_name_or_path,
        "receiver_model_name_or_path": receiver_model_name_or_path,
        "checkpoint_path": str(checkpoint_path),
        "packet_cache_dir": str(packet_cache_dir),
        "runtime_info": model.get_runtime_info().__dict__,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate ARC-Challenge CPMB/no-comm/text-teacher MCQA accuracy."
    )
    parser.add_argument(
        "--mode",
        choices=("no_comm", "packet_student", "text_teacher"),
        required=True,
    )
    parser.add_argument("--input_path", type=Path, required=True)
    parser.add_argument("--receiver_model_name_or_path", type=str, required=True)
    parser.add_argument("--sender_model_name_or_path", type=str, default="")
    parser.add_argument("--checkpoint_path", type=Path, default=None)
    parser.add_argument("--packet_cache_dir", type=Path, default=None)
    parser.add_argument("--output_path", type=Path, required=True)
    parser.add_argument("--summary_output_path", type=Path, required=True)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--max_input_length", type=int, default=1024)
    parser.add_argument("--max_receiver_input_length", type=int, default=1024)
    parser.add_argument("--max_sender_input_length", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sender_path", choices=("simplified", "final_v2"), default="final_v2")
    parser.add_argument("--reader_path", choices=("legacy", "final_v2"), default="final_v2")
    parser.add_argument("--sender_layer_indices", type=str, default=DEFAULT_SENDER_LAYER_INDICES)
    parser.add_argument(
        "--receiver_inject_layer_indices",
        type=str,
        default=DEFAULT_RECEIVER_INJECT_LAYER_INDICES,
    )
    parser.add_argument("--packet_length", type=int, default=64)
    parser.add_argument("--packet_proj_dim", type=int, default=256)
    parser.add_argument("--t_sel", type=int, default=64)
    parser.add_argument("--t_cand", type=int, default=96)
    parser.add_argument("--candidate_pool_mode", choices=("manual", "auto_band"), default="auto_band")
    parser.add_argument("--candidate_pool_start_ratio", type=float, default=0.35)
    parser.add_argument("--candidate_pool_end_ratio", type=float, default=0.80)
    parser.add_argument("--selection_window_size", type=int, default=128)
    parser.add_argument("--selection_per_window_quota", type=int, default=1)
    parser.add_argument("--redundancy_radius", type=int, default=6)
    parser.add_argument("--tau_red", type=float, default=0.90)
    parser.add_argument("--lambda_v", type=float, default=0.55)
    parser.add_argument("--lambda_q", type=float, default=0.30)
    parser.add_argument("--lambda_r", type=float, default=0.15)
    parser.add_argument("--eta_v", type=float, default=0.45)
    parser.add_argument("--eta_k", type=float, default=0.20)
    parser.add_argument("--eta_d", type=float, default=0.35)
    parser.add_argument("--sender_projection_rank", type=int, default=64)
    parser.add_argument("--packet_pooling_mode", choices=("simple", "low_rank_v1"), default="low_rank_v1")
    parser.add_argument("--receiver_projection_rank", type=int, default=64)
    parser.add_argument("--receiver_use_token_gate", type=int, choices=(0, 1), default=1)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    os.environ.setdefault("CPMB_PROMPT_STYLE", ARC_CHALLENGE_PROMPT_STYLE)
    set_global_seed(args.seed)

    input_path = args.input_path.expanduser().resolve()
    output_path = args.output_path.expanduser().resolve()
    summary_output_path = args.summary_output_path.expanduser().resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"Input file does not exist: {input_path}")
    if args.max_samples is not None and args.max_samples <= 0:
        raise ValueError("--max_samples must be positive when provided.")

    if args.mode == "packet_student":
        if not args.sender_model_name_or_path:
            raise ValueError("--sender_model_name_or_path is required for packet_student.")
        if args.checkpoint_path is None:
            raise ValueError("--checkpoint_path is required for packet_student.")
        if args.packet_cache_dir is None:
            raise ValueError("--packet_cache_dir is required for packet_student.")
        checkpoint_path = args.checkpoint_path.expanduser().resolve()
        packet_cache_dir = args.packet_cache_dir.expanduser().resolve()
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint_path}")
        if not packet_cache_dir.is_dir():
            raise FileNotFoundError(f"Packet cache dir does not exist: {packet_cache_dir}")
        summary = evaluate_packet_student_mode(
            input_path=input_path,
            sender_model_name_or_path=args.sender_model_name_or_path,
            receiver_model_name_or_path=args.receiver_model_name_or_path,
            checkpoint_path=checkpoint_path,
            packet_cache_dir=packet_cache_dir,
            device=args.device,
            max_receiver_input_length=args.max_receiver_input_length,
            max_sender_input_length=args.max_sender_input_length,
            max_samples=args.max_samples,
            output_path=output_path,
            sender_path=args.sender_path,
            reader_path=args.reader_path,
            sender_layer_indices=parse_layer_indices(args.sender_layer_indices),
            receiver_inject_layer_indices=parse_layer_indices(
                args.receiver_inject_layer_indices
            ),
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
        )
    else:
        summary = evaluate_baseline_mode(
            mode=args.mode,
            input_path=input_path,
            receiver_model_name_or_path=args.receiver_model_name_or_path,
            device=args.device,
            max_input_length=args.max_input_length,
            max_samples=args.max_samples,
            output_path=output_path,
        )

    payload = {
        "mode": args.mode,
        "prompt_style": os.environ.get("CPMB_PROMPT_STYLE"),
        "summary": summary,
    }
    summary_output_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_output_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    print(f"[eval_arc_challenge_mcqa] summary: {json.dumps(payload, ensure_ascii=False)}")


if __name__ == "__main__":
    main()
