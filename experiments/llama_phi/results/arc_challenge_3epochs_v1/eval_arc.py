from __future__ import annotations

import argparse
from arc_labels import parse_prediction
import json
import random
import re
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

try:
    from cpmb.data.dataset_loader import load_jsonl_dataset
    from cpmb.data.input_builders import (
        build_openbookqa_no_comm_prompt,
        build_openbookqa_text_comm_prompt,
    )
    from cpmb.data.train_dataset import CPMBTrainDataset, cpmb_collate_fn
    from cpmb.eval.mcqa_scoring import compute_causal_lm_option_logprobs
    from cpmb.eval.model_wrappers import generate_text, load_causal_lm, resolve_device
    from cpmb.models.cpmb_model import CPMBModel
    from cpmb.train.mcqa_objectives import OPTION_LABELS
except ImportError:
    sys.path.append(str(Path(__file__).resolve().parents[2]))
    from cpmb.data.dataset_loader import load_jsonl_dataset
    from cpmb.data.input_builders import (
        build_openbookqa_no_comm_prompt,
        build_openbookqa_text_comm_prompt,
    )
    from cpmb.data.train_dataset import CPMBTrainDataset, cpmb_collate_fn
    from cpmb.eval.mcqa_scoring import compute_causal_lm_option_logprobs
    from cpmb.eval.model_wrappers import generate_text, load_causal_lm, resolve_device
    from cpmb.models.cpmb_model import CPMBModel
    from cpmb.train.mcqa_objectives import OPTION_LABELS


VALID_OPTIONS = {"A", "B", "C", "D", "E"}
SUPPORTED_MCQA_DATASETS = {"openbookqa", "arc_challenge", "mmlu_redux"}


def parse_layer_indices(raw_value: str) -> list[int]:
    values = [int(item.strip()) for item in raw_value.split(",") if item.strip()]
    if not values:
        raise ValueError("Layer index list must not be empty.")
    return values


def normalize_mcqa_prediction(raw_output: str) -> str:
    text = raw_output.strip()
    match = re.search(r"\b([ABCD])\b", text)
    if match:
        return match.group(1)
    match = re.search(r"\b([abcd])\b", text)
    if match:
        return match.group(1).upper()
    return ""


def build_summary(
    *,
    experiment_name: str,
    dataset: str,
    config: str,
    split: str,
    mode: str,
    total: int,
    correct: int,
    invalid: int,
    model: str,
    checkpoint: str,
    max_eval_samples: int | None,
    packet_ablation_mode: str = "normal",
    packet_ablation_seed: int | None = None,
    scoring_mode: str = "generate",
) -> dict[str, Any]:
    return {
        "experiment_name": experiment_name,
        "dataset": dataset,
        "config": config,
        "split": split,
        "mode": mode,
        "total": total,
        "correct": correct,
        "accuracy": correct / total if total else 0.0,
        "invalid": invalid,
        "model": model,
        "checkpoint": checkpoint,
        "max_eval_samples": max_eval_samples,
        "packet_ablation_mode": packet_ablation_mode,
        "packet_ablation_seed": packet_ablation_seed,
        "scoring_mode": scoring_mode,
        "shuffle_packet": packet_ablation_mode == "shuffle",
        "shuffle_seed": packet_ablation_seed if packet_ablation_mode == "shuffle" else None,
    }


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def validate_mcqa_samples(samples: list[Any]) -> None:
    bad = [
        sample.id
        for sample in samples
        if sample.dataset not in SUPPORTED_MCQA_DATASETS
    ]
    if bad:
        raise ValueError(
            "eval_openbookqa_mcqa requires supported MCQA dataset records "
            f"({sorted(SUPPORTED_MCQA_DATASETS)}). "
            f"first_bad_ids={bad[:5]}"
        )


def build_packet_source_id_map(samples: list[Any], shuffle_seed: int) -> dict[str, str]:
    sample_ids = [sample.id for sample in samples]
    if len(sample_ids) <= 1:
        return {sample_id: sample_id for sample_id in sample_ids}

    shuffled_ids = list(sample_ids)
    rng = random.Random(shuffle_seed)
    rng.shuffle(shuffled_ids)
    for index, sample_id in enumerate(sample_ids):
        if shuffled_ids[index] != sample_id:
            continue
        swap_index = (index + 1) % len(shuffled_ids)
        shuffled_ids[index], shuffled_ids[swap_index] = (
            shuffled_ids[swap_index],
            shuffled_ids[index],
        )
    return dict(zip(sample_ids, shuffled_ids))


def prediction_from_option_logprobs(option_logprobs: torch.Tensor) -> str:
    return OPTION_LABELS[int(torch.argmax(option_logprobs).item())]


def normalize_packet_ablation_mode(args: argparse.Namespace) -> str:
    if args.shuffle_packet and args.packet_ablation_mode == "normal":
        args.packet_ablation_seed = args.shuffle_seed
        return "shuffle"
    return args.packet_ablation_mode


def evaluate_text_mode(args: argparse.Namespace) -> dict[str, Any]:
    samples = load_jsonl_dataset(args.input_path)
    validate_mcqa_samples(samples)
    if args.max_samples is not None:
        samples = samples[: args.max_samples]

    loaded_model = load_causal_lm(
        model_name_or_path=args.model_name_or_path,
        device=resolve_device(args.device),
    )

    total = 0
    correct = 0
    invalid = 0
    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    with args.output_path.open("w", encoding="utf-8") as handle:
        for sample in samples:
            prompt = (
                build_openbookqa_no_comm_prompt(sample)
                if args.mode == "no_comm"
                else build_openbookqa_text_comm_prompt(sample)
            )
            option_logprobs_payload = None
            if args.scoring_mode == "generate":
                raw_output = generate_text(
                    loaded_model=loaded_model,
                    prompt=prompt,
                    max_input_length=args.max_input_length,
                    max_new_tokens=args.max_new_tokens,
                )
                pred = parse_prediction(raw_output, {c["label"] for c in sample.choices})
            else:
                option_logprobs = compute_causal_lm_option_logprobs(
                    model=loaded_model.model,
                    tokenizer=loaded_model.tokenizer,
                    device=loaded_model.device,
                    prompts=[prompt],
                    max_input_length=args.max_input_length,
                    option_labels=OPTION_LABELS,
                )[0]
                option_logprobs_payload = {
                    label: float(value)
                    for label, value in zip(OPTION_LABELS, option_logprobs.detach().cpu().tolist())
                }
                pred = prediction_from_option_logprobs(option_logprobs)
                raw_output = pred
            gold = sample.answer.strip().upper()
            is_correct = pred == gold
            total += 1
            correct += int(is_correct)
            invalid += int(pred not in VALID_OPTIONS)
            handle.write(
                json.dumps(
                    {
                        "id": sample.id,
                        "sample_id": sample.id,
                        "gold": gold,
                        "pred": pred,
                        "correct": is_correct,
                        "is_correct": is_correct,
                        "raw_output": raw_output,
                        "question": sample.receiver_input or sample.question,
                        "choices": sample.choices,
                        "mode": args.mode,
                        "scoring_mode": args.scoring_mode,
                        "option_logprobs": option_logprobs_payload,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    return build_summary(
        dataset=samples[0].dataset if samples else "",
        config=samples[0].config if samples else "",
        split=args.split,
        mode=args.mode,
        total=total,
        correct=correct,
        invalid=invalid,
        model=args.model_name_or_path,
        checkpoint="",
        max_eval_samples=args.max_samples,
        scoring_mode=args.scoring_mode,
        experiment_name=args.experiment_name,
    )


def evaluate_cpmb_mode(args: argparse.Namespace) -> dict[str, Any]:
    dataset = CPMBTrainDataset(
        input_path=args.input_path,
        packet_cache_dir=args.packet_cache_dir,
        require_sender_cache=args.use_sender_cache_only,
        max_samples=args.max_samples,
    )
    validate_mcqa_samples(dataset.samples)
    packet_ablation_mode = normalize_packet_ablation_mode(args)
    if packet_ablation_mode in {"shuffle", "mean"} and not args.use_sender_cache_only:
        raise ValueError(f"packet_ablation_mode={packet_ablation_mode} requires --use_sender_cache_only.")
    if packet_ablation_mode in {"shuffle", "mean"} and dataset.packet_cache is None:
        raise ValueError(f"packet_ablation_mode={packet_ablation_mode} requires --packet_cache_dir.")
    packet_source_id_map = (
        build_packet_source_id_map(dataset.samples, args.packet_ablation_seed)
        if packet_ablation_mode == "shuffle"
        else {sample.id: sample.id for sample in dataset.samples}
    )
    loader = DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=cpmb_collate_fn)
    model = CPMBModel(
        sender_model_name_or_path=args.sender_model_name_or_path,
        receiver_model_name_or_path=args.receiver_model_name_or_path,
        device=args.device,
        packet_cache_dir=str(args.packet_cache_dir) if args.packet_cache_dir is not None else None,
        use_sender_cache_only=args.use_sender_cache_only,
        sender_path=args.sender_path,
        reader_path=args.reader_path,
        sender_layer_indices=parse_layer_indices(args.sender_layer_indices),
        receiver_inject_layer_indices=parse_layer_indices(args.receiver_inject_layer_indices),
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
        max_sender_input_length=args.max_sender_input_length,
    )
    if args.checkpoint_path is not None:
        model.load_trainable_checkpoint(str(args.checkpoint_path))

    mean_packet = None
    if packet_ablation_mode == "mean":
        packet_rows = []
        for batch in loader:
            packet_rows.append(model.build_packet_batch(batch).stacked_packet_tensor.detach())
        if not packet_rows:
            raise ValueError("Cannot compute mean packet for an empty dataset.")
        mean_packet = torch.cat(packet_rows, dim=0).mean(dim=0, keepdim=True)

    total = 0
    correct = 0
    invalid = 0
    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    with args.output_path.open("w", encoding="utf-8") as handle:
        for batch in loader:
            sample = batch.samples[0]
            used_packet_sample_id = packet_source_id_map.get(sample.id, sample.id)
            if packet_ablation_mode == "shuffle":
                if dataset.packet_cache is None:
                    raise RuntimeError("Internal error: missing packet cache.")
                shuffled_state = dataset.packet_cache.load(used_packet_sample_id)
                shuffled_metadata = dict(shuffled_state.metadata)
                shuffled_metadata["used_packet_sample_id"] = used_packet_sample_id
                shuffled_metadata["packet_shuffle_mode"] = "random_derangement"
                shuffled_state = replace(
                    shuffled_state,
                    sample_id=sample.id,
                    metadata=shuffled_metadata,
                )
                batch = replace(batch, cached_sender_states=[shuffled_state])
            packet_output = model.build_packet_batch(batch)
            if packet_ablation_mode == "zero":
                packet_output = replace(
                    packet_output,
                    stacked_packet_tensor=torch.zeros_like(packet_output.stacked_packet_tensor),
                )
                used_packet_sample_id = "__zero__"
            elif packet_ablation_mode == "random":
                generator = torch.Generator(device=packet_output.stacked_packet_tensor.device)
                generator.manual_seed(args.packet_ablation_seed + total)
                random_packet = torch.randn(
                    packet_output.stacked_packet_tensor.shape,
                    generator=generator,
                    device=packet_output.stacked_packet_tensor.device,
                    dtype=packet_output.stacked_packet_tensor.dtype,
                ) * args.random_packet_scale
                packet_output = replace(packet_output, stacked_packet_tensor=random_packet)
                used_packet_sample_id = "__random__"
            elif packet_ablation_mode == "mean":
                if mean_packet is None:
                    raise RuntimeError("Internal error: missing mean packet.")
                packet_output = replace(
                    packet_output,
                    stacked_packet_tensor=mean_packet.to(
                        device=packet_output.stacked_packet_tensor.device,
                        dtype=packet_output.stacked_packet_tensor.dtype,
                    ),
                )
                used_packet_sample_id = "__mean__"

            option_logprobs_payload = None
            if args.scoring_mode == "generate":
                predictions, _, _ = model.generate_from_packet_batch(
                    batch=batch,
                    packet_output=packet_output,
                    max_receiver_input_length=args.max_input_length,
                    max_new_tokens=args.max_new_tokens,
                )
                raw_output = predictions[0]
                pred = parse_prediction(raw_output, {c["label"] for c in sample.choices})
            else:
                option_logprobs, _, _ = model.score_options(
                    batch=batch,
                    packet_output=packet_output,
                    max_receiver_input_length=args.max_input_length,
                )
                option_row = option_logprobs[0]
                option_logprobs_payload = {
                    label: float(value)
                    for label, value in zip(OPTION_LABELS, option_row.detach().cpu().tolist())
                }
                pred = prediction_from_option_logprobs(option_row)
                raw_output = pred
            gold = sample.answer.strip().upper()
            is_correct = pred == gold
            total += 1
            correct += int(is_correct)
            invalid += int(pred not in VALID_OPTIONS)
            handle.write(
                json.dumps(
                    {
                        "id": sample.id,
                        "sample_id": sample.id,
                        "used_packet_sample_id": used_packet_sample_id,
                        "packet_ablation_mode": packet_ablation_mode,
                        "gold": gold,
                        "pred": pred,
                        "correct": is_correct,
                        "is_correct": is_correct,
                        "raw_output": raw_output,
                        "question": sample.receiver_input or sample.question,
                        "choices": sample.choices,
                        "mode": args.mode,
                        "scoring_mode": args.scoring_mode,
                        "option_logprobs": option_logprobs_payload,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    return build_summary(
        dataset=dataset.samples[0].dataset if dataset.samples else "",
        config=dataset.samples[0].config if dataset.samples else "",
        split=args.split,
        mode=args.mode,
        total=total,
        correct=correct,
        invalid=invalid,
        model=args.receiver_model_name_or_path,
        checkpoint=str(args.checkpoint_path or ""),
        max_eval_samples=args.max_samples,
        packet_ablation_mode=packet_ablation_mode,
        packet_ablation_seed=args.packet_ablation_seed
        if packet_ablation_mode in {"shuffle", "random"}
        else None,
        scoring_mode=args.scoring_mode,
        experiment_name=args.experiment_name,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate fact-based MCQA modes.")
    parser.add_argument("--mode", choices=("no_comm", "text_comm", "cpmb"), required=True)
    parser.add_argument("--split", choices=("validation", "test", "train"), default="validation")
    parser.add_argument("--input_path", type=Path, required=True)
    parser.add_argument("--output_path", type=Path, required=True)
    parser.add_argument("--summary_output_path", type=Path, required=True)
    parser.add_argument("--experiment_name", type=str, default="")
    parser.add_argument("--model_name_or_path", type=str, default="")
    parser.add_argument("--sender_model_name_or_path", type=str, default="")
    parser.add_argument("--receiver_model_name_or_path", type=str, default="")
    parser.add_argument("--checkpoint_path", type=Path, default=None)
    parser.add_argument("--packet_cache_dir", type=Path, default=None)
    parser.add_argument("--use_sender_cache_only", action="store_true")
    parser.add_argument("--shuffle_packet", action="store_true")
    parser.add_argument("--shuffle_seed", type=int, default=42)
    parser.add_argument(
        "--packet_ablation_mode",
        choices=("normal", "shuffle", "zero", "random", "mean"),
        default="normal",
    )
    parser.add_argument("--packet_ablation_seed", type=int, default=42)
    parser.add_argument("--random_packet_scale", type=float, default=1.0)
    parser.add_argument("--mean_packet_cache_path", type=Path, default=None)
    parser.add_argument(
        "--scoring_mode",
        choices=("generate", "option_logprob"),
        default="generate",
    )
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_input_length", type=int, default=1024)
    parser.add_argument("--max_sender_input_length", type=int, default=1024)
    parser.add_argument("--max_new_tokens", type=int, default=8)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--sender_path", choices=("simplified", "final_v2"), default="final_v2")
    parser.add_argument("--reader_path", choices=("legacy", "final_v2"), default="final_v2")
    parser.add_argument("--sender_layer_indices", type=str, default="12,16,20,24")
    parser.add_argument("--receiver_inject_layer_indices", type=str, default="10,18,26")
    parser.add_argument("--packet_length", type=int, default=16)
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
    set_global_seed(args.seed)
    args.input_path = args.input_path.expanduser().resolve()
    args.output_path = args.output_path.expanduser().resolve()
    args.summary_output_path = args.summary_output_path.expanduser().resolve()
    if args.checkpoint_path is not None:
        args.checkpoint_path = args.checkpoint_path.expanduser().resolve()
    if args.packet_cache_dir is not None:
        args.packet_cache_dir = args.packet_cache_dir.expanduser().resolve()
    if not args.input_path.is_file():
        raise FileNotFoundError(f"Input file does not exist: {args.input_path}")
    if args.max_samples is not None and args.max_samples <= 0:
        raise ValueError("--max_samples must be positive when provided.")
    if args.mode in {"no_comm", "text_comm"} and not args.model_name_or_path:
        raise ValueError("--model_name_or_path is required for baseline modes.")
    if args.random_packet_scale < 0:
        raise ValueError("--random_packet_scale must be >= 0.")
    if args.mode == "cpmb":
        if not args.receiver_model_name_or_path:
            raise ValueError("--receiver_model_name_or_path is required for cpmb mode.")
        if not args.sender_model_name_or_path:
            raise ValueError("--sender_model_name_or_path is required for cpmb mode.")
        if args.checkpoint_path is not None and not args.checkpoint_path.is_file():
            raise FileNotFoundError(f"Checkpoint does not exist: {args.checkpoint_path}")
        if args.use_sender_cache_only and (
            args.packet_cache_dir is None or not args.packet_cache_dir.is_dir()
        ):
            raise FileNotFoundError(
                "--use_sender_cache_only requires an existing --packet_cache_dir."
            )

    summary = evaluate_cpmb_mode(args) if args.mode == "cpmb" else evaluate_text_mode(args)
    write_json(args.summary_output_path, summary)
    print(f"[eval_openbookqa_mcqa] summary: {json.dumps(summary, ensure_ascii=False)}")
    print(f"[eval_openbookqa_mcqa] predictions: {args.output_path}")
    print(f"[eval_openbookqa_mcqa] summary_path: {args.summary_output_path}")


if __name__ == "__main__":
    main()
