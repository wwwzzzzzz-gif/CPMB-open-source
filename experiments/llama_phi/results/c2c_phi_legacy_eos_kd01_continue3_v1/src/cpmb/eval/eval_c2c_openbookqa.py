from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

try:
    from cpmb.data.train_dataset import CPMBTrainDataset, cpmb_collate_fn
    from cpmb.models.c2c_factprefix_model import C2CFactPrefixModel, parse_layer_indices
    from cpmb.train.mcqa_objectives import OPTION_LABELS
except ImportError:
    sys.path.append(str(Path(__file__).resolve().parents[2]))
    from cpmb.data.train_dataset import CPMBTrainDataset, cpmb_collate_fn
    from cpmb.models.c2c_factprefix_model import C2CFactPrefixModel, parse_layer_indices
    from cpmb.train.mcqa_objectives import OPTION_LABELS


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser("Evaluate OpenBookQA C2C-FactPrefix-Slice-L4.")
    parser.add_argument("--input_path", type=Path, required=True)
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--experiment_name", type=str, default="")
    parser.add_argument("--dataset", type=str, default="openbookqa")
    parser.add_argument("--config", type=str, default="")
    parser.add_argument("--sender_model_name_or_path", type=str, required=True)
    parser.add_argument("--receiver_model_name_or_path", type=str, required=True)
    parser.add_argument("--checkpoint_path", type=Path, required=True)
    parser.add_argument("--output_path", type=Path, required=True)
    parser.add_argument("--summary_output_path", type=Path, required=True)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--sender_layer_indices", type=str, default="16,20,24,28")
    parser.add_argument("--receiver_layer_indices", type=str, default="16,20,24,28")
    parser.add_argument("--fuser_rank", "--c2c_fuser_rank", dest="fuser_rank", type=int, default=None)
    parser.add_argument("--c2c_total_kv_pairs", "--total_kv_pairs", dest="c2c_total_kv_pairs", type=int, default=None)
    parser.add_argument("--c2c_target_comm_bytes_bf16", type=int, default=-1)
    parser.add_argument("--c2c_comm_ratio_to_cpmb", type=float, default=-1.0)
    parser.add_argument("--cpmb_slots", type=int, default=64)
    parser.add_argument("--cpmb_latent_dim", type=int, default=256)
    parser.add_argument(
        "--c2c_token_selection_strategy",
        "--token_selection_strategy",
        dest="c2c_token_selection_strategy",
        choices=("uniform_stride", "first"),
        default=None,
    )
    parser.add_argument("--max_seq_len", type=int, default=512)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--bf16", type=int, choices=(0, 1), default=1)
    parser.add_argument("--rope_align", type=int, choices=(0, 1), default=0)
    parser.add_argument("--sender_sees_receiver_text", type=int, choices=(0, 1), default=1)
    parser.add_argument("--disable_fusion", type=int, choices=(0, 1), default=0)
    parser.add_argument("--force_gate", type=float, default=None)
    parser.add_argument("--packet_ablation_mode", choices=("normal", "shuffle", "zero", "random"), default="normal")
    parser.add_argument("--packet_ablation_seed", type=int, default=42)
    parser.add_argument("--random_packet_scale", type=float, default=1.0)
    parser.add_argument("--scoring_mode", choices=("option_logprob",), default="option_logprob")
    return parser


def resolve_checkpoint_path(path: Path) -> Path:
    resolved = path.expanduser().resolve()
    if resolved.is_dir():
        resolved = resolved / "checkpoint_final.pt"
    if not resolved.is_file():
        raise FileNotFoundError(f"C2C checkpoint does not exist: {resolved}")
    return resolved


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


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
        shuffled_ids[index], shuffled_ids[swap_index] = shuffled_ids[swap_index], shuffled_ids[index]
    return dict(zip(sample_ids, shuffled_ids))


def sample_fact_payload(sample: Any) -> tuple[str, str, dict[str, Any]]:
    meta = dict(sample.meta) if isinstance(sample.meta, dict) else {}
    fact = str(
        meta.get("deepseek_fact1")
        or meta.get("fact1")
        or sample.context
        or sample.sender_input
        or ""
    ).strip()
    sender_input = sample.sender_input or (f"Fact:\n{fact}".strip() if fact else "")
    context = sample.context or fact
    meta["fact1"] = fact
    if sample.dataset == "arc_challenge":
        meta["deepseek_fact1"] = fact
    return sender_input, context, meta


def replace_sender_fact(sample: Any, source_sample: Any) -> Any:
    sender_input, context, meta = sample_fact_payload(source_sample)
    return replace(sample, sender_input=sender_input, context=context, meta=meta)


def resolve_c2c_config_for_eval(args: argparse.Namespace, checkpoint_path: Path) -> dict[str, Any]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    sender_layers = checkpoint.get("sender_layers", parse_layer_indices(args.sender_layer_indices))
    receiver_layers = checkpoint.get("receiver_layers", parse_layer_indices(args.receiver_layer_indices))
    if "sender_layers" in checkpoint and parse_layer_indices(args.sender_layer_indices) != list(sender_layers):
        print(
            "[c2c_eval] "
            f"ignoring CLI sender_layer_indices={args.sender_layer_indices}; "
            f"using checkpoint sender_layers={sender_layers}"
        )
    if "receiver_layers" in checkpoint and parse_layer_indices(args.receiver_layer_indices) != list(receiver_layers):
        print(
            "[c2c_eval] "
            f"ignoring CLI receiver_layer_indices={args.receiver_layer_indices}; "
            f"using checkpoint receiver_layers={receiver_layers}"
        )
    has_rank = "fuser_rank" in checkpoint
    fuser_rank = int(checkpoint.get("fuser_rank", args.fuser_rank or -1) or -1)
    if has_rank and args.fuser_rank is not None and int(args.fuser_rank) != fuser_rank:
        print(
            "[c2c_eval] "
            f"ignoring CLI fuser_rank={args.fuser_rank}; "
            f"using checkpoint fuser_rank={fuser_rank}"
        )
    has_budget = "c2c_total_kv_pairs" in checkpoint
    total_kv_pairs = int(
        checkpoint.get("c2c_total_kv_pairs", args.c2c_total_kv_pairs or -1) or -1
    )
    if (
        has_budget
        and args.c2c_total_kv_pairs is not None
        and int(args.c2c_total_kv_pairs) != total_kv_pairs
    ):
        print(
            "[c2c_eval] "
            f"ignoring CLI c2c_total_kv_pairs={args.c2c_total_kv_pairs}; "
            f"using checkpoint c2c_total_kv_pairs={total_kv_pairs}"
        )
    target_comm_bytes = int(
        checkpoint.get(
            "c2c_target_comm_bytes_bf16",
            args.c2c_target_comm_bytes_bf16,
        )
        or -1
    )
    comm_ratio = float(
        checkpoint.get("c2c_comm_ratio_to_cpmb", args.c2c_comm_ratio_to_cpmb) or -1.0
    )
    cpmb_slots = int(checkpoint.get("cpmb_slots", args.cpmb_slots) or args.cpmb_slots)
    cpmb_latent_dim = int(
        checkpoint.get("cpmb_latent_dim", args.cpmb_latent_dim) or args.cpmb_latent_dim
    )
    has_strategy = "c2c_token_selection_strategy" in checkpoint
    strategy = str(
        checkpoint.get(
            "c2c_token_selection_strategy",
            args.c2c_token_selection_strategy or "uniform_stride",
        )
    )
    if (
        has_strategy
        and args.c2c_token_selection_strategy is not None
        and args.c2c_token_selection_strategy != strategy
    ):
        print(
            "[c2c_eval] "
            f"ignoring CLI c2c_token_selection_strategy={args.c2c_token_selection_strategy}; "
            f"using checkpoint c2c_token_selection_strategy={strategy}"
        )
    sender_sees_receiver_text = bool(
        checkpoint.get("sender_sees_receiver_text", bool(args.sender_sees_receiver_text))
    )
    if (
        "sender_sees_receiver_text" in checkpoint
        and bool(args.sender_sees_receiver_text) != sender_sees_receiver_text
    ):
        print(
            "[c2c_eval] "
            f"ignoring CLI sender_sees_receiver_text={args.sender_sees_receiver_text}; "
            f"using checkpoint sender_sees_receiver_text={int(sender_sees_receiver_text)}"
        )
    return {
        "sender_layers": [int(layer) for layer in sender_layers],
        "receiver_layers": [int(layer) for layer in receiver_layers],
        "fuser_rank": fuser_rank,
        "c2c_total_kv_pairs": total_kv_pairs,
        "c2c_target_comm_bytes_bf16": target_comm_bytes,
        "c2c_comm_ratio_to_cpmb": comm_ratio,
        "cpmb_slots": cpmb_slots,
        "cpmb_latent_dim": cpmb_latent_dim,
        "c2c_token_selection_strategy": strategy,
        "sender_sees_receiver_text": sender_sees_receiver_text,
    }


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.random_packet_scale < 0:
        raise ValueError("--random_packet_scale must be >= 0.")
    checkpoint_path = resolve_checkpoint_path(args.checkpoint_path)
    c2c_config = resolve_c2c_config_for_eval(args, checkpoint_path)
    dataset = CPMBTrainDataset(args.input_path, max_samples=args.max_samples)
    packet_source_id_map = (
        build_packet_source_id_map(dataset.samples, args.packet_ablation_seed)
        if args.packet_ablation_mode == "shuffle"
        else {sample.id: sample.id for sample in dataset.samples}
    )
    sample_by_id = {sample.id: sample for sample in dataset.samples}
    model = C2CFactPrefixModel(
        sender_model_name_or_path=args.sender_model_name_or_path,
        receiver_model_name_or_path=args.receiver_model_name_or_path,
        device=args.device,
        sender_layer_indices=c2c_config["sender_layers"],
        receiver_layer_indices=c2c_config["receiver_layers"],
        max_seq_len=args.max_seq_len,
        disable_fusion=bool(args.disable_fusion),
        force_gate=args.force_gate,
        rope_align=bool(args.rope_align),
        fuser_rank=c2c_config["fuser_rank"],
        c2c_total_kv_pairs=c2c_config["c2c_total_kv_pairs"],
        c2c_target_comm_bytes_bf16=c2c_config["c2c_target_comm_bytes_bf16"],
        c2c_comm_ratio_to_cpmb=c2c_config["c2c_comm_ratio_to_cpmb"],
        cpmb_slots=c2c_config["cpmb_slots"],
        cpmb_latent_dim=c2c_config["cpmb_latent_dim"],
        c2c_token_selection_strategy=c2c_config["c2c_token_selection_strategy"],
        sender_sees_receiver_text=c2c_config["sender_sees_receiver_text"],
        packet_ablation_mode=args.packet_ablation_mode
        if args.packet_ablation_mode in {"zero", "random"}
        else "normal",
        packet_ablation_seed=args.packet_ablation_seed,
        random_packet_scale=args.random_packet_scale,
        torch_dtype_name="bf16" if args.bf16 else "fp16",
    )
    checkpoint = model.load_trainable_checkpoint(checkpoint_path)
    model.eval()

    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, collate_fn=cpmb_collate_fn)
    total = 0
    correct = 0
    invalid = 0
    budget_metric_sums: dict[str, float] = {
        "total_selected_kv_pairs": 0.0,
        "total_selected_vectors": 0.0,
        "estimated_comm_bytes_bf16": 0.0,
        "actual_estimated_comm_bytes_bf16": 0.0,
    }
    per_layer_selected_sums: dict[int, float] = {}
    per_layer_available_sums: dict[int, float] = {}
    with args.output_path.open("w", encoding="utf-8") as handle:
        for batch in loader:
            with torch.no_grad():
                c2c_samples = []
                used_packet_sample_ids = []
                for sample in batch.samples:
                    used_sample_id = packet_source_id_map.get(sample.id, sample.id)
                    used_packet_sample_ids.append(
                        used_sample_id if args.packet_ablation_mode == "shuffle" else sample.id
                    )
                    source_sample = sample_by_id.get(used_sample_id, sample)
                    c2c_samples.append(
                        replace_sender_fact(sample, source_sample)
                        if args.packet_ablation_mode == "shuffle"
                        else sample
                    )
                c2c_batch = replace(batch, samples=c2c_samples)
                output = model.compute_option_scores(c2c_batch.samples)
            batch_size = len(batch.samples)
            for key in budget_metric_sums:
                budget_metric_sums[key] += float(output.metrics.get(key, 0.0)) * batch_size
            for layer, value in output.metrics.get("per_layer_selected_count", {}).items():
                per_layer_selected_sums[int(layer)] = (
                    per_layer_selected_sums.get(int(layer), 0.0) + float(value) * batch_size
                )
            for layer, value in output.metrics.get("per_layer_available_count", {}).items():
                per_layer_available_sums[int(layer)] = (
                    per_layer_available_sums.get(int(layer), 0.0) + float(value) * batch_size
                )
            predictions = torch.argmax(output.option_scores, dim=-1).detach().cpu().tolist()
            scores_rows = output.option_scores.detach().cpu().tolist()
            for sample, c2c_sample, used_packet_sample_id, pred_index, score_row in zip(
                batch.samples,
                c2c_batch.samples,
                used_packet_sample_ids,
                predictions,
                scores_rows,
            ):
                pred = OPTION_LABELS[int(pred_index)]
                gold = sample.answer.strip().upper()
                is_correct = pred == gold
                total += 1
                correct += int(is_correct)
                invalid += int(pred not in OPTION_LABELS)
                fact = c2c_sample.context
                handle.write(
                    json.dumps(
                        {
                            "id": sample.id,
                            "sample_id": sample.id,
                            "used_packet_sample_id": used_packet_sample_id
                            if args.packet_ablation_mode == "shuffle"
                            else (
                                "__zero__"
                                if args.packet_ablation_mode == "zero"
                                else "__random__"
                                if args.packet_ablation_mode == "random"
                                else sample.id
                            ),
                            "packet_ablation_mode": args.packet_ablation_mode,
                            "question": sample.receiver_input or sample.question,
                            "fact": fact,
                            "gold": gold,
                            "answer": gold,
                            "pred": pred,
                            "prediction": pred,
                            "correct": is_correct,
                            "is_correct": is_correct,
                            "option_scores": {
                                label: float(value)
                                for label, value in zip(OPTION_LABELS, score_row)
                            },
                            "alignment_coverage": output.metrics.get("alignment_coverage_mean", 0.0),
                            "total_selected_kv_pairs": output.metrics.get(
                                "total_selected_kv_pairs", 0.0
                            ),
                            "total_selected_vectors": output.metrics.get(
                                "total_selected_vectors", 0.0
                            ),
                            "estimated_comm_bytes_bf16": output.metrics.get(
                                "estimated_comm_bytes_bf16", 0.0
                            ),
                            "actual_estimated_comm_bytes_bf16": output.metrics.get(
                                "actual_estimated_comm_bytes_bf16", 0.0
                            ),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

    budget_metric_means = {
        key: value / total if total else 0.0
        for key, value in budget_metric_sums.items()
    }
    per_layer_selected_count = {
        layer: value / total if total else 0.0
        for layer, value in per_layer_selected_sums.items()
    }
    per_layer_available_count = {
        layer: value / total if total else 0.0
        for layer, value in per_layer_available_sums.items()
    }
    summary = {
        "experiment_name": args.experiment_name or args.summary_output_path.parent.name,
        "dataset": (dataset.samples[0].dataset or args.dataset) if dataset.samples else args.dataset,
        "config": (dataset.samples[0].config or args.config) if dataset.samples else args.config,
        "method": "c2c_factprefix_slice_l4",
        "mode": "c2c",
        "packet_ablation_mode": args.packet_ablation_mode,
        "packet_ablation_seed": args.packet_ablation_seed
        if args.packet_ablation_mode in {"shuffle", "random"}
        else None,
        "scoring_mode": args.scoring_mode,
        "split": args.split,
        "total": total,
        "correct": correct,
        "accuracy": correct / total if total else 0.0,
        "invalid": invalid,
        "sender_layers": model.sender_layer_indices,
        "receiver_layers": model.receiver_layer_indices,
        "sender_sees_receiver_text": model.sender_sees_receiver_text,
        "layer_map": model.layer_map,
        "fuser": model.c2c_fuser.fuser_type,
        "fuser_rank": model.fuser_rank,
        "teacher_mode": checkpoint.get("teacher_mode"),
        "ce_weight": checkpoint.get("ce_weight"),
        "kd_weight": checkpoint.get("kd_weight"),
        "c2c_total_kv_pairs": model.c2c_total_kv_pairs,
        "c2c_target_comm_bytes_bf16": model.c2c_target_comm_bytes_bf16,
        "cpmb_slots": model.cpmb_slots,
        "cpmb_latent_dim": model.cpmb_latent_dim,
        "c2c_comm_ratio_to_cpmb": model.c2c_comm_ratio_to_cpmb,
        "c2c_token_selection_strategy": model.c2c_token_selection_strategy,
        "token_selection_strategy": model.c2c_token_selection_strategy,
        "c2c_budget_allocation": "even_by_receiver_layer",
        "per_layer_budget": model.per_layer_budget,
        "per_layer_stream_budget": model.per_layer_stream_budget,
        "per_layer_selected_count": per_layer_selected_count,
        "per_layer_available_count": per_layer_available_count,
        "total_selected_kv_pairs": budget_metric_means["total_selected_kv_pairs"],
        "total_selected_vectors": budget_metric_means["total_selected_vectors"],
        "estimated_comm_bytes_bf16": budget_metric_means["estimated_comm_bytes_bf16"],
        "actual_estimated_comm_bytes_bf16": budget_metric_means[
            "actual_estimated_comm_bytes_bf16"
        ],
        "max_seq_len": args.max_seq_len,
        "model": args.receiver_model_name_or_path,
        "sender_model": args.sender_model_name_or_path,
        "receiver_model": args.receiver_model_name_or_path,
        "checkpoint": str(checkpoint_path),
        "checkpoint_step": checkpoint.get("step"),
        "param_count": checkpoint.get("param_count"),
    }
    write_json(args.summary_output_path, summary)
    results_path = args.summary_output_path.parent / "results.json"
    if results_path != args.summary_output_path:
        write_json(results_path, summary)
    print(
        "[c2c_eval] "
        f"split={args.split} total={total} correct={correct} "
        f"accuracy={summary['accuracy']:.6f} invalid={invalid} "
        f"checkpoint={checkpoint_path} output={args.output_path.parent}"
    )


if __name__ == "__main__":
    main()
