from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

try:
    from cpmb.data.train_dataset import CPMBTrainDataset, cpmb_collate_fn
    from cpmb.eval.metrics import score_prediction
    from cpmb.models.cpmb_model import CPMBModel
    from cpmb.utils.config import ensure_project_dirs, get_project_paths
    from cpmb.utils.experiment_config import (
        EvalExperimentConfig,
        resolve_default_test_cache_dir,
        resolve_default_test_results_dir,
        resolve_default_test_teacher_cache_dir,
    )
except ImportError:
    sys.path.append(str(Path(__file__).resolve().parents[2]))
    from cpmb.data.train_dataset import CPMBTrainDataset, cpmb_collate_fn
    from cpmb.eval.metrics import score_prediction
    from cpmb.models.cpmb_model import CPMBModel
    from cpmb.utils.config import ensure_project_dirs, get_project_paths
    from cpmb.utils.experiment_config import (
        EvalExperimentConfig,
        resolve_default_test_cache_dir,
        resolve_default_test_results_dir,
        resolve_default_test_teacher_cache_dir,
    )


DEFAULT_SENDER_MODEL_NAME = "meta-llama/Llama-3.1-8B-Instruct"
DEFAULT_RECEIVER_MODEL_NAME = "REPLACE_WITH_MPT_MODEL_NAME"
DEFAULT_SENDER_LAYER_INDICES = "18,22,26,30"
DEFAULT_RECEIVER_INJECT_LAYER_INDICES = "8,12,16,20"
DEFAULT_SENDER_PATH = "simplified"
DEFAULT_READER_PATH = "legacy"


def parse_layer_indices(raw_value: str) -> list[int]:
    layer_indices = [int(item.strip()) for item in raw_value.split(",") if item.strip()]
    if not layer_indices:
        raise ValueError("Layer index list must not be empty.")
    return layer_indices


def resolve_default_input_path() -> Path:
    paths = get_project_paths()
    test_path = paths.data.truncated / "qasper" / "qasper_test_trunc4096.jsonl"
    if test_path.is_file():
        return test_path
    return paths.data.truncated / "qasper" / "qasper_validation_trunc4096.jsonl"


def resolve_default_output_path() -> Path:
    return resolve_default_test_results_dir("cpmb") / "cpmb_eval_predictions.jsonl"


def resolve_default_summary_output_path(output_path: Path) -> Path:
    return output_path.with_name(f"{output_path.stem}_summary.json")


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def compute_budget_proxy_summary(
    *,
    avg_gate_value: float,
    avg_packet_norm: float,
    budget_mode: str,
    budget_gate_target: float,
    budget_packet_rms_target: float,
) -> dict[str, float]:
    gate_penalty = max(avg_gate_value - budget_gate_target, 0.0)
    packet_rms_penalty = max(avg_packet_norm - budget_packet_rms_target, 0.0)
    budget_loss = 0.0
    if budget_mode == "gate_mean":
        budget_loss = gate_penalty
    elif budget_mode == "gate_mean_packet_rms":
        budget_loss = gate_penalty + packet_rms_penalty
    return {
        "budget_proxy_loss": float(budget_loss),
        "budget_gate_penalty": float(gate_penalty),
        "budget_packet_rms_penalty": float(packet_rms_penalty),
    }


def run_validation(
    model: CPMBModel,
    input_path: str | Path,
    packet_cache_dir: str | Path | None,
    max_samples: int | None,
    max_receiver_input_length: int,
    max_new_tokens: int,
    output_path: str | Path,
    budget_mode: str = "off",
    budget_gate_target: float = 0.30,
    budget_packet_rms_target: float = 1.0,
) -> dict[str, Any]:
    dataset = CPMBTrainDataset(
        input_path=input_path,
        packet_cache_dir=packet_cache_dir,
        require_sender_cache=model.use_sender_cache_only,
        max_samples=max_samples,
    )
    loader = DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=cpmb_collate_fn)

    output_path = Path(output_path).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    total = 0
    exact_match_sum = 0.0
    f1_sum = 0.0
    runtime_info = model.get_runtime_info()
    selected_token_counts = []
    candidate_token_counts = []
    candidate_layer_counts = []
    selected_candidate_ratios = []
    gate_values = []
    gate_activation_ratios = []
    packet_norms = []
    packet_slot_counts = []
    with output_path.open("w", encoding="utf-8") as handle:
        for batch in loader:
            predictions, packet_output, receiver_output = model.generate(
                batch=batch,
                max_receiver_input_length=max_receiver_input_length,
                max_new_tokens=max_new_tokens,
            )
            mean_gate_value = 0.0
            mean_gate_activation_ratio = 0.0
            if receiver_output.injection_state:
                per_layer_gate_values = [
                    float(layer_state["gate_value"])
                    for layer_state in receiver_output.injection_state.values()
                    if layer_state.get("gate_value") is not None
                ]
                per_layer_gate_activation_ratios = [
                    float(layer_state["gate_activation_ratio"])
                    for layer_state in receiver_output.injection_state.values()
                    if layer_state.get("gate_activation_ratio") is not None
                ]
                if per_layer_gate_values:
                    mean_gate_value = float(
                        sum(per_layer_gate_values) / len(per_layer_gate_values)
                    )
                    gate_values.append(mean_gate_value)
                if per_layer_gate_activation_ratios:
                    mean_gate_activation_ratio = float(
                        sum(per_layer_gate_activation_ratios)
                        / len(per_layer_gate_activation_ratios)
                    )
                    gate_activation_ratios.append(mean_gate_activation_ratio)
            for sample_id, question, prediction, gold_answer, packet in zip(
                batch.sample_ids,
                batch.questions,
                predictions,
                batch.answers,
                packet_output.packets,
            ):
                selected_token_count = packet.metadata.get("selected_token_count")
                candidate_token_count = packet.metadata.get("candidate_token_count")
                selected_candidate_ratio = 0.0
                if selected_token_count is not None:
                    selected_token_counts.append(float(selected_token_count))
                if candidate_token_count is not None:
                    candidate_token_counts.append(float(candidate_token_count))
                candidate_layer_indices = packet.metadata.get("candidate_layer_indices") or []
                if candidate_layer_indices:
                    candidate_layer_counts.append(float(len(candidate_layer_indices)))
                if selected_token_count is not None and candidate_token_count not in (None, 0):
                    selected_candidate_ratio = float(selected_token_count) / float(
                        candidate_token_count
                    )
                    selected_candidate_ratios.append(selected_candidate_ratio)
                packet_norm = float(packet.packet.float().pow(2).mean().sqrt().item())
                packet_norms.append(packet_norm)
                packet_slot_counts.append(float(packet.packet_length))
                metrics = score_prediction(prediction, gold_answer)
                total += 1
                exact_match_sum += metrics.exact_match
                f1_sum += metrics.f1
                record = {
                    "id": sample_id,
                    "question": question,
                    "prediction": prediction,
                    "gold_answer": gold_answer,
                    "exact_match": metrics.exact_match,
                    "f1": metrics.f1,
                    "sender_path": packet.metadata.get("sender_path"),
                    "reader_path": runtime_info.reader_path,
                    "cache_version": packet.metadata.get("cache_version"),
                    "candidate_layer_indices": packet.metadata.get(
                        "candidate_layer_indices"
                    ),
                    "candidate_pool_mode": packet.metadata.get("candidate_pool_mode"),
                    "packet_pooling_mode": packet.metadata.get("packet_pooling_mode"),
                    "packet_space": packet.metadata.get("packet_space"),
                    "packet_latent_dim": packet.metadata.get("packet_latent_dim"),
                    "receiver_projection_rank": runtime_info.receiver_projection_rank,
                    "receiver_use_token_gate": runtime_info.receiver_use_token_gate,
                    "receiver_inject_layer_indices": runtime_info.receiver_inject_layer_indices,
                    "selected_token_count": selected_token_count,
                    "candidate_token_count": candidate_token_count,
                    "selected_candidate_ratio": selected_candidate_ratio,
                    "mean_gate_value": mean_gate_value,
                    "mean_gate_activation_ratio": mean_gate_activation_ratio,
                    "packet_norm": packet_norm,
                    "candidate_layer_count": len(candidate_layer_indices),
                    "selected_token_positions": packet.metadata.get(
                        "selected_token_positions"
                    ),
                    "packet_length": packet.packet_length,
                    "packet_dim": packet.packet_dim,
                }
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    summary = {
        "count": total,
        "exact_match": exact_match_sum / total if total else 0.0,
        "f1": f1_sum / total if total else 0.0,
        "avg_selected_token_count": (
            sum(selected_token_counts) / len(selected_token_counts)
            if selected_token_counts
            else 0.0
        ),
        "avg_candidate_token_count": (
            sum(candidate_token_counts) / len(candidate_token_counts)
            if candidate_token_counts
            else 0.0
        ),
        "avg_selected_candidate_ratio": (
            sum(selected_candidate_ratios) / len(selected_candidate_ratios)
            if selected_candidate_ratios
            else 0.0
        ),
        "avg_candidate_layer_count": (
            sum(candidate_layer_counts) / len(candidate_layer_counts)
            if candidate_layer_counts
            else 0.0
        ),
        "avg_gate_value": sum(gate_values) / len(gate_values) if gate_values else 0.0,
        "avg_gate_activation_ratio": (
            sum(gate_activation_ratios) / len(gate_activation_ratios)
            if gate_activation_ratios
            else 0.0
        ),
        "avg_packet_norm": sum(packet_norms) / len(packet_norms) if packet_norms else 0.0,
        "avg_packet_slot_count": (
            sum(packet_slot_counts) / len(packet_slot_counts)
            if packet_slot_counts
            else 0.0
        ),
        "output_path": str(output_path),
    }
    summary.update(
        compute_budget_proxy_summary(
            avg_gate_value=float(summary["avg_gate_value"]),
            avg_packet_norm=float(summary["avg_packet_norm"]),
            budget_mode=budget_mode,
            budget_gate_target=budget_gate_target,
            budget_packet_rms_target=budget_packet_rms_target,
        )
    )
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate the CPMB CE student model.")
    parser.add_argument("--experiment_name", type=str, default="cpmb")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--test_input_path",
        "--input_path",
        dest="test_input_path",
        type=Path,
        default=resolve_default_input_path(),
    )
    parser.add_argument(
        "--sender_model_name_or_path",
        type=str,
        default=DEFAULT_SENDER_MODEL_NAME,
    )
    parser.add_argument(
        "--receiver_model_name_or_path",
        type=str,
        default=DEFAULT_RECEIVER_MODEL_NAME,
    )
    parser.add_argument("--checkpoint_path", type=Path, default=None)
    parser.add_argument(
        "--test_packet_cache_dir",
        "--packet_cache_dir",
        dest="test_packet_cache_dir",
        type=Path,
        default=resolve_default_test_cache_dir(),
    )
    parser.add_argument(
        "--test_teacher_cache_dir",
        type=Path,
        default=resolve_default_test_teacher_cache_dir(),
    )
    parser.add_argument("--use_sender_cache_only", action="store_true")
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument(
        "--sender_path",
        type=str,
        choices=("simplified", "final_v2"),
        default=DEFAULT_SENDER_PATH,
    )
    parser.add_argument(
        "--reader_path",
        type=str,
        choices=("legacy", "final_v2"),
        default=DEFAULT_READER_PATH,
    )
    parser.add_argument(
        "--sender_layer_indices",
        type=str,
        default=DEFAULT_SENDER_LAYER_INDICES,
    )
    parser.add_argument(
        "--receiver_inject_layer_indices",
        type=str,
        default=DEFAULT_RECEIVER_INJECT_LAYER_INDICES,
    )
    parser.add_argument("--packet_length", type=int, default=32)
    parser.add_argument("--packet_proj_dim", type=int, default=1024)
    parser.add_argument("--t_sel", type=int, default=192)
    parser.add_argument("--t_cand", type=int, default=288)
    parser.add_argument(
        "--candidate_pool_mode",
        type=str,
        choices=("manual", "auto_band"),
        default="manual",
    )
    parser.add_argument(
        "--candidate_pool_start_ratio",
        type=float,
        default=0.35,
    )
    parser.add_argument(
        "--candidate_pool_end_ratio",
        type=float,
        default=0.80,
    )
    parser.add_argument(
        "--selection_window_size",
        "--w",
        dest="selection_window_size",
        type=int,
        default=256,
    )
    parser.add_argument(
        "--selection_per_window_quota",
        "--k_b",
        dest="selection_per_window_quota",
        type=int,
        default=1,
    )
    parser.add_argument(
        "--redundancy_radius",
        "--r",
        dest="redundancy_radius",
        type=int,
        default=6,
    )
    parser.add_argument("--tau_red", type=float, default=0.90)
    parser.add_argument("--lambda_v", type=float, default=0.55)
    parser.add_argument("--lambda_q", type=float, default=0.30)
    parser.add_argument("--lambda_r", type=float, default=0.15)
    parser.add_argument("--eta_v", type=float, default=0.45)
    parser.add_argument("--eta_k", type=float, default=0.20)
    parser.add_argument("--eta_d", type=float, default=0.35)
    parser.add_argument(
        "--sender_projection_rank",
        "--r_f",
        dest="sender_projection_rank",
        type=int,
        default=64,
    )
    parser.add_argument(
        "--packet_pooling_mode",
        type=str,
        choices=("simple", "low_rank_v1"),
        default="simple",
    )
    parser.add_argument(
        "--receiver_projection_rank",
        type=int,
        default=64,
    )
    parser.add_argument(
        "--receiver_use_token_gate",
        type=int,
        choices=(0, 1),
        default=1,
    )
    parser.add_argument("--max_sender_input_length", type=int, default=4096)
    parser.add_argument("--max_receiver_input_length", type=int, default=4096)
    parser.add_argument("--max_new_tokens", type=int, default=64)
    parser.add_argument(
        "--kd_schedule_type",
        type=str,
        choices=("static", "linear_warmup"),
        default="static",
    )
    parser.add_argument("--kd_weight", type=float, default=0.0)
    parser.add_argument("--kd_lambda_start", type=float, default=None)
    parser.add_argument("--kd_lambda_end", type=float, default=None)
    parser.add_argument("--kd_warmup_steps", type=int, default=0)
    parser.add_argument(
        "--kd_invalid_index_policy",
        type=str,
        choices=("skip", "clamp"),
        default="skip",
    )
    parser.add_argument("--budget_weight", type=float, default=0.0)
    parser.add_argument(
        "--budget_mode",
        type=str,
        choices=("off", "gate_mean", "gate_mean_packet_rms"),
        default="off",
    )
    parser.add_argument("--budget_gate_target", type=float, default=0.30)
    parser.add_argument("--budget_packet_rms_target", type=float, default=1.0)
    parser.add_argument("--match_gate_enabled", type=int, choices=(0, 1), default=0)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--output_path", type=Path, default=resolve_default_output_path())
    parser.add_argument("--summary_output_path", type=Path, default=None)
    return parser


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.receiver_model_name_or_path == DEFAULT_RECEIVER_MODEL_NAME:
        raise ValueError("--receiver_model_name_or_path is required.")
    set_global_seed(args.seed)
    if args.seed < 0:
        raise ValueError("--seed must be >= 0.")

    output_path = args.output_path.expanduser().resolve()
    summary_output_path = (
        args.summary_output_path.expanduser().resolve()
        if args.summary_output_path is not None
        else resolve_default_summary_output_path(output_path)
    )
    config = EvalExperimentConfig(
        experiment_name=args.experiment_name,
        seed=args.seed,
        sender_model_name_or_path=args.sender_model_name_or_path,
        receiver_model_name_or_path=args.receiver_model_name_or_path,
        test_input_path=args.test_input_path.expanduser().resolve(),
        test_packet_cache_dir=(
            args.test_packet_cache_dir.expanduser().resolve()
            if args.test_packet_cache_dir is not None
            else None
        ),
        test_teacher_cache_dir=(
            args.test_teacher_cache_dir.expanduser().resolve()
            if args.test_teacher_cache_dir is not None
            else None
        ),
        checkpoint_path=(
            args.checkpoint_path.expanduser().resolve()
            if args.checkpoint_path is not None
            else None
        ),
        output_path=output_path,
        summary_output_path=summary_output_path,
        device=args.device,
        use_sender_cache_only=args.use_sender_cache_only,
        max_samples=args.max_samples,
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
        max_sender_input_length=args.max_sender_input_length,
        max_receiver_input_length=args.max_receiver_input_length,
        max_new_tokens=args.max_new_tokens,
        kd_weight=args.kd_weight,
        kd_schedule_type=args.kd_schedule_type,
        kd_lambda_start=(
            args.kd_lambda_start
            if args.kd_lambda_start is not None
            else args.kd_weight
            if args.kd_schedule_type == "static"
            else 0.0
        ),
        kd_lambda_end=(
            args.kd_lambda_end if args.kd_lambda_end is not None else args.kd_weight
        ),
        kd_warmup_steps=args.kd_warmup_steps,
        kd_invalid_index_policy=args.kd_invalid_index_policy,
        budget_weight=args.budget_weight,
        budget_mode=args.budget_mode,
        budget_gate_target=args.budget_gate_target,
        budget_packet_rms_target=args.budget_packet_rms_target,
        match_gate_enabled=bool(args.match_gate_enabled),
    )
    if not config.test_input_path.is_file():
        raise FileNotFoundError(f"Test input file does not exist: {config.test_input_path}")
    if config.checkpoint_path is not None and not config.checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {config.checkpoint_path}")
    if config.max_sender_input_length <= 0 or config.max_receiver_input_length <= 0:
        raise ValueError("max_sender_input_length and max_receiver_input_length must be positive.")
    if config.receiver_projection_rank <= 0:
        raise ValueError("receiver_projection_rank must be positive.")
    if config.kd_lambda_start < 0 or config.kd_lambda_end < 0:
        raise ValueError("kd_lambda_start and kd_lambda_end must be >= 0.")
    if config.kd_warmup_steps < 0:
        raise ValueError("kd_warmup_steps must be >= 0.")
    if config.kd_invalid_index_policy not in {"skip", "clamp"}:
        raise ValueError("kd_invalid_index_policy must be one of: skip, clamp.")
    if config.budget_weight < 0:
        raise ValueError("budget_weight must be >= 0.")
    if config.budget_gate_target < 0 or config.budget_packet_rms_target < 0:
        raise ValueError(
            "budget_gate_target and budget_packet_rms_target must be >= 0."
        )
    if not 0.0 <= config.candidate_pool_start_ratio <= 1.0:
        raise ValueError("candidate_pool_start_ratio must be in [0, 1].")
    if not 0.0 <= config.candidate_pool_end_ratio <= 1.0:
        raise ValueError("candidate_pool_end_ratio must be in [0, 1].")
    if config.candidate_pool_end_ratio < config.candidate_pool_start_ratio:
        raise ValueError(
            "candidate_pool_end_ratio must be >= candidate_pool_start_ratio."
        )
    if config.use_sender_cache_only:
        if config.test_packet_cache_dir is None:
            raise ValueError("--use_sender_cache_only requires --test_packet_cache_dir.")
        if not config.test_packet_cache_dir.is_dir():
            raise FileNotFoundError(
                f"Test packet cache dir does not exist: {config.test_packet_cache_dir}"
            )

    model = CPMBModel(
        sender_model_name_or_path=config.sender_model_name_or_path,
        receiver_model_name_or_path=config.receiver_model_name_or_path,
        device=config.device,
        packet_cache_dir=(
            str(config.test_packet_cache_dir)
            if config.test_packet_cache_dir is not None
            else None
        ),
        use_sender_cache_only=config.use_sender_cache_only,
        sender_path=config.sender_path,
        reader_path=config.reader_path,
        sender_layer_indices=config.sender_layer_indices,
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
        max_sender_input_length=config.max_sender_input_length,
        match_gate_enabled=config.match_gate_enabled,
    )
    if config.checkpoint_path is not None:
        model.load_trainable_checkpoint(str(config.checkpoint_path))

    print(f"[eval_cpmb] config: {json.dumps(config.to_dict(), ensure_ascii=False)}")
    summary = run_validation(
        model=model,
        input_path=config.test_input_path,
        packet_cache_dir=config.test_packet_cache_dir,
        max_samples=config.max_samples,
        max_receiver_input_length=config.max_receiver_input_length,
        max_new_tokens=config.max_new_tokens,
        output_path=config.output_path,
        budget_mode=config.budget_mode,
        budget_gate_target=config.budget_gate_target,
        budget_packet_rms_target=config.budget_packet_rms_target,
    )
    write_json(
        config.summary_output_path,
        {
            "config": config.to_dict(),
            "run_name": config.experiment_name,
            "runtime_info": model.get_runtime_info().__dict__,
            "summary": summary,
        },
    )
    print(f"[eval_cpmb] summary: {json.dumps(summary, ensure_ascii=False)}")
    print(f"[eval_cpmb] results written to: {config.output_path}")
    print(f"[eval_cpmb] summary written to: {config.summary_output_path}")


if __name__ == "__main__":
    main()
