from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader

try:
    from cpmb.data.train_dataset import CPMBTrainDataset, cpmb_collate_fn
    from cpmb.eval.eval_cpmb import run_validation
    from cpmb.models.cpmb_model import CPMBModel
    from cpmb.utils.config import ensure_project_dirs, get_project_paths
    from cpmb.utils.experiment_config import (
        TrainExperimentConfig,
        resolve_default_train_teacher_cache_dir,
        resolve_default_train_cache_dir,
        resolve_default_validation_results_dir,
        resolve_default_validation_teacher_cache_dir,
        resolve_default_validation_cache_dir,
    )
except ImportError:
    sys.path.append(str(Path(__file__).resolve().parents[2]))
    from cpmb.data.train_dataset import CPMBTrainDataset, cpmb_collate_fn
    from cpmb.eval.eval_cpmb import run_validation
    from cpmb.models.cpmb_model import CPMBModel
    from cpmb.utils.config import ensure_project_dirs, get_project_paths
    from cpmb.utils.experiment_config import (
        TrainExperimentConfig,
        resolve_default_train_teacher_cache_dir,
        resolve_default_train_cache_dir,
        resolve_default_validation_results_dir,
        resolve_default_validation_teacher_cache_dir,
        resolve_default_validation_cache_dir,
    )



# Validation selects by max-over-accepted-answer scoring, matching LongBench MuSiQue.
_run_validation_single_answer=run_validation
def run_validation(**kwargs):
    import statistics
    from cpmb.eval.metrics import score_prediction
    summary=_run_validation_single_answer(**kwargs)
    gold={x['id']:x for x in [json.loads(l) for l in Path(kwargs['input_path']).read_text().splitlines()]}
    p=Path(kwargs['output_path']);rows=[json.loads(l) for l in p.read_text().splitlines()]
    for x in rows:
        answers=gold[x['id']].get('answers',[gold[x['id']]['answer']])
        metrics=[score_prediction(x['prediction'],a) for a in answers]
        x['single_answer_f1']=x['f1'];x['single_answer_exact_match']=x['exact_match']
        x['answers']=answers;x['f1']=max(m.f1 for m in metrics);x['exact_match']=max(m.exact_match for m in metrics)
    p.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in rows))
    summary['f1']=statistics.mean(x['f1'] for x in rows);summary['exact_match']=statistics.mean(x['exact_match'] for x in rows)
    print('[musique alias-aware validation]',json.dumps(summary),flush=True)
    return summary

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


def resolve_default_train_input_path() -> Path:
    paths = get_project_paths()
    return paths.data.truncated / "qasper" / "qasper_train_trunc4096.jsonl"


def resolve_default_validation_input_path() -> Path:
    paths = get_project_paths()
    return paths.data.truncated / "qasper" / "qasper_validation_trunc4096.jsonl"


def resolve_default_output_dir() -> Path:
    paths = ensure_project_dirs()
    return paths.checkpoints.train / "cpmb"


def resolve_kd_lambda_current(
    *,
    schedule_type: str,
    step: int,
    lambda_start: float,
    lambda_end: float,
    warmup_steps: int,
) -> float:
    if schedule_type == "static":
        return float(lambda_end)
    if schedule_type == "linear_warmup":
        if warmup_steps <= 0:
            return float(lambda_end)
        progress = min(max(step, 0), warmup_steps) / float(warmup_steps)
        return float(lambda_start + progress * (lambda_end - lambda_start))
    raise ValueError(
        "kd_schedule_type must be one of: static, linear_warmup"
    )


def kd_schedule_requires_teacher(config: TrainExperimentConfig) -> bool:
    return max(config.kd_weight, config.kd_lambda_start, config.kd_lambda_end) > 0.0


def kd_schedule_enabled(config: TrainExperimentConfig) -> bool:
    return max(config.kd_weight, config.kd_lambda_start, config.kd_lambda_end) > 0.0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train the CPMB CE student model.")
    parser.add_argument("--experiment_name", type=str, default="cpmb")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train_input_path", type=Path, default=resolve_default_train_input_path())
    parser.add_argument(
        "--validation_input_path",
        type=Path,
        default=resolve_default_validation_input_path(),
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
    parser.add_argument(
        "--train_packet_cache_dir",
        "--packet_cache_dir",
        dest="train_packet_cache_dir",
        type=Path,
        default=resolve_default_train_cache_dir(),
    )
    parser.add_argument(
        "--validation_packet_cache_dir",
        type=Path,
        default=resolve_default_validation_cache_dir(),
    )
    parser.add_argument(
        "--train_teacher_cache_dir",
        type=Path,
        default=resolve_default_train_teacher_cache_dir(),
    )
    parser.add_argument(
        "--validation_teacher_cache_dir",
        type=Path,
        default=resolve_default_validation_teacher_cache_dir(),
    )
    parser.add_argument(
        "--use_sender_cache_only",
        action="store_true",
        help="Train with cached sender states only and do not load the sender model.",
    )
    parser.add_argument("--output_dir", type=Path, default=resolve_default_output_dir())
    parser.add_argument("--validation_results_dir", type=Path, default=None)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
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
        help="Comma-separated sender layer indices used for packet construction.",
    )
    parser.add_argument(
        "--receiver_inject_layer_indices",
        type=str,
        default=DEFAULT_RECEIVER_INJECT_LAYER_INDICES,
        help="Comma-separated receiver injection layer indices.",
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
    parser.add_argument("--max_train_samples", type=int, default=None)
    parser.add_argument("--max_validation_samples", type=int, default=None)
    parser.add_argument("--max_eval_new_tokens", type=int, default=64)
    parser.add_argument("--checkpoint_every_steps", type=int, default=500)
    parser.add_argument("--log_every_steps", type=int, default=10)
    parser.add_argument("--validate_every_steps", type=int, default=500)
    parser.add_argument("--max_steps", type=int, default=None)
    parser.add_argument("--ce_weight", type=float, default=1.0)
    parser.add_argument("--kd_weight", type=float, default=0.0)
    parser.add_argument("--kd_temperature", type=float, default=2.0)
    parser.add_argument(
        "--kd_schedule_type",
        type=str,
        choices=("static", "linear_warmup"),
        default="static",
    )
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
    parser.add_argument("--binding_loss_weight", type=float, default=0.0)
    parser.add_argument("--binding_negative_k", type=int, default=2)
    parser.add_argument(
        "--binding_negative_mode",
        type=str,
        choices=("hard", "first"),
        default="hard",
    )
    parser.add_argument("--binding_loss_every_n_steps", type=int, default=2)
    parser.add_argument(
        "--binding_score_reduction",
        type=str,
        choices=("mean",),
        default="mean",
    )
    parser.add_argument("--match_gate_enabled", type=int, choices=(0, 1), default=0)
    parser.add_argument("--match_loss_weight", type=float, default=0.0)
    parser.add_argument("--match_negative_k", type=int, default=4)
    parser.add_argument(
        "--match_negative_mode",
        type=str,
        choices=("hard", "first"),
        default="hard",
    )
    parser.add_argument("--match_loss_every_n_steps", type=int, default=1)
    parser.add_argument("--match_gate_detach_for_ce", type=int, choices=(0, 1), default=1)
    parser.add_argument("--match_gate_apply_step", type=int, default=400)
    parser.add_argument("--match_gate_warmup_steps", type=int, default=400)
    parser.add_argument("--match_detach_question_repr", type=int, choices=(0, 1), default=0)
    parser.add_argument("--match_detach_packet_repr", type=int, choices=(0, 1), default=0)
    parser.add_argument(
        "--resume_from_checkpoint",
        type=Path,
        default=None,
        help="Resume lightweight trainable states from a previous checkpoint.",
    )
    parser.add_argument(
        "--save_optimizer_state",
        action="store_true",
        help="Include optimizer state in checkpoints. Disabled by default for lightweight checkpoints.",
    )
    parser.add_argument(
        "--keep_last_n_checkpoints",
        type=int,
        default=2,
        help="Keep at most the last N step checkpoints. Set to 0 to disable step checkpoint retention.",
    )
    return parser


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def rotate_step_checkpoints(output_dir: Path, keep_last_n_checkpoints: int) -> None:
    if keep_last_n_checkpoints <= 0:
        for checkpoint_path in output_dir.glob("checkpoint_step_*.pt"):
            checkpoint_path.unlink(missing_ok=True)
        return

    checkpoint_paths = sorted(
        output_dir.glob("checkpoint_step_*.pt"),
        key=lambda path: int(path.stem.split("_")[-1]),
    )
    while len(checkpoint_paths) > keep_last_n_checkpoints:
        checkpoint_paths.pop(0).unlink(missing_ok=True)


def save_checkpoint(
    model: CPMBModel,
    optimizer: AdamW,
    output_path: Path,
    step: int,
    epoch: int,
    save_optimizer_state: bool,
    best_validation_exact_match: float,
    best_validation_f1: float,
    training_objective_config: dict[str, Any] | None = None,
    last_train_metrics: dict[str, Any] | None = None,
) -> None:
    model.save_trainable_checkpoint(
        output_path=str(output_path),
        optimizer=optimizer,
        step=step,
        epoch=epoch,
        save_optimizer_state=save_optimizer_state,
        extra_state={
            "best_validation_exact_match": best_validation_exact_match,
            "best_validation_f1": best_validation_f1,
            "training_objective_config": training_objective_config or {},
            "last_train_metrics": last_train_metrics or {},
        },
    )


def build_train_config(args: argparse.Namespace) -> TrainExperimentConfig:
    output_dir = args.output_dir.expanduser().resolve()
    kd_lambda_end = args.kd_lambda_end if args.kd_lambda_end is not None else args.kd_weight
    kd_lambda_start = (
        args.kd_lambda_start
        if args.kd_lambda_start is not None
        else kd_lambda_end
        if args.kd_schedule_type == "static"
        else 0.0
    )
    return TrainExperimentConfig(
        experiment_name=args.experiment_name,
        seed=args.seed,
        sender_model_name_or_path=args.sender_model_name_or_path,
        receiver_model_name_or_path=args.receiver_model_name_or_path,
        train_input_path=args.train_input_path.expanduser().resolve(),
        validation_input_path=args.validation_input_path.expanduser().resolve(),
        train_packet_cache_dir=(
            args.train_packet_cache_dir.expanduser().resolve()
            if args.train_packet_cache_dir is not None
            else None
        ),
        validation_packet_cache_dir=(
            args.validation_packet_cache_dir.expanduser().resolve()
            if args.validation_packet_cache_dir is not None
            else None
        ),
        train_teacher_cache_dir=(
            args.train_teacher_cache_dir.expanduser().resolve()
            if args.train_teacher_cache_dir is not None
            else None
        ),
        validation_teacher_cache_dir=(
            args.validation_teacher_cache_dir.expanduser().resolve()
            if args.validation_teacher_cache_dir is not None
            else None
        ),
        output_dir=output_dir,
        validation_results_dir=(
            args.validation_results_dir.expanduser().resolve()
            if args.validation_results_dir is not None
            else resolve_default_validation_results_dir(output_dir.name)
        ),
        device=args.device,
        use_sender_cache_only=args.use_sender_cache_only,
        epochs=args.epochs,
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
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
        max_train_samples=args.max_train_samples,
        max_validation_samples=args.max_validation_samples,
        max_eval_new_tokens=args.max_eval_new_tokens,
        checkpoint_every_steps=args.checkpoint_every_steps,
        log_every_steps=args.log_every_steps,
        validate_every_steps=args.validate_every_steps,
        max_steps=args.max_steps,
        resume_from_checkpoint=(
            args.resume_from_checkpoint.expanduser().resolve()
            if args.resume_from_checkpoint is not None
            else None
        ),
        save_optimizer_state=args.save_optimizer_state,
        keep_last_n_checkpoints=args.keep_last_n_checkpoints,
        ce_weight=args.ce_weight,
        kd_weight=args.kd_weight,
        kd_temperature=args.kd_temperature,
        kd_schedule_type=args.kd_schedule_type,
        kd_lambda_start=kd_lambda_start,
        kd_lambda_end=kd_lambda_end,
        kd_warmup_steps=args.kd_warmup_steps,
        kd_invalid_index_policy=args.kd_invalid_index_policy,
        budget_weight=args.budget_weight,
        budget_mode=args.budget_mode,
        budget_gate_target=args.budget_gate_target,
        budget_packet_rms_target=args.budget_packet_rms_target,
        binding_loss_weight=args.binding_loss_weight,
        binding_negative_k=args.binding_negative_k,
        binding_negative_mode=args.binding_negative_mode,
        binding_loss_every_n_steps=args.binding_loss_every_n_steps,
        binding_score_reduction=args.binding_score_reduction,
        match_gate_enabled=bool(args.match_gate_enabled),
        match_loss_weight=args.match_loss_weight,
        match_negative_k=args.match_negative_k,
        match_negative_mode=args.match_negative_mode,
        match_loss_every_n_steps=args.match_loss_every_n_steps,
        match_gate_detach_for_ce=bool(args.match_gate_detach_for_ce),
        match_gate_apply_step=args.match_gate_apply_step,
        match_gate_warmup_steps=args.match_gate_warmup_steps,
        match_detach_question_repr=bool(args.match_detach_question_repr),
        match_detach_packet_repr=bool(args.match_detach_packet_repr),
    )


def validate_train_config(config: TrainExperimentConfig) -> None:
    if config.receiver_model_name_or_path == DEFAULT_RECEIVER_MODEL_NAME:
        raise ValueError("--receiver_model_name_or_path is required for CPMB training.")
    if config.seed < 0:
        raise ValueError("seed must be >= 0.")
    if config.epochs <= 0 or config.batch_size <= 0 or config.gradient_accumulation_steps <= 0:
        raise ValueError("epochs, batch_size, and gradient_accumulation_steps must be positive.")
    if config.ce_weight < 0 or config.kd_weight < 0:
        raise ValueError("ce_weight and kd_weight must be >= 0.")
    if config.ce_weight == 0 and not kd_schedule_enabled(config):
        raise ValueError(
            "At least one of ce_weight or the KD schedule must be > 0."
        )
    if config.kd_temperature <= 0:
        raise ValueError("kd_temperature must be positive.")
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
    if config.binding_loss_weight < 0 or config.match_loss_weight < 0:
        raise ValueError("binding_loss_weight and match_loss_weight must be >= 0.")
    if config.binding_negative_k < 0 or config.match_negative_k < 0:
        raise ValueError("binding_negative_k and match_negative_k must be >= 0.")
    if config.binding_loss_every_n_steps < 0 or config.match_loss_every_n_steps < 0:
        raise ValueError("binding/match loss cadence must be >= 0.")
    if config.match_gate_apply_step < 0 or config.match_gate_warmup_steps < 0:
        raise ValueError("match_gate_apply_step and match_gate_warmup_steps must be >= 0.")
    if (
        (config.binding_loss_weight > 0.0 or config.match_loss_weight > 0.0)
        and not config.match_gate_enabled
    ):
        raise ValueError(
            "binding/match losses require --match_gate_enabled 1 so "
            "question-packet representations are available."
        )
    if config.max_steps is not None and config.max_steps <= 0:
        raise ValueError("--max_steps must be positive when provided.")
    if config.keep_last_n_checkpoints < 0:
        raise ValueError("--keep_last_n_checkpoints must be >= 0.")
    if config.max_sender_input_length <= 0 or config.max_receiver_input_length <= 0:
        raise ValueError("max_sender_input_length and max_receiver_input_length must be positive.")
    if (
        config.t_sel <= 0
        or config.t_cand <= 0
        or config.sender_projection_rank <= 0
        or config.receiver_projection_rank <= 0
    ):
        raise ValueError(
            "t_sel, t_cand, sender_projection_rank, and receiver_projection_rank must be positive."
        )
    if config.t_cand < config.t_sel:
        raise ValueError("t_cand must be >= t_sel.")
    if not 0.0 <= config.candidate_pool_start_ratio <= 1.0:
        raise ValueError("candidate_pool_start_ratio must be in [0, 1].")
    if not 0.0 <= config.candidate_pool_end_ratio <= 1.0:
        raise ValueError("candidate_pool_end_ratio must be in [0, 1].")
    if config.candidate_pool_end_ratio < config.candidate_pool_start_ratio:
        raise ValueError(
            "candidate_pool_end_ratio must be >= candidate_pool_start_ratio."
        )
    if not config.train_input_path.is_file():
        raise FileNotFoundError(f"Train input file does not exist: {config.train_input_path}")
    if config.validate_every_steps > 0 and not config.validation_input_path.is_file():
        raise FileNotFoundError(
            f"Validation input file does not exist: {config.validation_input_path}"
        )
    if config.resume_from_checkpoint is not None and not config.resume_from_checkpoint.is_file():
        raise FileNotFoundError(
            f"resume_from_checkpoint does not exist: {config.resume_from_checkpoint}"
        )

    if config.use_sender_cache_only:
        if config.train_packet_cache_dir is None:
            raise ValueError("--use_sender_cache_only requires --train_packet_cache_dir.")
        if not config.train_packet_cache_dir.is_dir():
            raise FileNotFoundError(
                f"Train packet cache dir does not exist: {config.train_packet_cache_dir}"
            )
        if config.validate_every_steps > 0:
            if config.validation_packet_cache_dir is None:
                raise ValueError(
                    "Validation requires --validation_packet_cache_dir when "
                    "--use_sender_cache_only is enabled."
                )
            if not config.validation_packet_cache_dir.is_dir():
                raise FileNotFoundError(
                    "Validation packet cache dir does not exist: "
                    f"{config.validation_packet_cache_dir}"
                )

    if kd_schedule_requires_teacher(config):
        if config.train_teacher_cache_dir is None:
            raise ValueError(
                "KD training requires --train_teacher_cache_dir."
            )
        if not config.train_teacher_cache_dir.is_dir():
            raise FileNotFoundError(
                f"Train teacher cache dir does not exist: {config.train_teacher_cache_dir}"
            )


def main() -> None:
    args = build_arg_parser().parse_args()
    config = build_train_config(args)
    validate_train_config(config)
    set_global_seed(config.seed)

    output_dir = config.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    config.validation_results_dir.mkdir(parents=True, exist_ok=True)
    train_log_path = output_dir / "train_log.jsonl"
    validation_log_path = output_dir / "validation_log.jsonl"
    setup_path = output_dir / "experiment_setup.json"

    train_dataset = CPMBTrainDataset(
        input_path=config.train_input_path,
        packet_cache_dir=config.train_packet_cache_dir,
        teacher_cache_dir=config.train_teacher_cache_dir,
        require_sender_cache=config.use_sender_cache_only,
        require_teacher_cache=kd_schedule_requires_teacher(config),
        max_samples=config.max_train_samples,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        collate_fn=cpmb_collate_fn,
    )

    model = CPMBModel(
        sender_model_name_or_path=config.sender_model_name_or_path,
        receiver_model_name_or_path=config.receiver_model_name_or_path,
        device=config.device,
        packet_cache_dir=(
            str(config.train_packet_cache_dir)
            if config.train_packet_cache_dir is not None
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
    runtime_info = model.get_runtime_info()
    parameter_summary = model.get_trainable_parameter_summary()

    print(f"[train_cpmb] runtime: {json.dumps(runtime_info.__dict__, ensure_ascii=False)}")
    print(
        "[train_cpmb] parameter_summary: "
        f"{json.dumps(parameter_summary.__dict__, ensure_ascii=False)}"
    )
    if parameter_summary.sender_backbone_trainable_parameters != 0:
        raise RuntimeError(
            "Sender backbone parameters are unexpectedly trainable. "
            f"count={parameter_summary.sender_backbone_trainable_parameters}"
        )
    if parameter_summary.receiver_backbone_trainable_parameters != 0:
        raise RuntimeError(
            "Receiver backbone parameters are unexpectedly trainable. "
            f"count={parameter_summary.receiver_backbone_trainable_parameters}"
        )

    training_objective_config = {
        "ce_weight": config.ce_weight,
        "kd_weight_legacy": config.kd_weight,
        "kd_schedule_type": config.kd_schedule_type,
        "kd_lambda_start": config.kd_lambda_start,
        "kd_lambda_end": config.kd_lambda_end,
        "kd_warmup_steps": config.kd_warmup_steps,
        "kd_temperature": config.kd_temperature,
        "kd_invalid_index_policy": config.kd_invalid_index_policy,
        "budget_weight": config.budget_weight,
        "budget_mode": config.budget_mode,
        "budget_gate_target": config.budget_gate_target,
        "budget_packet_rms_target": config.budget_packet_rms_target,
        "binding_loss_weight": config.binding_loss_weight,
        "binding_negative_k": config.binding_negative_k,
        "binding_negative_mode": config.binding_negative_mode,
        "binding_loss_every_n_steps": config.binding_loss_every_n_steps,
        "binding_score_reduction": config.binding_score_reduction,
        "match_gate_enabled": config.match_gate_enabled,
        "match_loss_weight": config.match_loss_weight,
        "match_negative_k": config.match_negative_k,
        "match_negative_mode": config.match_negative_mode,
        "match_loss_every_n_steps": config.match_loss_every_n_steps,
        "match_gate_detach_for_ce": config.match_gate_detach_for_ce,
        "match_gate_apply_step": config.match_gate_apply_step,
        "match_gate_warmup_steps": config.match_gate_warmup_steps,
        "match_detach_question_repr": config.match_detach_question_repr,
        "match_detach_packet_repr": config.match_detach_packet_repr,
    }
    kd_enabled = kd_schedule_enabled(config)
    budget_enabled = config.budget_weight > 0
    match_binding_enabled = (
        config.match_gate_enabled
        and (config.match_loss_weight > 0.0 or config.binding_loss_weight > 0.0)
    )
    write_json(
        setup_path,
        {
            "config": config.to_dict(),
            "run_name": output_dir.name,
            "runtime_info": runtime_info.__dict__,
            "parameter_summary": parameter_summary.__dict__,
            "training_objective": (
                "ce_kd_budget_match"
                if kd_enabled and config.ce_weight > 0 and budget_enabled and match_binding_enabled
                else "ce_kd_match"
                if kd_enabled and config.ce_weight > 0 and match_binding_enabled
                else "ce_budget_match"
                if config.ce_weight > 0 and budget_enabled and match_binding_enabled
                else "ce_match"
                if config.ce_weight > 0 and match_binding_enabled
                else "ce_kd_budget"
                if kd_enabled and config.ce_weight > 0 and budget_enabled
                else "ce_kd"
                if kd_enabled and config.ce_weight > 0
                else "kd_only"
                if kd_enabled
                else "ce_budget"
                if budget_enabled
                else "ce_only"
            ),
            "training_objective_config": training_objective_config,
        },
    )

    optimizer_parameters = model.trainable_parameters()
    if not optimizer_parameters:
        raise RuntimeError("No trainable CPMB parameters were found.")
    optimizer = AdamW(
        optimizer_parameters,
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    global_step = 0
    start_epoch = 1
    best_validation_exact_match = 0.0
    best_validation_f1 = 0.0

    if config.resume_from_checkpoint is not None:
        checkpoint = model.load_trainable_checkpoint(str(config.resume_from_checkpoint))
        if "optimizer" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer"])
        global_step = int(checkpoint.get("step", 0))
        start_epoch = max(1, int(checkpoint.get("epoch", 1)))
        best_validation_exact_match = float(
            checkpoint.get("best_validation_exact_match", 0.0)
        )
        best_validation_f1 = float(checkpoint.get("best_validation_f1", 0.0))
        print(
            "[train_cpmb] resume: "
            f"{json.dumps({'checkpoint': str(config.resume_from_checkpoint), 'step': global_step, 'epoch': start_epoch}, ensure_ascii=False)}"
        )

    last_epoch = start_epoch - 1
    stop_training = False
    last_train_metrics: dict[str, Any] = {}
    optimizer.zero_grad(set_to_none=True)
    for epoch in range(start_epoch, config.epochs + 1):
        last_epoch = epoch
        model.train()
        for batch_index, batch in enumerate(train_loader, start=1):
            global_step += 1
            lambda_kd_current = resolve_kd_lambda_current(
                schedule_type=config.kd_schedule_type,
                step=global_step,
                lambda_start=config.kd_lambda_start,
                lambda_end=config.kd_lambda_end,
                warmup_steps=config.kd_warmup_steps,
            )
            forward_output = model(
                batch=batch,
                max_receiver_input_length=config.max_receiver_input_length,
                training_step=global_step,
                teacher_topk_batch=(
                    batch.teacher_topk_entries if kd_schedule_requires_teacher(config) else None
                ),
                kd_temperature=config.kd_temperature,
                kd_weight=lambda_kd_current,
                kd_invalid_index_policy=config.kd_invalid_index_policy,
                ce_weight=config.ce_weight,
                budget_weight=config.budget_weight,
                budget_mode=config.budget_mode,
                budget_gate_target=config.budget_gate_target,
                budget_packet_rms_target=config.budget_packet_rms_target,
                binding_loss_weight=config.binding_loss_weight,
                binding_negative_k=config.binding_negative_k,
                binding_negative_mode=config.binding_negative_mode,
                binding_loss_every_n_steps=config.binding_loss_every_n_steps,
                binding_score_reduction=config.binding_score_reduction,
                match_gate_enabled=config.match_gate_enabled,
                match_loss_weight=config.match_loss_weight,
                match_negative_k=config.match_negative_k,
                match_negative_mode=config.match_negative_mode,
                match_loss_every_n_steps=config.match_loss_every_n_steps,
                match_gate_detach_for_ce=config.match_gate_detach_for_ce,
                match_gate_apply_step=config.match_gate_apply_step,
                match_gate_warmup_steps=config.match_gate_warmup_steps,
                match_detach_question_repr=config.match_detach_question_repr,
                match_detach_packet_repr=config.match_detach_packet_repr,
            )
            scaled_loss = forward_output.loss / config.gradient_accumulation_steps
            scaled_loss.backward()

            if global_step % config.gradient_accumulation_steps == 0:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            if global_step % config.log_every_steps == 0:
                train_record = {
                    "experiment_name": config.experiment_name,
                    "run_name": output_dir.name,
                    "seed": config.seed,
                    "epoch": epoch,
                    "step": global_step,
                    "learning_rate": float(optimizer.param_groups[0]["lr"]),
                    "batch_size": len(batch.sample_ids),
                    "reader_path": runtime_info.reader_path,
                    "packet_space": runtime_info.packet_space,
                    "packet_latent_dim": runtime_info.packet_input_dim
                    if runtime_info.packet_space == "latent"
                    else None,
                    "receiver_projection_rank": runtime_info.receiver_projection_rank,
                    "token_gate_enabled": runtime_info.receiver_use_token_gate,
                    **forward_output.metrics,
                }
                last_train_metrics = train_record
                append_jsonl(train_log_path, train_record)
                print(f"[train_cpmb] {json.dumps(train_record, ensure_ascii=False)}")

            if config.checkpoint_every_steps > 0 and global_step % config.checkpoint_every_steps == 0:
                checkpoint_path = output_dir / f"checkpoint_step_{global_step}.pt"
                save_checkpoint(
                    model=model,
                    optimizer=optimizer,
                    output_path=checkpoint_path,
                    step=global_step,
                    epoch=epoch,
                    save_optimizer_state=config.save_optimizer_state,
                    best_validation_exact_match=best_validation_exact_match,
                    best_validation_f1=best_validation_f1,
                    training_objective_config=training_objective_config,
                    last_train_metrics=last_train_metrics,
                )
                save_checkpoint(
                    model=model,
                    optimizer=optimizer,
                    output_path=output_dir / "checkpoint_last.pt",
                    step=global_step,
                    epoch=epoch,
                    save_optimizer_state=config.save_optimizer_state,
                    best_validation_exact_match=best_validation_exact_match,
                    best_validation_f1=best_validation_f1,
                    training_objective_config=training_objective_config,
                    last_train_metrics=last_train_metrics,
                )
                rotate_step_checkpoints(output_dir, config.keep_last_n_checkpoints)
                print(f"[train_cpmb] checkpoint saved: {checkpoint_path}")

            if config.validate_every_steps > 0 and global_step % config.validate_every_steps == 0:
                validation_predictions_path = (
                    config.validation_results_dir / f"validation_step_{global_step}.jsonl"
                )
                validation_summary = run_validation(
                    model=model,
                    input_path=config.validation_input_path,
                    packet_cache_dir=config.validation_packet_cache_dir,
                    max_samples=config.max_validation_samples,
                    max_receiver_input_length=config.max_receiver_input_length,
                    max_new_tokens=config.max_eval_new_tokens,
                    output_path=validation_predictions_path,
                    budget_mode=config.budget_mode,
                    budget_gate_target=config.budget_gate_target,
                    budget_packet_rms_target=config.budget_packet_rms_target,
                )
                validation_record = {
                    "experiment_name": config.experiment_name,
                    "run_name": output_dir.name,
                    "seed": config.seed,
                    "epoch": epoch,
                    "step": global_step,
                    "validation_exact_match": validation_summary["exact_match"],
                    "validation_f1": validation_summary["f1"],
                    "validation_count": validation_summary["count"],
                    "validation_avg_selected_token_count": validation_summary.get(
                        "avg_selected_token_count", 0.0
                    ),
                    "validation_avg_candidate_token_count": validation_summary.get(
                        "avg_candidate_token_count", 0.0
                    ),
                    "validation_avg_selected_candidate_ratio": validation_summary.get(
                        "avg_selected_candidate_ratio", 0.0
                    ),
                    "validation_avg_candidate_layer_count": validation_summary.get(
                        "avg_candidate_layer_count", 0.0
                    ),
                    "validation_avg_gate_value": validation_summary.get(
                        "avg_gate_value", 0.0
                    ),
                    "validation_avg_gate_activation_ratio": validation_summary.get(
                        "avg_gate_activation_ratio", 0.0
                    ),
                    "validation_avg_packet_norm": validation_summary.get(
                        "avg_packet_norm", 0.0
                    ),
                    "validation_avg_packet_slot_count": validation_summary.get(
                        "avg_packet_slot_count", 0.0
                    ),
                    "validation_budget_proxy_loss": validation_summary.get(
                        "budget_proxy_loss", 0.0
                    ),
                    "validation_budget_gate_penalty": validation_summary.get(
                        "budget_gate_penalty", 0.0
                    ),
                    "validation_budget_packet_rms_penalty": validation_summary.get(
                        "budget_packet_rms_penalty", 0.0
                    ),
                    "output_path": validation_summary["output_path"],
                }
                append_jsonl(validation_log_path, validation_record)
                print(f"[train_cpmb] validation: {json.dumps(validation_record, ensure_ascii=False)}")

                if validation_summary["f1"] >= best_validation_f1:
                    best_validation_f1 = float(validation_summary["f1"])
                    best_validation_exact_match = float(validation_summary["exact_match"])
                    save_checkpoint(
                        model=model,
                        optimizer=optimizer,
                        output_path=output_dir / "checkpoint_best.pt",
                        step=global_step,
                        epoch=epoch,
                        save_optimizer_state=config.save_optimizer_state,
                        best_validation_exact_match=best_validation_exact_match,
                        best_validation_f1=best_validation_f1,
                        training_objective_config=training_objective_config,
                        last_train_metrics=last_train_metrics,
                    )
                    print("[train_cpmb] best checkpoint updated: checkpoint_best.pt")

            if config.max_steps is not None and global_step >= config.max_steps:
                stop_training = True
                break

        if stop_training:
            break

    save_checkpoint(
        model=model,
        optimizer=optimizer,
        output_path=output_dir / "checkpoint_last.pt",
        step=global_step,
        epoch=last_epoch,
        save_optimizer_state=config.save_optimizer_state,
        best_validation_exact_match=best_validation_exact_match,
        best_validation_f1=best_validation_f1,
        training_objective_config=training_objective_config,
        last_train_metrics=last_train_metrics,
    )
    save_checkpoint(
        model=model,
        optimizer=optimizer,
        output_path=output_dir / "checkpoint_final.pt",
        step=global_step,
        epoch=last_epoch,
        save_optimizer_state=config.save_optimizer_state,
        best_validation_exact_match=best_validation_exact_match,
        best_validation_f1=best_validation_f1,
        training_objective_config=training_objective_config,
        last_train_metrics=last_train_metrics,
    )
    print(f"[train_cpmb] final checkpoint saved: {output_dir / 'checkpoint_final.pt'}")


if __name__ == "__main__":
    main()
