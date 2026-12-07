from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from pathlib import Path
from typing import Any

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader

try:
    from cpmb.data.c2c_question_kv_cache import C2CQuestionKVCacheReader
    from cpmb.data.sample_formats import QASample
    from cpmb.data.train_dataset import CPMBTrainDataset, TrainBatch, cpmb_collate_fn
    from cpmb.eval.longqa_cleaning import (
        clean_prediction,
        extract_gold_answers,
        score_against_answers,
    )
    from cpmb.models.c2c_qasper_model import (
        QasperC2CModel,
        RECEIVER_CONTEXT_MODES,
        normalize_receiver_context_mode,
        parse_layer_indices,
    )
except ImportError:
    sys.path.append(str(Path(__file__).resolve().parents[2]))
    from cpmb.data.c2c_question_kv_cache import C2CQuestionKVCacheReader
    from cpmb.data.sample_formats import QASample
    from cpmb.data.train_dataset import CPMBTrainDataset, TrainBatch, cpmb_collate_fn
    from cpmb.eval.longqa_cleaning import (
        clean_prediction,
        extract_gold_answers,
        score_against_answers,
    )
    from cpmb.models.c2c_qasper_model import (
        QasperC2CModel,
        RECEIVER_CONTEXT_MODES,
        normalize_receiver_context_mode,
        parse_layer_indices,
    )


DEFAULT_SENDER_MODEL_NAME = "meta-llama/Llama-3.1-8B-Instruct"
DEFAULT_RECEIVER_MODEL_NAME = "mistralai/Mistral-7B-Instruct-v0.3"


def samples_from_batch(batch: TrainBatch) -> list[QASample]:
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


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser("Train Qasper C2C fuser.")
    parser.add_argument("--train_input_path", type=Path, required=True)
    parser.add_argument("--validation_input_path", type=Path, default=None)
    parser.add_argument("--sender_model_name_or_path", type=str, default=DEFAULT_SENDER_MODEL_NAME)
    parser.add_argument("--receiver_model_name_or_path", type=str, default=DEFAULT_RECEIVER_MODEL_NAME)
    parser.add_argument("--output_dir", type=Path, required=True)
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
    parser.add_argument("--gate_init", type=float, default=-3.0)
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
    parser.add_argument("--max_sender_input_length", type=int, default=16384)
    parser.add_argument("--max_receiver_input_length", type=int, default=16384)
    parser.add_argument(
        "--receiver_context_mode",
        choices=RECEIVER_CONTEXT_MODES,
        default=os.environ.get("C2C_RECEIVER_CONTEXT_MODE", "full_context"),
    )
    parser.add_argument("--sender_kv_cache_dir", type=Path, default=None)
    parser.add_argument("--sender_kv_cache_split", type=str, default="train")
    parser.add_argument("--validation_sender_kv_cache_dir", type=Path, default=None)
    parser.add_argument("--max_validation_samples", type=int, default=200)
    parser.add_argument("--max_eval_new_tokens", type=int, default=32)
    parser.add_argument("--validate_every_steps", type=int, default=0)
    parser.add_argument("--validate_fusion_control", type=int, choices=(0, 1), default=1)
    parser.add_argument("--require_positive_fusion_delta", type=int, choices=(0, 1), default=0)
    parser.add_argument("--normalize_kv", type=int, choices=(0, 1), default=1)
    parser.add_argument("--max_train_samples", type=int, default=None)
    parser.add_argument("--max_steps", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.1)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--bf16", type=int, choices=(0, 1), default=1)
    parser.add_argument("--log_every_steps", type=int, default=10)
    parser.add_argument("--checkpoint_every_steps", type=int, default=0)
    return parser


def load_references(input_path: Path) -> dict[str, list[str]]:
    references: dict[str, list[str]] = {}
    with input_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            sample_id = str(record.get("id") or record.get("sample_id") or "").strip()
            if sample_id:
                references[sample_id] = extract_gold_answers(record)
    return references


def rescale_partial_gradients(
    parameters: list[torch.nn.Parameter],
    *,
    pending_micro_steps: int,
    gradient_accumulation_steps: int,
) -> None:
    if pending_micro_steps <= 0 or pending_micro_steps >= gradient_accumulation_steps:
        return
    scale = float(gradient_accumulation_steps) / float(pending_micro_steps)
    for parameter in parameters:
        if parameter.grad is not None:
            parameter.grad.mul_(scale)


@torch.no_grad()
def evaluate_validation(
    *,
    model: QasperC2CModel,
    dataset: CPMBTrainDataset,
    references: dict[str, list[str]],
    validation_cache: C2CQuestionKVCacheReader,
    max_new_tokens: int,
    output_path: Path,
    disable_fusion: bool,
) -> dict[str, Any]:
    previous_cache = model.sender_cache
    previous_cache_dir = model.sender_kv_cache_dir
    previous_cache_split = model.sender_cache_split
    previous_disable_fusion = model.disable_fusion
    fuser_was_training = model.c2c_fuser.training
    model.sender_cache = validation_cache
    model.sender_kv_cache_dir = str(validation_cache.cache_dir)
    model.sender_cache_split = "validation"
    model.disable_fusion = bool(disable_fusion)
    model.c2c_fuser.eval()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    exact_match_sum = 0.0
    f1_sum = 0.0
    invalid = 0
    try:
        with output_path.open("w", encoding="utf-8") as handle:
            for sample in dataset.samples:
                result = model.generate([sample], max_new_tokens=max_new_tokens)
                raw_prediction = result.predictions[0] if result.predictions else ""
                prediction = raw_prediction  # Fixed protocol: whole-output validation F1; no first-line cleaning.
                gold_answers = references.get(sample.id, [sample.answer])
                metrics = score_against_answers(prediction, gold_answers)
                exact_match_sum += float(metrics["em"])
                f1_sum += float(metrics["f1"])
                invalid += int(not raw_prediction.strip())
                handle.write(
                    json.dumps(
                        {
                            "id": sample.id,
                            "raw_prediction": raw_prediction,
                            "prediction": prediction,
                            "gold_answers": gold_answers,
                            "em": metrics["em"],
                            "f1": metrics["f1"],
                            "disable_fusion": bool(disable_fusion),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
    finally:
        model.sender_cache = previous_cache
        model.sender_kv_cache_dir = previous_cache_dir
        model.sender_cache_split = previous_cache_split
        model.disable_fusion = previous_disable_fusion
        if fuser_was_training:
            model.c2c_fuser.train()
    total = len(dataset.samples)
    return {
        "count": total,
        "invalid": invalid,
        "exact_match": exact_match_sum / total if total else 0.0,
        "f1": f1_sum / total if total else 0.0,
        "disable_fusion": bool(disable_fusion),
        "output_path": str(output_path),
    }


def main() -> None:
    args = build_arg_parser().parse_args()
    args.receiver_context_mode = normalize_receiver_context_mode(args.receiver_context_mode)
    if args.sender_kv_cache_dir is None and os.environ.get("C2C_SENDER_KV_CACHE_DIR"):
        args.sender_kv_cache_dir = Path(os.environ["C2C_SENDER_KV_CACHE_DIR"])
    set_global_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_dataset = CPMBTrainDataset(
        args.train_input_path,
        max_samples=args.max_train_samples,
    )
    loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=cpmb_collate_fn,
    )
    model = QasperC2CModel(
        sender_model_name_or_path=args.sender_model_name_or_path,
        receiver_model_name_or_path=args.receiver_model_name_or_path,
        device=args.device,
        sender_layer_indices=parse_layer_indices(args.sender_layer_indices),
        receiver_layer_indices=parse_layer_indices(args.receiver_layer_indices),
        max_sender_input_length=args.max_sender_input_length,
        max_receiver_input_length=args.max_receiver_input_length,
        receiver_context_mode=args.receiver_context_mode,
        gate_init=args.gate_init,
        fuser_rank=args.fuser_rank,
        fuser_type=args.fuser_type,
        projector_hidden_dim=args.projector_hidden_dim,
        projector_intermediate_dim=args.projector_intermediate_dim,
        projector_dropout=args.projector_dropout,
        layer_mapping_strategy=args.layer_mapping_strategy,
        gate_initial_temperature=args.gate_initial_temperature,
        gate_final_temperature=args.gate_final_temperature,
        gate_anneal_steps=args.gate_anneal_steps,
        c2c_total_kv_pairs=args.c2c_total_kv_pairs,
        c2c_target_comm_bytes_bf16=args.c2c_target_comm_bytes_bf16,
        c2c_comm_ratio_to_cpmb=args.c2c_comm_ratio_to_cpmb,
        cpmb_slots=args.cpmb_slots,
        cpmb_latent_dim=args.cpmb_latent_dim,
        c2c_token_selection_strategy=args.c2c_token_selection_strategy,
        normalize_kv=bool(args.normalize_kv),
        sender_kv_cache_dir=args.sender_kv_cache_dir,
        sender_cache_split=args.sender_kv_cache_split if args.sender_kv_cache_dir else None,
        torch_dtype_name="bf16" if args.bf16 else "fp16",
    )
    gradient_checkpointing_enabled = os.environ.get("C2C_GRADIENT_CHECKPOINTING", "0") == "1"
    if gradient_checkpointing_enabled:
        model.enable_receiver_gradient_checkpointing()
        print("[train_c2c_qasper] receiver gradient checkpointing enabled")

    validation_dataset = None
    validation_references: dict[str, list[str]] = {}
    validation_cache = None
    if args.validation_input_path is not None:
        if args.validation_sender_kv_cache_dir is None:
            raise ValueError(
                "--validation_input_path requires --validation_sender_kv_cache_dir "
                "for cache-only C2C validation."
            )
        validation_dataset = CPMBTrainDataset(
            args.validation_input_path,
            max_samples=args.max_validation_samples,
        )
        validation_references = load_references(args.validation_input_path)
        validation_cache = C2CQuestionKVCacheReader(
            args.validation_sender_kv_cache_dir
        )
        validation_cache.validate_config(
            split="validation",
            sender_layers=model.sender_layer_indices,
            max_sender_input_length=model.max_sender_input_length,
        )

    trainable_parameters = model.trainable_parameters()
    optimizer = AdamW(
        trainable_parameters,
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    updates_per_epoch = math.ceil(
        len(loader) / max(args.gradient_accumulation_steps, 1)
    )
    planned_optimizer_steps = updates_per_epoch * args.epochs
    if args.max_steps is not None:
        planned_optimizer_steps = min(planned_optimizer_steps, args.max_steps)
    warmup_steps = int(planned_optimizer_steps * args.warmup_ratio)
    if args.warmup_ratio > 0 and warmup_steps == 0:
        warmup_steps = 1

    def lr_scale(current_step: int) -> float:
        if warmup_steps > 0 and current_step < warmup_steps:
            return float(current_step + 1) / float(warmup_steps)
        decay_steps = max(planned_optimizer_steps - warmup_steps, 1)
        remaining = max(planned_optimizer_steps - current_step, 0)
        return float(remaining) / float(decay_steps)

    scheduler = LambdaLR(optimizer, lr_lambda=lr_scale)
    model.c2c_fuser.train()
    if model.loaded_sender_model is not None:
        model.loaded_sender_model.model.eval()
    model.loaded_receiver_model.model.eval()

    config_path = args.output_dir / "config.json"
    model.write_config_json(config_path)
    step = 0
    pending_micro_steps = 0
    optimizer.zero_grad(set_to_none=True)
    log_path = args.output_dir / "train_log.jsonl"
    validation_log_path = args.output_dir / "validation_log.jsonl"
    for path in (log_path, validation_log_path):
        if path.exists():
            path.unlink()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    best_validation_f1 = -1.0
    best_validation_exact_match = 0.0
    best_validation_step = 0
    last_validation_step = -1
    last_epoch = -1
    stop_training = False
    last_output_metrics: dict[str, Any] = {}
    last_gradient_norm = 0.0

    def save_checkpoint(path: Path, epoch: int) -> None:
        model.save_trainable_checkpoint(
            path,
            optimizer=optimizer,
            step=step,
            epoch=epoch,
            extra_state={
                "best_validation_f1": best_validation_f1,
                "best_validation_exact_match": best_validation_exact_match,
                "best_validation_step": best_validation_step,
                "supervised_target_includes_eos": True,
                "receiver_prompt_version": "cpmb_answer_only_v1",
            },
        )

    def validate(epoch: int) -> None:
        nonlocal best_validation_f1
        nonlocal best_validation_exact_match
        nonlocal best_validation_step
        nonlocal last_validation_step
        if validation_dataset is None or validation_cache is None:
            return
        enabled = evaluate_validation(
            model=model,
            dataset=validation_dataset,
            references=validation_references,
            validation_cache=validation_cache,
            max_new_tokens=args.max_eval_new_tokens,
            output_path=(
                args.output_dir / "validation" / f"step_{step}_enabled.jsonl"
            ),
            disable_fusion=False,
        )
        disabled = None
        if bool(args.validate_fusion_control):
            disabled = evaluate_validation(
                model=model,
                dataset=validation_dataset,
                references=validation_references,
                validation_cache=validation_cache,
                max_new_tokens=args.max_eval_new_tokens,
                output_path=(
                    args.output_dir / "validation" / f"step_{step}_disabled.jsonl"
                ),
                disable_fusion=True,
            )
        fusion_f1_delta = (
            enabled["f1"] - disabled["f1"] if disabled is not None else None
        )
        eligible_for_best = (
            not bool(args.require_positive_fusion_delta)
            or fusion_f1_delta is None
            or fusion_f1_delta > 0.0
        )
        record = {
            "step": step,
            "epoch": epoch,
            "enabled": enabled,
            "disabled": disabled,
            "fusion_f1_delta": fusion_f1_delta,
            "eligible_for_best": eligible_for_best,
        }
        with validation_log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"[train_c2c_qasper] validation {json.dumps(record, ensure_ascii=False)}")
        last_validation_step = step
        if eligible_for_best and enabled["f1"] > best_validation_f1:
            best_validation_f1 = float(enabled["f1"])
            best_validation_exact_match = float(enabled["exact_match"])
            best_validation_step = int(step)
            save_checkpoint(args.output_dir / "checkpoint_best.pt", epoch)
            print("[train_c2c_qasper] best checkpoint updated: checkpoint_best.pt")

    def optimizer_update(epoch: int) -> None:
        nonlocal step
        nonlocal pending_micro_steps
        nonlocal last_gradient_norm
        if pending_micro_steps <= 0:
            return
        rescale_partial_gradients(
            trainable_parameters,
            pending_micro_steps=pending_micro_steps,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
        )
        grad_norm = torch.nn.utils.clip_grad_norm_(
            trainable_parameters,
            max_norm=args.max_grad_norm,
        )
        last_gradient_norm = float(grad_norm.detach().cpu().item())
        if not torch.isfinite(grad_norm):
            raise RuntimeError("C2C projector gradient norm is not finite.")
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        pending_micro_steps = 0
        step += 1
        model.c2c_fuser.update_temperature(step)
        if args.checkpoint_every_steps > 0 and step % args.checkpoint_every_steps == 0:
            save_checkpoint(args.output_dir / f"checkpoint_step_{step}.pt", epoch)
        if args.validate_every_steps > 0 and step % args.validate_every_steps == 0:
            validate(epoch)

    for epoch in range(args.epochs):
        last_epoch = epoch
        model.c2c_fuser.train()
        for batch in loader:
            samples = samples_from_batch(batch)
            output = model.forward_answer_ce(samples)
            last_output_metrics = dict(output.metrics)
            scaled_loss = output.loss / max(args.gradient_accumulation_steps, 1)
            scaled_loss.backward()
            pending_micro_steps += 1
            if pending_micro_steps >= args.gradient_accumulation_steps:
                optimizer_update(epoch)
                if step % args.log_every_steps == 0 or step == 1:
                    payload = {
                        "step": step,
                        "epoch": epoch,
                        "loss": float(output.loss.detach().cpu().item()),
                        "gradient_norm": last_gradient_norm,
                        "learning_rate": float(scheduler.get_last_lr()[0]),
                        **last_output_metrics,
                    }
                    with log_path.open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
                    print(
                        "[train_c2c_qasper] "
                        f"step={step} epoch={epoch} loss={payload['loss']:.6f}"
                    )
                if args.max_steps is not None and step >= args.max_steps:
                    stop_training = True
                    break

        if not stop_training and pending_micro_steps > 0:
            optimizer_update(epoch)
        if last_validation_step != step:
            validate(epoch)
        if stop_training:
            break

    final_path = args.output_dir / "checkpoint_final.pt"
    save_checkpoint(final_path, max(last_epoch, 0))
    truncation_summary = model.get_cumulative_truncation_summary()
    max_memory_allocated_mb = 0.0
    max_memory_reserved_mb = 0.0
    if torch.cuda.is_available():
        max_memory_allocated_mb = float(torch.cuda.max_memory_allocated() / (1024 * 1024))
        max_memory_reserved_mb = float(torch.cuda.max_memory_reserved() / (1024 * 1024))
    summary = {
        "dataset": "qasper",
        "mode": "c2c",
        "method": "qasper_c2c_v03" if args.fuser_type == "official_mlp" else "qasper_c2c_v02",
        "train_input_path": str(args.train_input_path),
        "validation_input_path": (
            str(args.validation_input_path) if args.validation_input_path else None
        ),
        "output_dir": str(args.output_dir),
        "checkpoint_path": str(final_path),
        "best_checkpoint_path": (
            str(args.output_dir / "checkpoint_best.pt")
            if best_validation_step > 0
            else None
        ),
        "best_validation_f1": best_validation_f1,
        "best_validation_exact_match": best_validation_exact_match,
        "best_validation_step": best_validation_step,
        "supervised_target_includes_eos": True,
        "receiver_prompt_version": "cpmb_answer_only_v1",
        **model.get_prompt_config_summary(),
        "step": step,
        "epochs": args.epochs,
        "max_train_samples": args.max_train_samples,
        "max_validation_samples": args.max_validation_samples,
        "require_positive_fusion_delta": bool(args.require_positive_fusion_delta),
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "max_grad_norm": args.max_grad_norm,
        "last_gradient_norm": last_gradient_norm,
        "warmup_ratio": args.warmup_ratio,
        "warmup_steps": warmup_steps,
        "planned_optimizer_steps": planned_optimizer_steps,
        "scheduler": "linear_warmup_decay",
        "gradient_checkpointing_enabled": bool(
            model.receiver_gradient_checkpointing_enabled
        ),
        "train_use_cache": bool(model.train_use_cache),
        "max_memory_allocated_mb": max_memory_allocated_mb,
        "max_memory_reserved_mb": max_memory_reserved_mb,
        **model.get_sender_cache_summary(),
        "num_truncated_train_examples": int(
            truncation_summary.get("num_truncated_examples", 0)
        ),
        "num_truncated_sender_examples": int(
            truncation_summary.get("num_truncated_sender_examples", 0)
        ),
        "num_truncated_receiver_examples": int(
            truncation_summary.get("num_truncated_receiver_examples", 0)
        ),
        "max_observed_receiver_length_before_truncation": int(
            truncation_summary.get("max_observed_receiver_length_before_truncation", 0)
        ),
        "max_observed_sender_length_before_truncation": int(
            truncation_summary.get("max_observed_sender_length_before_truncation", 0)
        ),
        "truncation_strategy": truncation_summary.get(
            "truncation_strategy",
            "preserve_question_answer_truncate_context_prefix",
        ),
        "parameter_summary": model.get_parameter_summary().__dict__,
        "c2c_config": {
            **model.get_budget_config(),
            **model.get_prompt_config_summary(),
        },
    }
    write_json(args.output_dir / "train_summary.json", summary)
    print(f"[train_c2c_qasper] saved {final_path}")
    if bool(args.require_positive_fusion_delta) and best_validation_step <= 0:
        raise RuntimeError(
            "No C2C checkpoint improved over the matched no-fusion validation "
            "control. Refusing to publish this run as a learned communication result."
        )


if __name__ == "__main__":
    main()
