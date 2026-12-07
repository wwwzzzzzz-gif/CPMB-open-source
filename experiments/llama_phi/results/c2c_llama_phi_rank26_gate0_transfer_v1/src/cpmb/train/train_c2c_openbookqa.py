from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader

try:
    from cpmb.data.input_builders import build_openbookqa_text_comm_prompt
    from cpmb.data.train_dataset import CPMBTrainDataset, cpmb_collate_fn
    from cpmb.eval.mcqa_scoring import compute_causal_lm_option_logprobs
    from cpmb.models.c2c_factprefix_model import C2CFactPrefixModel, C2CLossOutput, parse_layer_indices
    from cpmb.train.mcqa_objectives import OPTION_LABELS
except ImportError:
    sys.path.append(str(Path(__file__).resolve().parents[2]))
    from cpmb.data.input_builders import build_openbookqa_text_comm_prompt
    from cpmb.data.train_dataset import CPMBTrainDataset, cpmb_collate_fn
    from cpmb.eval.mcqa_scoring import compute_causal_lm_option_logprobs
    from cpmb.models.c2c_factprefix_model import C2CFactPrefixModel, C2CLossOutput, parse_layer_indices
    from cpmb.train.mcqa_objectives import OPTION_LABELS


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser("Train OpenBookQA C2C-FactPrefix-Slice-L4.")
    parser.add_argument("--train_input_path", type=Path, required=True)
    parser.add_argument("--validation_input_path", type=Path, required=True)
    parser.add_argument("--experiment_name", type=str, default="")
    parser.add_argument("--dataset", type=str, default="openbookqa")
    parser.add_argument("--config", type=str, default="")
    parser.add_argument("--scoring_mode", choices=("option_logprob",), default="option_logprob")
    parser.add_argument("--sender_model_name_or_path", type=str, required=True)
    parser.add_argument("--receiver_model_name_or_path", type=str, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sender_layer_indices", type=str, default="16,20,24,28")
    parser.add_argument("--receiver_layer_indices", type=str, default="16,20,24,28")
    parser.add_argument("--mode", type=str, default="factprefix_slice")
    parser.add_argument("--fuser", type=str, default="project_fuse_gate")
    parser.add_argument("--fuser_rank", "--c2c_fuser_rank", dest="fuser_rank", type=int, default=-1)
    parser.add_argument(
        "--c2c_total_kv_pairs",
        "--total_kv_pairs",
        dest="c2c_total_kv_pairs",
        type=int,
        default=-1,
    )
    parser.add_argument("--c2c_target_comm_bytes_bf16", type=int, default=-1)
    parser.add_argument("--c2c_comm_ratio_to_cpmb", type=float, default=-1.0)
    parser.add_argument("--cpmb_slots", type=int, default=64)
    parser.add_argument("--cpmb_latent_dim", type=int, default=256)
    parser.add_argument(
        "--c2c_token_selection_strategy",
        "--token_selection_strategy",
        dest="c2c_token_selection_strategy",
        choices=("uniform_stride", "first"),
        default="uniform_stride",
    )
    parser.add_argument("--rope_align", type=int, choices=(0, 1), default=0)
    parser.add_argument("--sender_sees_receiver_text", type=int, choices=(0, 1), default=1)
    parser.add_argument("--disable_fusion", type=int, choices=(0, 1), default=0)
    parser.add_argument("--force_gate", type=float, default=None)
    parser.add_argument("--max_seq_len", type=int, default=512)
    parser.add_argument("--max_train_samples", type=int, default=None)
    parser.add_argument("--max_validation_samples", type=int, default=None)
    parser.add_argument("--max_steps", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.03)
    parser.add_argument("--bf16", type=int, choices=(0, 1), default=1)
    parser.add_argument(
        "--teacher_mode",
        choices=("gold_ce", "receiver_text_option_kd"),
        default="gold_ce",
    )
    parser.add_argument("--teacher_temperature", type=float, default=1.0)
    parser.add_argument("--kd_weight", type=float, default=1.0)
    parser.add_argument("--ce_weight", type=float, default=0.0)
    parser.add_argument("--validate_every_steps", type=int, default=0)
    parser.add_argument("--checkpoint_every_steps", type=int, default=0)
    parser.add_argument("--log_every_steps", type=int, default=1)
    return parser


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def build_param_count_payload(model: C2CFactPrefixModel) -> dict[str, Any]:
    summary = model.get_parameter_summary()
    trainable_params = int(summary.c2c_trainable_parameters)
    total_params = int(
        summary.sender_frozen_parameters
        + summary.receiver_frozen_parameters
        + summary.c2c_trainable_parameters
    )
    return {
        "total_params": total_params,
        "trainable_params": trainable_params,
        "trainable_params_million": trainable_params / 1_000_000.0,
        "fuser": model.c2c_fuser.fuser_type,
        "fuser_rank": model.fuser_rank,
        **model.get_budget_config(),
        "parameter_summary": summary.__dict__,
    }


def gold_indices_for_samples(samples: list[Any], *, device: torch.device | str) -> torch.Tensor:
    gold_indices = []
    for sample in samples:
        answer = sample.answer.strip().upper()
        if answer not in OPTION_LABELS:
            raise ValueError(f"Unsupported OpenBookQA answer label: {sample.answer!r}")
        gold_indices.append(OPTION_LABELS.index(answer))
    return torch.tensor(gold_indices, device=device, dtype=torch.long)


def accuracy_against_gold(option_scores: torch.Tensor, samples: list[Any]) -> float:
    predictions = torch.argmax(option_scores, dim=-1).detach().cpu().tolist()
    if not predictions:
        return 0.0
    correct = 0
    for sample, pred_index in zip(samples, predictions):
        pred = OPTION_LABELS[int(pred_index)]
        gold = sample.answer.strip().upper()
        correct += int(pred == gold)
    return correct / len(predictions)


@torch.no_grad()
def compute_receiver_text_teacher_scores(
    model: C2CFactPrefixModel,
    samples: list[Any],
    *,
    max_input_length: int,
) -> torch.Tensor:
    prompts = [build_openbookqa_text_comm_prompt(sample) for sample in samples]
    return compute_causal_lm_option_logprobs(
        model=model.loaded_receiver_model.model,
        tokenizer=model.loaded_receiver_model.tokenizer,
        device=model.loaded_receiver_model.device,
        prompts=prompts,
        max_input_length=max_input_length,
        option_labels=OPTION_LABELS,
    )


def compute_receiver_text_option_kd_loss(
    model: C2CFactPrefixModel,
    samples: list[Any],
    *,
    temperature: float,
    kd_weight: float,
    ce_weight: float,
    max_input_length: int,
) -> C2CLossOutput:
    if temperature <= 0:
        raise ValueError("--teacher_temperature must be > 0.")
    if kd_weight < 0:
        raise ValueError("--kd_weight must be >= 0.")
    if ce_weight < 0:
        raise ValueError("--ce_weight must be >= 0.")

    model.loaded_sender_model.model.eval()
    model.loaded_receiver_model.model.eval()
    teacher_option_scores = compute_receiver_text_teacher_scores(
        model,
        samples,
        max_input_length=max_input_length,
    )
    student_output = model.compute_option_scores(samples)
    teacher_probs = F.softmax(teacher_option_scores / temperature, dim=-1)
    student_log_probs = F.log_softmax(student_output.option_scores / temperature, dim=-1)
    loss_kd = F.kl_div(student_log_probs, teacher_probs, reduction="batchmean") * (
        temperature * temperature
    )
    loss_ce = student_output.option_scores.new_zeros(())
    if ce_weight > 0:
        gold_tensor = gold_indices_for_samples(
            samples,
            device=student_output.option_scores.device,
        )
        loss_ce = F.cross_entropy(student_output.option_scores, gold_tensor)
    loss = kd_weight * loss_kd + ce_weight * loss_ce
    teacher_entropy = -(teacher_probs * torch.clamp(teacher_probs, min=1e-12).log()).sum(dim=-1).mean()
    teacher_max_prob = teacher_probs.max(dim=-1).values.mean()
    metrics = dict(student_output.metrics)
    metrics.update(
        {
            "loss": float(loss.detach().cpu().item()),
            "loss_kd": float(loss_kd.detach().cpu().item()),
            "loss_ce": float(loss_ce.detach().cpu().item()),
            "teacher_acc_against_gold": accuracy_against_gold(teacher_option_scores, samples),
            "student_acc_against_gold": accuracy_against_gold(student_output.option_scores, samples),
            "teacher_entropy": float(teacher_entropy.detach().cpu().item()),
            "teacher_max_prob": float(teacher_max_prob.detach().cpu().item()),
        }
    )
    return C2CLossOutput(
        loss=loss,
        option_scores=student_output.option_scores,
        metrics=metrics,
    )


@torch.no_grad()
def evaluate_accuracy(
    model: C2CFactPrefixModel,
    dataset: CPMBTrainDataset,
    *,
    batch_size: int,
) -> dict[str, Any]:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=cpmb_collate_fn)
    total = 0
    correct = 0
    invalid = 0
    for batch in loader:
        output = model.compute_option_scores(batch.samples)
        predictions = torch.argmax(output.option_scores, dim=-1).detach().cpu().tolist()
        for sample, pred_index in zip(batch.samples, predictions):
            pred = OPTION_LABELS[int(pred_index)]
            gold = sample.answer.strip().upper()
            total += 1
            correct += int(pred == gold)
            invalid += int(pred not in OPTION_LABELS)
    return {
        "total": total,
        "correct": correct,
        "accuracy": correct / total if total else 0.0,
        "invalid": invalid,
    }


def print_startup(args: argparse.Namespace, train_count: int, validation_count: int, model: C2CFactPrefixModel) -> None:
    summary = model.get_parameter_summary()
    print(f"[c2c_train] dataset train_path={args.train_input_path}")
    print(f"[c2c_train] dataset validation_path={args.validation_input_path}")
    print(f"[c2c_train] num_train={train_count} num_validation={validation_count}")
    print(f"[c2c_train] sender_model={args.sender_model_name_or_path}")
    print(f"[c2c_train] receiver_model={args.receiver_model_name_or_path}")
    print(f"[c2c_train] c2c_sender_layers={model.sender_layer_indices}")
    print(f"[c2c_train] c2c_receiver_layers={model.receiver_layer_indices}")
    print(
        f"[c2c_train] c2c_mode={args.mode} fuser={args.fuser} "
        f"fuser_type={model.c2c_fuser.fuser_type} fuser_rank={model.fuser_rank} "
        f"rope_align={args.rope_align}"
    )
    print(f"[c2c_train] max_seq_len={args.max_seq_len}")
    print(f"[c2c_train] lr={args.learning_rate} weight_decay={args.weight_decay} warmup_ratio={args.warmup_ratio}")
    print(
        "[c2c_train] "
        f"teacher_mode={args.teacher_mode} teacher_temperature={args.teacher_temperature} "
        f"kd_weight={args.kd_weight} ce_weight={args.ce_weight}"
    )
    print(f"[c2c_train] sender_frozen_params={summary.sender_frozen_parameters}")
    print(f"[c2c_train] receiver_frozen_params={summary.receiver_frozen_parameters}")
    print(f"[c2c_train] c2c_trainable_params={summary.c2c_trainable_parameters}")
    param_count = build_param_count_payload(model)
    budget_config = model.get_budget_config()
    sender_layers = ",".join(str(layer) for layer in model.sender_layer_indices)
    receiver_layers = ",".join(str(layer) for layer in model.receiver_layer_indices)
    target_comm_bytes = budget_config["c2c_target_comm_bytes_bf16"]
    print(f"[c2c_budget] total_kv_pairs={budget_config['c2c_total_kv_pairs']}")
    print(f"[c2c_budget] cpmb_slots={budget_config['cpmb_slots']}")
    print(f"[c2c_budget] cpmb_latent_dim={budget_config['cpmb_latent_dim']}")
    print(f"[c2c_budget] comm_ratio_to_cpmb={budget_config['c2c_comm_ratio_to_cpmb']:g}")
    print(f"[c2c_budget] target_comm_bytes_bf16={target_comm_bytes}")
    print(
        "[c2c_budget] "
        f"actual_estimated_comm_bytes_bf16={budget_config['actual_estimated_comm_bytes_bf16']}"
    )
    print(f"[c2c_budget] receiver_layers={receiver_layers}")
    print(f"[c2c_budget] sender_layers={sender_layers}")
    print(f"[c2c_budget] layer_map={model.layer_map}")
    print(
        "[c2c_budget] "
        f"token_selection_strategy={budget_config['c2c_token_selection_strategy']}"
    )
    print(f"[c2c_budget] per_layer_budget={budget_config['per_layer_budget']}")
    print(
        "[c2c_budget] "
        f"per_layer_selected_count={budget_config['per_layer_selected_count']}"
    )
    print(f"[c2c_budget] per_layer_stream_budget={budget_config['per_layer_stream_budget']}")
    print(
        "[c2c_budget] "
        f"estimated_comm_bytes_bf16={budget_config['max_estimated_comm_bytes_bf16']}"
    )
    print(f"[param_count] total_params={param_count['total_params']}")
    print(f"[param_count] trainable_params={param_count['trainable_params']}")
    print(
        "[param_count] "
        f"trainable_params_million={param_count['trainable_params_million']:.6f}"
    )


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.mode != "factprefix_slice":
        raise ValueError("--mode must be factprefix_slice for this baseline.")
    if args.fuser != "project_fuse_gate":
        raise ValueError("--fuser must be project_fuse_gate for this baseline.")
    if args.teacher_temperature <= 0:
        raise ValueError("--teacher_temperature must be > 0.")
    if args.kd_weight < 0:
        raise ValueError("--kd_weight must be >= 0.")
    if args.ce_weight < 0:
        raise ValueError("--ce_weight must be >= 0.")
    if args.c2c_total_kv_pairs == 0:
        raise ValueError("--c2c_total_kv_pairs must be positive or -1 for unlimited.")
    if args.c2c_target_comm_bytes_bf16 == 0:
        raise ValueError("--c2c_target_comm_bytes_bf16 must be positive or -1 for disabled.")
    if args.c2c_comm_ratio_to_cpmb == 0:
        raise ValueError("--c2c_comm_ratio_to_cpmb must be positive or -1 for disabled.")
    set_global_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train_dataset = CPMBTrainDataset(args.train_input_path, max_samples=args.max_train_samples)
    validation_dataset = CPMBTrainDataset(args.validation_input_path, max_samples=args.max_validation_samples)
    model = C2CFactPrefixModel(
        sender_model_name_or_path=args.sender_model_name_or_path,
        receiver_model_name_or_path=args.receiver_model_name_or_path,
        device=args.device,
        sender_layer_indices=parse_layer_indices(args.sender_layer_indices),
        receiver_layer_indices=parse_layer_indices(args.receiver_layer_indices),
        max_seq_len=args.max_seq_len,
        disable_fusion=bool(args.disable_fusion),
        force_gate=args.force_gate,
        rope_align=bool(args.rope_align),
        sender_sees_receiver_text=bool(args.sender_sees_receiver_text),
        fuser_rank=args.fuser_rank,
        c2c_total_kv_pairs=args.c2c_total_kv_pairs,
        c2c_target_comm_bytes_bf16=args.c2c_target_comm_bytes_bf16,
        c2c_comm_ratio_to_cpmb=args.c2c_comm_ratio_to_cpmb,
        cpmb_slots=args.cpmb_slots,
        cpmb_latent_dim=args.cpmb_latent_dim,
        c2c_token_selection_strategy=args.c2c_token_selection_strategy,
        torch_dtype_name="bf16" if args.bf16 else "fp16",
    )
    print_startup(args, len(train_dataset), len(validation_dataset), model)
    model.write_config_json(args.output_dir / "c2c_config.json")
    param_count = build_param_count_payload(model)
    write_json(args.output_dir / "param_count.json", param_count)
    train_checkpoint_state = {
        "teacher_mode": args.teacher_mode,
        "teacher_temperature": args.teacher_temperature,
        "kd_weight": args.kd_weight,
        "ce_weight": args.ce_weight,
        "param_count": param_count,
    }

    optimizer = AdamW(
        model.trainable_parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=cpmb_collate_fn,
    )
    estimated_steps = max(
        1,
        math.ceil(len(train_loader) / max(args.gradient_accumulation_steps, 1)) * max(args.epochs, 1),
    )
    total_steps = int(args.max_steps) if args.max_steps is not None else estimated_steps
    warmup_steps = int(total_steps * args.warmup_ratio)

    def lr_lambda(step: int) -> float:
        if warmup_steps <= 0:
            return 1.0
        return min(1.0, float(step + 1) / float(warmup_steps))

    scheduler = LambdaLR(optimizer, lr_lambda=lr_lambda)
    metrics_path = args.output_dir / "train_metrics.jsonl"
    if metrics_path.exists():
        metrics_path.unlink()

    global_step = 0
    pending_micro_steps = 0
    optimizer.zero_grad(set_to_none=True)
    stop_training = False
    last_output_metrics: dict[str, Any] = {}
    for epoch in range(1, args.epochs + 1):
        for micro_step, batch in enumerate(train_loader, start=1):
            if args.teacher_mode == "gold_ce":
                model.train()
                output = model.forward_option_ce(batch.samples)
            else:
                model.c2c_fuser.train()
                output = compute_receiver_text_option_kd_loss(
                    model,
                    batch.samples,
                    temperature=args.teacher_temperature,
                    kd_weight=args.kd_weight,
                    ce_weight=args.ce_weight,
                    max_input_length=args.max_seq_len,
                )
            last_output_metrics = dict(output.metrics)
            loss = output.loss / max(args.gradient_accumulation_steps, 1)
            loss.backward()
            pending_micro_steps += 1
            if micro_step % args.gradient_accumulation_steps == 0:
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                pending_micro_steps = 0
                global_step += 1

                record = {
                    "step": global_step,
                    "epoch": epoch,
                    "loss": float(output.loss.detach().cpu().item()),
                    "alignment_coverage": output.metrics.get("alignment_coverage_mean", 0.0),
                    "gate_by_layer": output.metrics.get("gate_by_layer", {}),
                    "teacher_mode": args.teacher_mode,
                    "teacher_temperature": args.teacher_temperature,
                    "kd_weight": args.kd_weight,
                    "ce_weight": args.ce_weight,
                    "c2c_total_kv_pairs": model.c2c_total_kv_pairs,
                    "c2c_target_comm_bytes_bf16": model.c2c_target_comm_bytes_bf16,
                    "cpmb_slots": model.cpmb_slots,
                    "cpmb_latent_dim": model.cpmb_latent_dim,
                    "c2c_comm_ratio_to_cpmb": model.c2c_comm_ratio_to_cpmb,
                    "c2c_token_selection_strategy": model.c2c_token_selection_strategy,
                    "token_selection_strategy": model.c2c_token_selection_strategy,
                    "actual_estimated_comm_bytes_bf16": model.get_budget_config().get(
                        "actual_estimated_comm_bytes_bf16"
                    ),
                }
                if args.teacher_mode == "receiver_text_option_kd":
                    record.update(
                        {
                            "loss_kd": output.metrics.get("loss_kd", 0.0),
                            "loss_ce": output.metrics.get("loss_ce", 0.0),
                            "teacher_acc_against_gold": output.metrics.get(
                                "teacher_acc_against_gold", 0.0
                            ),
                            "student_acc_against_gold": output.metrics.get(
                                "student_acc_against_gold", 0.0
                            ),
                            "teacher_entropy": output.metrics.get("teacher_entropy", 0.0),
                            "teacher_max_prob": output.metrics.get("teacher_max_prob", 0.0),
                            "per_layer_budget": output.metrics.get("per_layer_budget", {}),
                            "per_layer_selected_count": output.metrics.get(
                                "per_layer_selected_count", {}
                            ),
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
                        }
                    )
                append_jsonl(metrics_path, record)
                if global_step % args.log_every_steps == 0:
                    if args.teacher_mode == "receiver_text_option_kd":
                        print(
                            "[c2c_train] "
                            f"step={global_step} epoch={epoch} teacher_mode={args.teacher_mode} "
                            f"loss={record['loss']:.6f} loss_kd={record['loss_kd']:.6f} "
                            f"ce_weight={args.ce_weight:.6f} kd_weight={args.kd_weight:.6f} "
                            f"teacher_acc_against_gold={record['teacher_acc_against_gold']:.4f} "
                            f"student_acc_against_gold={record['student_acc_against_gold']:.4f} "
                            f"teacher_entropy={record['teacher_entropy']:.4f} "
                            f"teacher_max_prob={record['teacher_max_prob']:.4f} "
                            f"total_selected_kv_pairs={record['total_selected_kv_pairs']:.2f} "
                            f"estimated_comm_bytes_bf16={record['estimated_comm_bytes_bf16']:.0f} "
                            f"alignment_coverage={record['alignment_coverage']:.4f} "
                            f"gate_by_layer={record['gate_by_layer']}"
                        )
                    else:
                        print(
                            "[c2c_train] "
                            f"step={global_step} epoch={epoch} loss={record['loss']:.6f} "
                            f"alignment_coverage={record['alignment_coverage']:.4f} "
                            f"gate_by_layer={record['gate_by_layer']}"
                        )

                if args.validate_every_steps > 0 and global_step % args.validate_every_steps == 0:
                    model.eval()
                    validation = evaluate_accuracy(
                        model,
                        validation_dataset,
                        batch_size=args.batch_size,
                    )
                    print(
                        "[c2c_train] "
                        f"validation step={global_step} accuracy={validation['accuracy']:.6f} "
                        f"correct={validation['correct']} total={validation['total']} "
                        f"invalid={validation['invalid']}"
                    )
                    append_jsonl(
                        metrics_path,
                        {"step": global_step, "epoch": epoch, "validation": validation},
                    )

                if args.checkpoint_every_steps > 0 and global_step % args.checkpoint_every_steps == 0:
                    model.save_trainable_checkpoint(
                        args.output_dir / f"checkpoint_step_{global_step}.pt",
                        optimizer=optimizer,
                        step=global_step,
                        epoch=epoch,
                        extra_state=train_checkpoint_state,
                    )

                if args.max_steps is not None and global_step >= args.max_steps:
                    stop_training = True
                    break
        if stop_training:
            break

    if pending_micro_steps > 0:
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        global_step += 1
    model.save_trainable_checkpoint(
        args.output_dir / "checkpoint_final.pt",
        optimizer=optimizer,
        step=global_step,
        epoch=epoch,
        extra_state=train_checkpoint_state,
    )
    write_json(
        args.output_dir / "train_summary.json",
        {
            "experiment_name": args.experiment_name or args.output_dir.name,
            "dataset": (train_dataset.samples[0].dataset or args.dataset) if train_dataset.samples else args.dataset,
            "config": (train_dataset.samples[0].config or args.config) if train_dataset.samples else args.config,
            "method": "c2c_factprefix_slice_l4",
            "mode": "c2c",
            "scoring_mode": args.scoring_mode,
            "packet_ablation_mode": "normal",
            "steps": global_step,
            "checkpoint_step": global_step,
            "epochs": args.epochs,
            "teacher_mode": args.teacher_mode,
            "teacher_temperature": args.teacher_temperature,
            "kd_weight": args.kd_weight,
            "ce_weight": args.ce_weight,
            "fuser": model.c2c_fuser.fuser_type,
            "fuser_rank": model.fuser_rank,
            **model.get_budget_config(),
            "output_dir": str(args.output_dir),
            "train_samples": len(train_dataset),
            "validation_samples": len(validation_dataset),
            "sender_layers": model.sender_layer_indices,
            "receiver_layers": model.receiver_layer_indices,
            "sender_sees_receiver_text": model.sender_sees_receiver_text,
            "layer_map": model.layer_map,
            "max_seq_len": args.max_seq_len,
            "checkpoint": str(args.output_dir / "checkpoint_final.pt"),
            "final_checkpoint_path": str(args.output_dir / "checkpoint_final.pt"),
            "parameter_summary": model.get_parameter_summary().__dict__,
            "param_count": param_count,
            "last_communication_metrics": {
                "per_layer_budget": last_output_metrics.get("per_layer_budget", {}),
                "per_layer_selected_count": last_output_metrics.get(
                    "per_layer_selected_count", {}
                ),
                "per_layer_available_count": last_output_metrics.get(
                    "per_layer_available_count", {}
                ),
                "total_selected_kv_pairs": last_output_metrics.get(
                    "total_selected_kv_pairs", 0.0
                ),
                "total_selected_vectors": last_output_metrics.get(
                    "total_selected_vectors", 0.0
                ),
                "estimated_comm_bytes_bf16": last_output_metrics.get(
                    "estimated_comm_bytes_bf16", 0.0
                ),
                "actual_estimated_comm_bytes_bf16": last_output_metrics.get(
                    "actual_estimated_comm_bytes_bf16", 0.0
                ),
            },
        },
    )
    print(f"[c2c_train] saved checkpoint={args.output_dir / 'checkpoint_final.pt'}")


if __name__ == "__main__":
    main()
