from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

try:
    from cpmb.data.input_builders import build_cpmb_receiver_prompt, build_text_comm_prompt
    from cpmb.data.sample_formats import QASample
    from cpmb.data.train_dataset import TrainBatch
    from cpmb.eval.eval_cpmb import (
        build_packet_shuffle_source_indices,
        parse_layer_indices,
        perturb_packet_output,
    )
    from cpmb.eval.longqa_cleaning import (
        add_metric_sums,
        empty_metric_sums,
        score_cleaners,
        summarize_metric_sums,
    )
    from cpmb.eval.model_wrappers import (
        generate_text,
        get_token_length,
        load_causal_lm,
        resolve_device,
    )
    from cpmb.models.cpmb_model import CPMBModel
    from cpmb.utils.prompt_budgeting import fit_prompt_with_variable_text_to_budget
except ImportError:
    sys.path.append(str(Path(__file__).resolve().parents[2]))
    from cpmb.data.input_builders import build_cpmb_receiver_prompt, build_text_comm_prompt
    from cpmb.data.sample_formats import QASample
    from cpmb.data.train_dataset import TrainBatch
    from cpmb.eval.eval_cpmb import (
        build_packet_shuffle_source_indices,
        parse_layer_indices,
        perturb_packet_output,
    )
    from cpmb.eval.longqa_cleaning import (
        add_metric_sums,
        empty_metric_sums,
        score_cleaners,
        summarize_metric_sums,
    )
    from cpmb.eval.model_wrappers import (
        generate_text,
        get_token_length,
        load_causal_lm,
        resolve_device,
    )
    from cpmb.models.cpmb_model import CPMBModel
    from cpmb.utils.prompt_budgeting import fit_prompt_with_variable_text_to_budget


DEFAULT_SENDER_MODEL_NAME = "meta-llama/Llama-3.1-8B-Instruct"
DEFAULT_RECEIVER_MODEL_NAME = "REPLACE_WITH_RECEIVER_MODEL_NAME"
DEFAULT_SENDER_LAYER_INDICES = "18,22,26,30"
DEFAULT_RECEIVER_INJECT_LAYER_INDICES = "8,12,16,20"
SUPPORTED_MODES = (
    "no_comm",
    "text_comm",
    "cpmb",
    "cpmb_zero",
    "cpmb_random",
    "cpmb_shuffle",
)


@dataclass(frozen=True)
class LongQAEvalRecord:
    sample_id: str
    dataset: str
    split: str
    question: str
    context: str
    answers: list[str]
    answer: str


def normalize_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (list, tuple)):
        return " ".join(normalize_text(item) for item in value if normalize_text(item)).strip()
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False)
    return str(value).strip()


def load_transfer_records(input_path: Path, max_samples: int | None) -> list[LongQAEvalRecord]:
    records: list[LongQAEvalRecord] = []
    with input_path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            payload = json.loads(line)
            if not isinstance(payload, dict):
                raise ValueError(f"Expected JSON object at {input_path}:{line_number}")
            answers = payload.get("answers")
            if isinstance(answers, list):
                gold_answers = [normalize_text(answer) for answer in answers]
            else:
                gold_answers = [normalize_text(answers)]
            answer = normalize_text(payload.get("answer")) or next(
                (item for item in gold_answers if item),
                "",
            )
            gold_answers = [item for item in gold_answers if item]
            if answer and answer not in gold_answers:
                gold_answers.insert(0, answer)
            record = LongQAEvalRecord(
                sample_id=normalize_text(payload.get("id")) or f"line_{line_number}",
                dataset=normalize_text(payload.get("dataset")) or input_path.stem,
                split=normalize_text(payload.get("split")) or "test",
                question=normalize_text(payload.get("question")),
                context=normalize_text(payload.get("context")),
                answers=gold_answers or ([answer] if answer else []),
                answer=answer,
            )
            if not record.question:
                raise ValueError(f"Missing question at {input_path}:{line_number}")
            if not record.answer:
                raise ValueError(f"Missing answer at {input_path}:{line_number}")
            records.append(record)
            if max_samples is not None and len(records) >= max_samples:
                break
    return records


def record_to_train_batch(record: LongQAEvalRecord) -> TrainBatch:
    sample = QASample(
        sample_id=record.sample_id,
        question=record.question,
        context=record.context,
        answer=record.answer,
        dataset=record.dataset,
        split=record.split,
    )
    return TrainBatch(
        samples=[sample],
        negative_samples=[None],
        sample_ids=[record.sample_id],
        questions=[record.question],
        contexts=[record.context],
        answers=[record.answer],
        cached_sender_states=[None],
        negative_cached_sender_states=[None],
        teacher_topk_entries=[None],
        teacher_option_entries=[None],
        sample_weights=[1.0],
    )


def count_content_tokens(tokenizer: Any, text: str) -> int:
    return len(tokenizer(text, add_special_tokens=False)["input_ids"])


def build_baseline_prompt_and_metadata(
    *,
    mode: str,
    record: LongQAEvalRecord,
    tokenizer: Any,
    max_input_length: int,
) -> tuple[str, dict[str, Any]]:
    if mode == "no_comm":
        prompt = build_cpmb_receiver_prompt(record.question)
        prompt_tokens = get_token_length(tokenizer, prompt)
        if prompt_tokens > max_input_length:
            raise RuntimeError(
                "Question-only prompt exceeds max_input_length: "
                f"prompt_tokens={prompt_tokens}, max_input_length={max_input_length}"
            )
        return prompt, {
            "prompt_token_length": prompt_tokens,
            "original_context_token_length": count_content_tokens(tokenizer, record.context),
            "adjusted_context_token_length": 0,
            "prompt_was_truncated": False,
        }

    original_context_tokens = count_content_tokens(tokenizer, record.context)
    prepared = fit_prompt_with_variable_text_to_budget(
        build_prompt=lambda adjusted_context: build_text_comm_prompt(
            record.question,
            adjusted_context,
        ),
        variable_text=record.context,
        tokenizer=tokenizer,
        max_input_length=max_input_length,
        variable_name="context",
    )
    adjusted_context_tokens = count_content_tokens(tokenizer, prepared.adjusted_variable_text)
    return prepared.prompt, {
        "prompt_token_length": prepared.prompt_token_length,
        "original_context_token_length": original_context_tokens,
        "adjusted_context_token_length": adjusted_context_tokens,
        "prompt_was_truncated": prepared.prompt_was_truncated,
    }


def cpmb_mode_to_perturbation(mode: str) -> str:
    if mode == "cpmb":
        return "normal"
    if mode == "cpmb_zero":
        return "zero"
    if mode == "cpmb_random":
        return "random"
    if mode == "cpmb_shuffle":
        return "shuffle"
    raise ValueError(f"Not a CPMB mode: {mode}")


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate existing CPMB checkpoints on long-context QA transfer data."
    )
    parser.add_argument("--mode", choices=SUPPORTED_MODES, required=True)
    parser.add_argument("--input_path", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--sender_model_name_or_path", type=str, default=DEFAULT_SENDER_MODEL_NAME)
    parser.add_argument("--receiver_model_name_or_path", type=str, default=DEFAULT_RECEIVER_MODEL_NAME)
    parser.add_argument("--checkpoint_path", type=Path, default=None)
    parser.add_argument("--packet_cache_dir", type=Path, default=None)
    parser.add_argument("--use_sender_cache_only", action="store_true")
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--max_new_tokens", type=int, default=64)
    parser.add_argument("--max_input_length", type=int, default=8192)
    parser.add_argument("--max_sender_input_length", type=int, default=8192)
    parser.add_argument("--max_receiver_input_length", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--sender_path", choices=("simplified", "final_v2"), default="simplified")
    parser.add_argument("--reader_path", choices=("legacy", "final_v2"), default="legacy")
    parser.add_argument("--sender_layer_indices", type=str, default=DEFAULT_SENDER_LAYER_INDICES)
    parser.add_argument(
        "--receiver_inject_layer_indices",
        type=str,
        default=DEFAULT_RECEIVER_INJECT_LAYER_INDICES,
    )
    parser.add_argument("--packet_length", type=int, default=32)
    parser.add_argument("--packet_proj_dim", type=int, default=1024)
    parser.add_argument("--t_sel", type=int, default=192)
    parser.add_argument("--t_cand", type=int, default=288)
    parser.add_argument("--candidate_pool_mode", choices=("manual", "auto_band"), default="manual")
    parser.add_argument("--candidate_pool_start_ratio", type=float, default=0.35)
    parser.add_argument("--candidate_pool_end_ratio", type=float, default=0.80)
    parser.add_argument("--selection_window_size", type=int, default=256)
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
    parser.add_argument("--packet_pooling_mode", choices=("simple", "low_rank_v1"), default="simple")
    parser.add_argument("--receiver_projection_rank", type=int, default=64)
    parser.add_argument("--receiver_use_token_gate", type=int, choices=(0, 1), default=1)
    parser.add_argument("--shuffle_seed", type=int, default=42)
    parser.add_argument("--random_packet_std", type=float, default=1.0)
    parser.add_argument("--random_packet_mode", choices=("gaussian", "match_rms"), default="match_rms")
    return parser


def validate_args(args: argparse.Namespace) -> None:
    if args.receiver_model_name_or_path == DEFAULT_RECEIVER_MODEL_NAME:
        raise ValueError("--receiver_model_name_or_path is required.")
    if not args.input_path.expanduser().is_file():
        raise FileNotFoundError(f"Input file does not exist: {args.input_path}")
    if args.max_samples is not None and args.max_samples <= 0:
        raise ValueError("--max_samples must be positive when provided.")
    if args.max_new_tokens <= 0:
        raise ValueError("--max_new_tokens must be positive.")
    if args.mode.startswith("cpmb") and args.checkpoint_path is None:
        raise ValueError("CPMB modes require --checkpoint_path.")
    if args.checkpoint_path is not None and not args.checkpoint_path.expanduser().is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {args.checkpoint_path}")
    if args.use_sender_cache_only and args.packet_cache_dir is None:
        raise ValueError("--use_sender_cache_only requires --packet_cache_dir.")


def main() -> None:
    args = build_arg_parser().parse_args()
    validate_args(args)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    input_path = args.input_path.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    predictions_path = output_dir / "predictions.jsonl"
    summary_path = output_dir / "summary.json"
    output_dir.mkdir(parents=True, exist_ok=True)

    records = load_transfer_records(input_path, args.max_samples)
    if not records:
        raise ValueError(f"No records loaded from {input_path}")

    resolved_device = resolve_device(args.device)
    loaded_baseline_model = None
    cpmb_model = None
    random_generator = None
    shuffle_source_indices = build_packet_shuffle_source_indices(
        sample_count=len(records),
        shuffle_seed=args.shuffle_seed,
    )

    if args.mode in {"no_comm", "text_comm"}:
        loaded_baseline_model = load_causal_lm(args.receiver_model_name_or_path, resolved_device)
        metric_tokenizer = loaded_baseline_model.tokenizer
    else:
        cpmb_model = CPMBModel(
            sender_model_name_or_path=args.sender_model_name_or_path,
            receiver_model_name_or_path=args.receiver_model_name_or_path,
            device=resolved_device,
            packet_cache_dir=str(args.packet_cache_dir.expanduser().resolve())
            if args.packet_cache_dir is not None
            else None,
            use_sender_cache_only=args.use_sender_cache_only,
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
        )
        cpmb_model.load_trainable_checkpoint(str(args.checkpoint_path.expanduser().resolve()))
        metric_tokenizer = cpmb_model.loaded_receiver_model.tokenizer
        if args.mode == "cpmb_random":
            random_generator = torch.Generator(device=cpmb_model.loaded_receiver_model.device)
            random_generator.manual_seed(int(args.seed) * 1_000_003 + int(args.shuffle_seed))

    total = 0
    invalid_count = 0
    metric_sums = empty_metric_sums()
    context_token_lengths: list[float] = []
    generated_token_lengths: list[float] = []
    dataset_name = records[0].dataset

    print(
        "[eval_longqa_transfer] config: "
        + json.dumps(
            {
                "mode": args.mode,
                "input_path": str(input_path),
                "output_dir": str(output_dir),
                "checkpoint_path": str(args.checkpoint_path) if args.checkpoint_path else None,
                "max_samples": args.max_samples,
                "max_new_tokens": args.max_new_tokens,
            },
            ensure_ascii=False,
        )
    )

    with predictions_path.open("w", encoding="utf-8") as handle:
        for sample_index, record in enumerate(records):
            raw_prediction = ""
            error = None
            is_invalid = False
            try:
                context_token_lengths.append(float(count_content_tokens(metric_tokenizer, record.context)))
                if args.mode in {"no_comm", "text_comm"}:
                    assert loaded_baseline_model is not None
                    prompt, _metadata = build_baseline_prompt_and_metadata(
                        mode=args.mode,
                        record=record,
                        tokenizer=loaded_baseline_model.tokenizer,
                        max_input_length=args.max_input_length,
                    )
                    raw_prediction = generate_text(
                        loaded_model=loaded_baseline_model,
                        prompt=prompt,
                        max_input_length=args.max_input_length,
                        max_new_tokens=args.max_new_tokens,
                    )
                else:
                    assert cpmb_model is not None
                    batch = record_to_train_batch(record)
                    packet_output_override = None
                    perturbation_mode = cpmb_mode_to_perturbation(args.mode)
                    packet_source_index = sample_index
                    if perturbation_mode != "normal":
                        if perturbation_mode == "shuffle":
                            packet_source_index = shuffle_source_indices[sample_index]
                            source_batch = record_to_train_batch(records[packet_source_index])
                            packet_output_override = cpmb_model.build_packet_batch(source_batch)
                        else:
                            packet_output_override = cpmb_model.build_packet_batch(batch)
                        packet_output_override = perturb_packet_output(
                            packet_output=packet_output_override,
                            mode=perturbation_mode,
                            random_packet_std=args.random_packet_std,
                            random_packet_mode=args.random_packet_mode,
                            random_generator=random_generator,
                            receiver_sample_indices=[sample_index],
                            packet_source_indices=[packet_source_index],
                        )
                    predictions, _packet_output, _receiver_output = cpmb_model.generate(
                        batch=batch,
                        max_receiver_input_length=args.max_receiver_input_length,
                        max_new_tokens=args.max_new_tokens,
                        packet_output=packet_output_override,
                    )
                    raw_prediction = predictions[0] if predictions else ""
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                is_invalid = True

            if not raw_prediction.strip():
                is_invalid = True
            if is_invalid:
                invalid_count += 1
            generated_token_lengths.append(float(count_content_tokens(metric_tokenizer, raw_prediction)))
            cleaned_predictions, metrics_by_cleaner = score_cleaners(
                raw_prediction,
                record.answers,
            )
            add_metric_sums(metric_sums, metrics_by_cleaner)
            total += 1
            handle.write(
                json.dumps(
                    {
                        "id": record.sample_id,
                        "dataset": record.dataset,
                        "mode": args.mode,
                        "question": record.question,
                        "gold_answers": record.answers,
                        "raw_prediction": raw_prediction,
                        "cleaned_predictions": cleaned_predictions,
                        "normalized_prediction": cleaned_predictions["normalized"],
                        "metrics_by_cleaner": metrics_by_cleaner,
                        "prediction": cleaned_predictions["c2c_like"],
                        "em": metrics_by_cleaner["c2c_like"]["em"],
                        "f1": metrics_by_cleaner["c2c_like"]["f1"],
                        "error": error,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            if total <= 2:
                print(
                    "[eval_longqa_transfer] sample "
                    f"id={record.sample_id} "
                    f"c2c_like_em={metrics_by_cleaner['c2c_like']['em']:.3f} "
                    f"c2c_like_f1={metrics_by_cleaner['c2c_like']['f1']:.3f} "
                    f"raw_prediction={raw_prediction[:160].replace(chr(10), ' ')}"
                )

    metrics_by_cleaner_summary = summarize_metric_sums(metric_sums, total)
    default_cleaner = "c2c_like"
    summary = {
        "dataset": dataset_name,
        "mode": args.mode,
        "total": total,
        "invalid_count": invalid_count,
        "default_cleaner": default_cleaner,
        "exact_match": metrics_by_cleaner_summary[default_cleaner]["exact_match"],
        "token_f1": metrics_by_cleaner_summary[default_cleaner]["token_f1"],
        "metrics_by_cleaner": metrics_by_cleaner_summary,
        "avg_context_tokens": (
            sum(context_token_lengths) / len(context_token_lengths)
            if context_token_lengths
            else 0.0
        ),
        "avg_generated_tokens": (
            sum(generated_token_lengths) / len(generated_token_lengths)
            if generated_token_lengths
            else 0.0
        ),
        "input_path": str(input_path),
        "output_path": str(predictions_path),
        "checkpoint_path": str(args.checkpoint_path.expanduser().resolve())
        if args.checkpoint_path is not None
        else None,
        "sender_model_name_or_path": args.sender_model_name_or_path,
        "receiver_model_name_or_path": args.receiver_model_name_or_path,
    }
    write_json(summary_path, summary)
    print(f"[eval_longqa_transfer] summary: {json.dumps(summary, ensure_ascii=False)}")
    print(f"[eval_longqa_transfer] predictions written to: {predictions_path}")
    print(f"[eval_longqa_transfer] summary written to: {summary_path}")


if __name__ == "__main__":
    main()
