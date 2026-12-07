from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import torch

try:
    from cpmb.data.dataset_loader import load_jsonl_dataset
    from cpmb.data.input_builders import (
        build_cpmb_receiver_prompt,
        build_gold_answer_text,
        build_text_comm_prompt,
    )
    from cpmb.eval.metrics import score_prediction
    from cpmb.eval.model_wrappers import generate_text, load_causal_lm, resolve_device
    from cpmb.utils.config import ensure_project_dirs, get_project_paths
    from cpmb.utils.experiment_config import BaselineEvalConfig, resolve_default_test_results_dir
    from cpmb.utils.prompt_budgeting import fit_prompt_with_variable_text_to_budget
except ImportError:
    sys.path.append(str(Path(__file__).resolve().parents[2]))
    from cpmb.data.dataset_loader import load_jsonl_dataset
    from cpmb.data.input_builders import (
        build_cpmb_receiver_prompt,
        build_gold_answer_text,
        build_text_comm_prompt,
    )
    from cpmb.eval.metrics import score_prediction
    from cpmb.eval.model_wrappers import generate_text, load_causal_lm, resolve_device
    from cpmb.utils.config import ensure_project_dirs, get_project_paths
    from cpmb.utils.experiment_config import BaselineEvalConfig, resolve_default_test_results_dir
    from cpmb.utils.prompt_budgeting import fit_prompt_with_variable_text_to_budget


DEFAULT_MODEL_NAME = "REPLACE_WITH_MODEL_NAME"


def resolve_default_input_path() -> Path:
    paths = get_project_paths()
    candidate = paths.data.truncated / "qasper" / "qasper_test_trunc4096.jsonl"
    if candidate.is_file():
        return candidate
    return paths.data.truncated / "qasper" / "qasper_validation_trunc4096.jsonl"


def resolve_default_output_path(baseline_kind: str) -> Path:
    return resolve_default_test_results_dir(f"baseline_{baseline_kind}") / "predictions.jsonl"


def preview_text(text: str, limit: int = 220) -> str:
    return text[:limit].replace("\n", " ")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate text and no-communication baselines.")
    parser.add_argument(
        "--baseline_kind",
        type=str,
        choices=("text_comm", "no_comm"),
        default="text_comm",
    )
    parser.add_argument("--experiment_name", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--input_path", type=Path, default=resolve_default_input_path())
    parser.add_argument("--model_name_or_path", type=str, default=DEFAULT_MODEL_NAME)
    parser.add_argument("--output_path", type=Path, default=None)
    parser.add_argument("--summary_output_path", type=Path, default=None)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument(
        "--baseline_max_input_length",
        "--max_input_length",
        dest="baseline_max_input_length",
        type=int,
        default=2048,
    )
    parser.add_argument("--max_new_tokens", type=int, default=64)
    parser.add_argument("--max_samples", type=int, default=None)
    return parser


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_config(args: argparse.Namespace) -> BaselineEvalConfig:
    experiment_name = (
        args.experiment_name
        if args.experiment_name is not None
        else f"baseline_{args.baseline_kind}"
    )
    output_path = (
        args.output_path.expanduser().resolve()
        if args.output_path is not None
        else resolve_default_output_path(args.baseline_kind)
    )
    summary_output_path = (
        args.summary_output_path.expanduser().resolve()
        if args.summary_output_path is not None
        else output_path.with_name(f"{output_path.stem}_summary.json")
    )
    return BaselineEvalConfig(
        experiment_name=experiment_name,
        seed=args.seed,
        baseline_kind=args.baseline_kind,
        model_name_or_path=args.model_name_or_path,
        input_path=args.input_path.expanduser().resolve(),
        output_path=output_path,
        summary_output_path=summary_output_path,
        device=args.device,
        baseline_max_input_length=args.baseline_max_input_length,
        max_new_tokens=args.max_new_tokens,
        max_samples=args.max_samples,
    )


def validate_config(config: BaselineEvalConfig) -> None:
    if config.model_name_or_path == DEFAULT_MODEL_NAME:
        raise ValueError("--model_name_or_path is required.")
    if config.seed < 0:
        raise ValueError("--seed must be >= 0.")
    if not config.input_path.is_file():
        raise FileNotFoundError(f"Input file does not exist: {config.input_path}")
    if config.baseline_max_input_length <= 0 or config.max_new_tokens <= 0:
        raise ValueError("baseline_max_input_length and max_new_tokens must be positive.")
    if config.max_samples is not None and config.max_samples <= 0:
        raise ValueError("--max_samples must be positive when provided.")


def build_prompt_and_metadata(
    baseline_kind: str,
    question: str,
    context: str,
    tokenizer: object,
    baseline_max_input_length: int,
) -> tuple[str, dict[str, object]]:
    if baseline_kind == "text_comm":
        original_prompt_token_length = len(
            tokenizer(
                build_text_comm_prompt(question, context),
                add_special_tokens=True,
            )["input_ids"]
        )
        original_context_token_length = len(
            tokenizer(context, add_special_tokens=True)["input_ids"]
        )
        prepared = fit_prompt_with_variable_text_to_budget(
            build_prompt=lambda adjusted_context: build_text_comm_prompt(
                question,
                adjusted_context,
            ),
            variable_text=context,
            tokenizer=tokenizer,
            max_input_length=baseline_max_input_length,
            variable_name="context",
        )
        adjusted_context_token_length = len(
            tokenizer(
                prepared.adjusted_variable_text,
                add_special_tokens=True,
            )["input_ids"]
        )
        return prepared.prompt, {
            "original_prompt_token_length": original_prompt_token_length,
            "adjusted_prompt_token_length": prepared.prompt_token_length,
            "prompt_token_length": prepared.prompt_token_length,
            "original_context_token_length": original_context_token_length,
            "adjusted_context_token_length": adjusted_context_token_length,
            "prompt_was_truncated": prepared.prompt_was_truncated,
            "context_preview": prepared.adjusted_variable_text[:400],
        }

    prompt = build_cpmb_receiver_prompt(question)
    prompt_token_length = len(tokenizer(prompt, add_special_tokens=True)["input_ids"])
    if prompt_token_length > baseline_max_input_length:
        raise RuntimeError(
            "Question-only baseline prompt exceeds baseline_max_input_length. "
            f"prompt_token_length={prompt_token_length}, "
            f"baseline_max_input_length={baseline_max_input_length}"
        )
    return prompt, {
        "original_prompt_token_length": prompt_token_length,
        "adjusted_prompt_token_length": prompt_token_length,
        "prompt_token_length": prompt_token_length,
        "original_context_token_length": 0,
        "adjusted_context_token_length": 0,
        "prompt_was_truncated": False,
        "context_preview": "",
    }


def main() -> None:
    args = build_arg_parser().parse_args()
    set_global_seed(args.seed)
    config = build_config(args)
    validate_config(config)

    samples = load_jsonl_dataset(config.input_path)
    if config.max_samples is not None:
        samples = samples[: config.max_samples]

    resolved_device = resolve_device(config.device)
    loaded_model = load_causal_lm(
        model_name_or_path=config.model_name_or_path,
        device=resolved_device,
    )

    config.output_path.parent.mkdir(parents=True, exist_ok=True)
    config.summary_output_path.parent.mkdir(parents=True, exist_ok=True)

    count = 0
    exact_match_sum = 0.0
    f1_sum = 0.0
    print(f"[eval_baseline] config: {json.dumps(config.to_dict(), ensure_ascii=False)}")
    with config.output_path.open("w", encoding="utf-8") as handle:
        for sample in samples:
            prompt, metadata = build_prompt_and_metadata(
                baseline_kind=config.baseline_kind,
                question=sample.question,
                context=sample.context,
                tokenizer=loaded_model.tokenizer,
                baseline_max_input_length=config.baseline_max_input_length,
            )
            prediction = generate_text(
                loaded_model=loaded_model,
                prompt=prompt,
                max_input_length=config.baseline_max_input_length,
                max_new_tokens=config.max_new_tokens,
            )
            gold_answer = build_gold_answer_text(sample)
            metrics = score_prediction(prediction, gold_answer)
            count += 1
            exact_match_sum += metrics.exact_match
            f1_sum += metrics.f1
            record = {
                "id": sample.id,
                "question": sample.question,
                "prediction": prediction,
                "gold_answer": gold_answer,
                "exact_match": metrics.exact_match,
                "f1": metrics.f1,
                "prompt_token_length": metadata["prompt_token_length"],
                "original_prompt_token_length": metadata["original_prompt_token_length"],
                "adjusted_prompt_token_length": metadata["adjusted_prompt_token_length"],
                "original_context_token_length": metadata["original_context_token_length"],
                "adjusted_context_token_length": metadata["adjusted_context_token_length"],
                "prompt_was_truncated": metadata["prompt_was_truncated"],
                "context_preview": metadata["context_preview"],
                "prompt_preview": prompt[:400],
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            if count <= 2:
                print(
                    "[eval_baseline] sample "
                    f"id={sample.id} "
                    f"original_prompt_token_length={metadata['original_prompt_token_length']} "
                    f"adjusted_prompt_token_length={metadata['adjusted_prompt_token_length']} "
                    f"original_context_token_length={metadata['original_context_token_length']} "
                    f"adjusted_context_token_length={metadata['adjusted_context_token_length']} "
                    f"prompt_was_truncated={metadata['prompt_was_truncated']} "
                    f"prediction={preview_text(prediction)} "
                    f"gold={preview_text(gold_answer)}"
                )

    summary = {
        "count": count,
        "exact_match": exact_match_sum / count if count else 0.0,
        "f1": f1_sum / count if count else 0.0,
        "run_name": config.output_path.parent.name,
        "config": config.to_dict(),
        "output_path": str(config.output_path),
    }
    with config.summary_output_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    print(f"[eval_baseline] summary: {json.dumps(summary, ensure_ascii=False)}")


if __name__ == "__main__":
    main()
