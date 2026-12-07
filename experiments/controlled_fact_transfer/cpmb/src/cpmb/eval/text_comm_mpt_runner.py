from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

try:
    from cpmb.data.dataset_loader import load_jsonl_dataset
    from cpmb.data.input_builders import (
        build_gold_answer_text,
        build_text_comm_message,
        build_text_comm_receiver_prompt,
    )
    from cpmb.eval.model_wrappers import (
        generate_text,
        get_token_length,
        load_causal_lm,
        load_tokenizer,
        resolve_device,
    )
    from cpmb.utils.config import get_project_paths
except ImportError:
    sys.path.append(str(Path(__file__).resolve().parents[2]))
    from cpmb.data.dataset_loader import load_jsonl_dataset
    from cpmb.data.input_builders import (
        build_gold_answer_text,
        build_text_comm_message,
        build_text_comm_receiver_prompt,
    )
    from cpmb.eval.model_wrappers import (
        generate_text,
        get_token_length,
        load_causal_lm,
        load_tokenizer,
        resolve_device,
    )
    from cpmb.utils.config import get_project_paths


DEFAULT_MODEL_NAME = "REPLACE_WITH_MPT_MODEL_NAME"


@dataclass(frozen=True)
class PreparedReceiverPrompt:
    prompt: str
    adjusted_message: str
    prompt_token_length: int
    prompt_was_truncated: bool


def resolve_default_input_path() -> Path:
    paths = get_project_paths()
    candidates = (
        paths.data.truncated / "qasper" / "qasper_validation_trunc4096.jsonl",
        paths.data.truncated / "qasper" / "qasper_train_trunc4096.jsonl",
    )

    for candidate in candidates:
        if candidate.is_file():
            return candidate

    return candidates[0]


def resolve_default_output_path() -> Path:
    paths = get_project_paths()
    return (
        paths.project_root
        / "artifacts"
        / "results"
        / "baselines"
        / "text_comm_mpt_debug.jsonl"
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the minimal Llama -> MPT text communication baseline."
    )
    parser.add_argument(
        "--input_path",
        type=Path,
        default=resolve_default_input_path(),
        help="Input truncated JSONL dataset path.",
    )
    parser.add_argument(
        "--model_name_or_path",
        type=str,
        default=DEFAULT_MODEL_NAME,
        help="Receiver MPT model name or local checkpoint path.",
    )
    parser.add_argument(
        "--preview_count",
        type=int,
        default=2,
        help="Only run the first N samples for debugging.",
    )
    parser.add_argument(
        "--max_input_length",
        type=int,
        default=4096,
        help="Maximum allowed receiver prompt token length.",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=128,
        help="Maximum number of new tokens to generate.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Generation device: auto, cpu, or cuda.",
    )
    parser.add_argument(
        "--output_path",
        type=Path,
        default=resolve_default_output_path(),
        help="Output JSONL path for predictions and previews.",
    )
    parser.add_argument(
        "--check_only",
        action="store_true",
        help="Only check prompt construction and token lengths; skip generation.",
    )
    return parser


def preview_text(text: str, limit: int = 240) -> str:
    return text[:limit].replace("\n", " ")


def fit_receiver_prompt_to_budget(
    question: str,
    message: str,
    tokenizer: object,
    max_input_length: int,
) -> PreparedReceiverPrompt:
    question = question.strip()
    message = message.strip()

    prompt = build_text_comm_receiver_prompt(question, message)
    prompt_token_length = get_token_length(tokenizer, prompt)
    if prompt_token_length <= max_input_length:
        return PreparedReceiverPrompt(
            prompt=prompt,
            adjusted_message=message,
            prompt_token_length=prompt_token_length,
            prompt_was_truncated=False,
        )

    empty_message_prompt = build_text_comm_receiver_prompt(question, "")
    empty_message_prompt_length = get_token_length(tokenizer, empty_message_prompt)
    if empty_message_prompt_length > max_input_length:
        raise RuntimeError(
            "Question plus receiver prompt wrapper already exceeds max_input_length. "
            f"prompt_length={empty_message_prompt_length}, "
            f"max_input_length={max_input_length}"
        )

    left = 0
    right = len(message)
    best_message = ""

    while left <= right:
        mid = (left + right) // 2
        candidate_message = message[:mid].rstrip()
        candidate_prompt = build_text_comm_receiver_prompt(question, candidate_message)
        candidate_length = get_token_length(tokenizer, candidate_prompt)

        if candidate_length <= max_input_length:
            best_message = candidate_message
            left = mid + 1
        else:
            right = mid - 1

    final_prompt = build_text_comm_receiver_prompt(question, best_message)
    final_prompt_length = get_token_length(tokenizer, final_prompt)
    if final_prompt_length > max_input_length:
        raise RuntimeError(
            "Failed to fit receiver prompt within the input budget. "
            f"prompt_length={final_prompt_length}, "
            f"max_input_length={max_input_length}"
        )

    return PreparedReceiverPrompt(
        prompt=final_prompt,
        adjusted_message=best_message,
        prompt_token_length=final_prompt_length,
        prompt_was_truncated=True,
    )


def main() -> None:
    args = build_arg_parser().parse_args()
    input_path = args.input_path.expanduser().resolve()
    output_path = args.output_path.expanduser().resolve()

    if not input_path.is_file():
        raise FileNotFoundError(f"Input file does not exist: {input_path}")
    if args.preview_count <= 0:
        raise ValueError("--preview_count must be a positive integer.")
    if args.max_input_length <= 0:
        raise ValueError("--max_input_length must be a positive integer.")
    if args.max_new_tokens <= 0:
        raise ValueError("--max_new_tokens must be a positive integer.")
    if args.model_name_or_path == DEFAULT_MODEL_NAME:
        raise ValueError(
            "--model_name_or_path is required for the MPT receiver baseline. "
            "Pass an explicit MPT checkpoint name or local path."
        )

    samples = load_jsonl_dataset(input_path)[: args.preview_count]
    if not samples:
        raise ValueError(f"No samples loaded from {input_path}")

    resolved_device = resolve_device(args.device)
    print(f"[text_comm_mpt_runner] input: {input_path}")
    print(f"[text_comm_mpt_runner] receiver_model: {args.model_name_or_path}")
    print(f"[text_comm_mpt_runner] device: {resolved_device}")
    print(f"[text_comm_mpt_runner] preview_count: {len(samples)}")
    print(f"[text_comm_mpt_runner] max_input_length: {args.max_input_length}")
    print(f"[text_comm_mpt_runner] max_new_tokens: {args.max_new_tokens}")

    if args.check_only:
        tokenizer = load_tokenizer(args.model_name_or_path)
        loaded_model = None
    else:
        loaded_model = load_causal_lm(
            model_name_or_path=args.model_name_or_path,
            device=resolved_device,
        )
        tokenizer = loaded_model.tokenizer

    max_prompt_length_seen = 0
    prompt_truncated_count = 0

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for index, sample in enumerate(samples, start=1):
            original_message = build_text_comm_message(sample)
            prepared_prompt = fit_receiver_prompt_to_budget(
                question=sample.question,
                message=original_message,
                tokenizer=tokenizer,
                max_input_length=args.max_input_length,
            )
            max_prompt_length_seen = max(
                max_prompt_length_seen,
                prepared_prompt.prompt_token_length,
            )
            if prepared_prompt.prompt_was_truncated:
                prompt_truncated_count += 1

            if args.check_only:
                prediction = ""
            else:
                prediction = generate_text(
                    loaded_model=loaded_model,
                    prompt=prepared_prompt.prompt,
                    max_input_length=args.max_input_length,
                    max_new_tokens=args.max_new_tokens,
                )

            gold_answer = build_gold_answer_text(sample)

            print(f"[text_comm_mpt_runner] sample[{index}] id={sample.id}")
            print(
                f"[text_comm_mpt_runner] sample[{index}] original_message_preview="
                f"{preview_text(original_message)}"
            )
            print(
                f"[text_comm_mpt_runner] sample[{index}] message_preview="
                f"{preview_text(prepared_prompt.adjusted_message)}"
            )
            print(
                f"[text_comm_mpt_runner] sample[{index}] prompt_token_length="
                f"{prepared_prompt.prompt_token_length}"
            )
            print(
                f"[text_comm_mpt_runner] sample[{index}] prompt_was_truncated="
                f"{prepared_prompt.prompt_was_truncated}"
            )
            print(
                f"[text_comm_mpt_runner] sample[{index}] receiver_prompt_preview="
                f"{preview_text(prepared_prompt.prompt)}"
            )
            print(
                f"[text_comm_mpt_runner] sample[{index}] prediction="
                f"{preview_text(prediction)}"
            )
            print(
                f"[text_comm_mpt_runner] sample[{index}] gold_answer="
                f"{preview_text(gold_answer)}"
            )

            record = {
                "id": sample.id,
                "question": sample.question,
                "message_preview": prepared_prompt.adjusted_message[:400],
                "receiver_prompt_preview": prepared_prompt.prompt[:400],
                "prediction": prediction,
                "gold_answer": gold_answer,
                "prompt_token_length": prepared_prompt.prompt_token_length,
                "prompt_was_truncated": prepared_prompt.prompt_was_truncated,
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"[text_comm_mpt_runner] max_prompt_token_length: {max_prompt_length_seen}")
    print(
        f"[text_comm_mpt_runner] all_prompts_within_budget: "
        f"{max_prompt_length_seen <= args.max_input_length}"
    )
    print(
        f"[text_comm_mpt_runner] prompt_truncated_count: {prompt_truncated_count}"
    )
    print(f"[text_comm_mpt_runner] results written to: {output_path}")


if __name__ == "__main__":
    main()
