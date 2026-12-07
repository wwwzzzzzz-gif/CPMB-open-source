from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

try:
    from cpmb.data.dataset_loader import load_jsonl_dataset
    from cpmb.data.input_builders import build_openbookqa_text_comm_prompt
    from cpmb.data.option_teacher_cache import (
        CachedTeacherOptionLogits,
        TeacherOptionLogitsCache,
    )
    from cpmb.eval.mcqa_scoring import compute_causal_lm_option_logprobs
    from cpmb.eval.model_wrappers import load_causal_lm, resolve_device
    from cpmb.train.mcqa_objectives import OPTION_LABELS
except ImportError:
    sys.path.append(str(Path(__file__).resolve().parents[2]))
    from cpmb.data.dataset_loader import load_jsonl_dataset
    from cpmb.data.input_builders import build_openbookqa_text_comm_prompt
    from cpmb.data.option_teacher_cache import (
        CachedTeacherOptionLogits,
        TeacherOptionLogitsCache,
    )
    from cpmb.eval.mcqa_scoring import compute_causal_lm_option_logprobs
    from cpmb.eval.model_wrappers import load_causal_lm, resolve_device
    from cpmb.train.mcqa_objectives import OPTION_LABELS


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build OpenBookQA option-level teacher logits.")
    parser.add_argument("--input_path", type=Path, required=True)
    parser.add_argument("--teacher_model_name_or_path", type=str, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument(
        "--max_input_length",
        "--teacher_max_input_length",
        dest="max_input_length",
        type=int,
        default=2048,
    )
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    input_path = args.input_path.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"Input file does not exist: {input_path}")
    if args.max_input_length <= 0:
        raise ValueError("--max_input_length must be positive.")
    if args.max_samples is not None and args.max_samples <= 0:
        raise ValueError("--max_samples must be positive when provided.")

    samples = load_jsonl_dataset(input_path)
    if args.max_samples is not None:
        samples = samples[: args.max_samples]

    loaded = load_causal_lm(
        model_name_or_path=args.teacher_model_name_or_path,
        device=resolve_device(args.device),
    )
    cache = TeacherOptionLogitsCache(output_dir)
    written = 0
    skipped = 0
    correct = 0
    for sample in samples:
        if cache.exists(sample.id) and not args.overwrite:
            skipped += 1
            continue
        prompt = build_openbookqa_text_comm_prompt(sample)
        logits = compute_causal_lm_option_logprobs(
            model=loaded.model,
            tokenizer=loaded.tokenizer,
            device=loaded.device,
            prompts=[prompt],
            max_input_length=args.max_input_length,
            option_labels=OPTION_LABELS,
        )[0].detach().cpu().float()
        probs = torch.softmax(logits, dim=-1)
        pred_index = int(torch.argmax(logits).item())
        teacher_pred = OPTION_LABELS[pred_index]
        gold = sample.answer.strip().upper()
        teacher_correct = teacher_pred == gold
        correct += int(teacher_correct)
        cache.save(
            CachedTeacherOptionLogits(
                sample_id=sample.id,
                gold=gold,
                option_labels=OPTION_LABELS,
                logits=logits,
                probs=probs,
                teacher_pred=teacher_pred,
                teacher_correct=teacher_correct,
                metadata={
                    "teacher_model_name_or_path": args.teacher_model_name_or_path,
                    "teacher_max_input_length": args.max_input_length,
                    "prompt_preview": prompt[:400],
                },
            )
        )
        written += 1
        if written <= 3:
            print(
                "[build_teacher_option_cache] sample "
                f"id={sample.id} gold={gold} teacher_pred={teacher_pred} "
                f"logits={logits.tolist()}"
            )

    summary = {
        "written": written,
        "skipped": skipped,
        "teacher_correct": correct,
        "teacher_accuracy": correct / written if written else 0.0,
        "output_dir": str(output_dir),
        "cache_fields": [
            "sample_id",
            "gold",
            "teacher_option_logits",
            "teacher_option_probs",
            "teacher_pred",
            "teacher_correct",
        ],
    }
    print(f"[build_teacher_option_cache] summary: {json.dumps(summary, ensure_ascii=False)}")


if __name__ == "__main__":
    main()
