from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

try:
    from cpmb.data.dataset_loader import load_jsonl_dataset
    from cpmb.data.input_builders import build_cpmb_teacher_prompt
    from cpmb.data.teacher_cache import CachedTeacherTopK, TeacherTopKCache
    from cpmb.eval.model_wrappers import load_causal_lm, resolve_device
    from cpmb.utils.config import ensure_project_dirs, get_project_paths
    from cpmb.utils.experiment_config import (
        TeacherCacheBuildConfig,
        resolve_default_train_teacher_cache_dir,
    )
    from cpmb.utils.prompt_budgeting import fit_prompt_with_variable_text_to_budget
except ImportError:
    sys.path.append(str(Path(__file__).resolve().parents[2]))
    from cpmb.data.dataset_loader import load_jsonl_dataset
    from cpmb.data.input_builders import build_cpmb_teacher_prompt
    from cpmb.data.teacher_cache import CachedTeacherTopK, TeacherTopKCache
    from cpmb.eval.model_wrappers import load_causal_lm, resolve_device
    from cpmb.utils.config import ensure_project_dirs, get_project_paths
    from cpmb.utils.experiment_config import (
        TeacherCacheBuildConfig,
        resolve_default_train_teacher_cache_dir,
    )
    from cpmb.utils.prompt_budgeting import fit_prompt_with_variable_text_to_budget


DEFAULT_TEACHER_MODEL_NAME = "REPLACE_WITH_MPT_MODEL_NAME"


def resolve_default_input_path() -> Path:
    paths = get_project_paths()
    candidates = (
        paths.data.truncated / "qasper" / "qasper_train_trunc4096.jsonl",
        paths.data.truncated / "qasper" / "qasper_validation_trunc4096.jsonl",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[0]


def resolve_default_output_dir() -> Path:
    paths = ensure_project_dirs()
    return resolve_default_train_teacher_cache_dir()


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build text-communication teacher top-k logits cache."
    )
    parser.add_argument("--input_path", type=Path, default=resolve_default_input_path())
    parser.add_argument(
        "--teacher_model_name_or_path",
        type=str,
        default=DEFAULT_TEACHER_MODEL_NAME,
    )
    parser.add_argument("--output_dir", type=Path, default=resolve_default_output_dir())
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument(
        "--teacher_max_input_length",
        "--max_input_length",
        dest="teacher_max_input_length",
        type=int,
        default=2048,
        help="Teacher-side total forward budget. This is intentionally independent "
        "from the student's 4096 sender budget.",
    )
    parser.add_argument("--top_k", type=int, default=64)
    parser.add_argument(
        "--teacher_temperature",
        type=float,
        default=2.0,
        help="Metadata only; cached logits remain unscaled.",
    )
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def build_teacher_cache_config(args: argparse.Namespace) -> TeacherCacheBuildConfig:
    return TeacherCacheBuildConfig(
        teacher_model_name_or_path=args.teacher_model_name_or_path,
        input_path=args.input_path.expanduser().resolve(),
        output_dir=args.output_dir.expanduser().resolve(),
        device=args.device,
        teacher_max_input_length=args.teacher_max_input_length,
        top_k=args.top_k,
        teacher_temperature=args.teacher_temperature,
        max_samples=args.max_samples,
        overwrite=args.overwrite,
    )


def validate_config(config: TeacherCacheBuildConfig) -> None:
    if config.teacher_model_name_or_path == DEFAULT_TEACHER_MODEL_NAME:
        raise ValueError("--teacher_model_name_or_path is required.")
    if not config.input_path.is_file():
        raise FileNotFoundError(f"Input file does not exist: {config.input_path}")
    if config.teacher_max_input_length <= 0:
        raise ValueError("--teacher_max_input_length must be positive.")
    if config.top_k <= 0:
        raise ValueError("--top_k must be positive.")
    if config.teacher_temperature <= 0:
        raise ValueError("--teacher_temperature must be positive.")
    if config.max_samples is not None and config.max_samples <= 0:
        raise ValueError("--max_samples must be positive when provided.")


def build_teacher_topk_record(
    loaded_teacher_model: object,
    sample: object,
    teacher_max_input_length: int,
    top_k: int,
    teacher_temperature: float,
) -> CachedTeacherTopK:
    # Teacher and student intentionally use different context budgets:
    # the student sender path keeps 4096, while the text-communication
    # teacher is constrained by its own model window (default 2048).
    tokenizer = loaded_teacher_model.tokenizer
    answer = sample.answer.strip()
    original_teacher_prompt = build_cpmb_teacher_prompt(sample.question, sample.context)
    original_teacher_prompt_token_length = len(
        tokenizer(original_teacher_prompt, add_special_tokens=True)["input_ids"]
    )
    prepared_prompt = fit_prompt_with_variable_text_to_budget(
        build_prompt=lambda context: (
            f"{build_cpmb_teacher_prompt(sample.question, context)}{answer}"
        ),
        variable_text=sample.context,
        tokenizer=tokenizer,
        max_input_length=teacher_max_input_length,
        variable_name="context",
    )
    prompt = build_cpmb_teacher_prompt(
        sample.question,
        prepared_prompt.adjusted_variable_text,
    )
    full_text = f"{prompt}{answer}"
    original_context_token_length = len(
        tokenizer(sample.context, add_special_tokens=True)["input_ids"]
    )
    adjusted_context_token_length = len(
        tokenizer(
            prepared_prompt.adjusted_variable_text,
            add_special_tokens=True,
        )["input_ids"]
    )

    prompt_ids = tokenizer(prompt, return_tensors="pt", truncation=False)
    full_ids = tokenizer(full_text, return_tensors="pt", truncation=False)
    adjusted_teacher_prompt_token_length = int(prompt_ids["input_ids"].shape[1])
    full_token_length = int(full_ids["input_ids"].shape[1])
    if full_token_length <= adjusted_teacher_prompt_token_length:
        raise RuntimeError(
            "Teacher full input does not contain answer tokens. "
            f"sample_id={sample.id}, prompt_token_length={adjusted_teacher_prompt_token_length}, "
            f"full_token_length={full_token_length}"
        )
    if full_token_length > teacher_max_input_length:
        raise RuntimeError(
            "Teacher full input exceeds teacher_max_input_length after prompt-aware budgeting. "
            f"sample_id={sample.id}, full_token_length={full_token_length}, "
            f"teacher_max_input_length={teacher_max_input_length}"
        )

    encoded = {key: value.to(loaded_teacher_model.device) for key, value in full_ids.items()}
    with torch.no_grad():
        outputs = loaded_teacher_model.model(
            **encoded,
            use_cache=False,
            return_dict=True,
        )

    answer_token_count = full_token_length - adjusted_teacher_prompt_token_length
    top_k = min(top_k, int(outputs.logits.shape[-1]))
    positions = []
    token_id_rows = []
    logit_rows = []
    for answer_relative_pos in range(answer_token_count):
        logit_index = adjusted_teacher_prompt_token_length - 1 + answer_relative_pos
        if logit_index >= outputs.logits.shape[1]:
            break
        logits_row = outputs.logits[0, logit_index, :].float()
        topk_values, topk_indices = torch.topk(logits_row, k=top_k, dim=-1)
        positions.append(answer_relative_pos)
        token_id_rows.append(topk_indices.cpu())
        logit_rows.append(topk_values.cpu())

    if not positions:
        raise RuntimeError(
            "Teacher cache build found no valid answer positions. "
            f"sample_id={sample.id}"
        )

    return CachedTeacherTopK(
        sample_id=sample.id,
        positions=torch.tensor(positions, dtype=torch.long),
        token_ids=torch.stack(token_id_rows, dim=0).long(),
        logits=torch.stack(logit_rows, dim=0).float(),
        metadata={
            "teacher_model_name_or_path": (
                getattr(loaded_teacher_model.model, "name_or_path", None)
                or getattr(getattr(loaded_teacher_model.model, "config", None), "_name_or_path", "")
            ),
            "teacher_vocab_size": int(outputs.logits.shape[-1]),
            "teacher_tokenizer_vocab_size": int(
                getattr(tokenizer, "vocab_size", 0) or outputs.logits.shape[-1]
            ),
            "original_teacher_prompt_token_length": original_teacher_prompt_token_length,
            "adjusted_teacher_prompt_token_length": adjusted_teacher_prompt_token_length,
            "teacher_prompt_token_length": adjusted_teacher_prompt_token_length,
            "teacher_full_token_length": full_token_length,
            "original_context_token_length": original_context_token_length,
            "adjusted_context_token_length": adjusted_context_token_length,
            "prompt_was_truncated": prepared_prompt.prompt_was_truncated,
            "teacher_max_input_length": teacher_max_input_length,
            "top_k": top_k,
            "teacher_temperature": teacher_temperature,
            "answer_token_count": len(positions),
        },
    )


def main() -> None:
    args = build_arg_parser().parse_args()
    config = build_teacher_cache_config(args)
    validate_config(config)

    samples = load_jsonl_dataset(config.input_path)
    if config.max_samples is not None:
        samples = samples[: config.max_samples]

    resolved_device = resolve_device(config.device)
    loaded_teacher_model = load_causal_lm(
        model_name_or_path=config.teacher_model_name_or_path,
        device=resolved_device,
    )
    cache = TeacherTopKCache(config.output_dir)

    print(f"[build_teacher_cache] config: {json.dumps(config.to_dict(), ensure_ascii=False)}")
    print(f"[build_teacher_cache] total_samples: {len(samples)}")

    written = 0
    skipped = 0
    truncated = 0
    for index, sample in enumerate(samples, start=1):
        if cache.exists(sample.id) and not config.overwrite:
            skipped += 1
            continue

        record = build_teacher_topk_record(
            loaded_teacher_model=loaded_teacher_model,
            sample=sample,
            teacher_max_input_length=config.teacher_max_input_length,
            top_k=config.top_k,
            teacher_temperature=config.teacher_temperature,
        )
        cache.save(record)
        written += 1
        truncated += int(bool(record.metadata.get("prompt_was_truncated")))

        if index <= 3:
            print(
                "[build_teacher_cache] sample "
                f"id={sample.id} "
                f"original_teacher_prompt_token_length="
                f"{record.metadata['original_teacher_prompt_token_length']} "
                f"adjusted_teacher_prompt_token_length="
                f"{record.metadata['adjusted_teacher_prompt_token_length']} "
                f"original_context_token_length="
                f"{record.metadata['original_context_token_length']} "
                f"adjusted_context_token_length="
                f"{record.metadata['adjusted_context_token_length']} "
                f"teacher_full_token_length={record.metadata['teacher_full_token_length']} "
                f"answer_token_count={record.metadata['answer_token_count']} "
                f"prompt_was_truncated={record.metadata['prompt_was_truncated']}"
            )

    summary = {
        "written": written,
        "skipped": skipped,
        "prompt_truncated": truncated,
        "output_dir": str(config.output_dir),
    }
    print(f"[build_teacher_cache] summary: {json.dumps(summary, ensure_ascii=False)}")


if __name__ == "__main__":
    main()
