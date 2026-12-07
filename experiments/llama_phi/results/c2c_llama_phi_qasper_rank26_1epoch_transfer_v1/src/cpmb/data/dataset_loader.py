from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from statistics import mean
from typing import Iterator

try:
    from cpmb.data.sample_formats import (
        QASample,
        build_full_text,
        build_question_context_text,
        build_question_only_text,
        coerce_to_text,
    )
    from cpmb.utils.config import get_project_paths
except ImportError:
    sys.path.append(str(Path(__file__).resolve().parents[2]))
    from cpmb.data.sample_formats import (
        QASample,
        build_full_text,
        build_question_context_text,
        build_question_only_text,
        coerce_to_text,
    )
    from cpmb.utils.config import get_project_paths


def warn(message: str) -> None:
    print(f"[dataset_loader] warning: {message}", file=sys.stderr)


def resolve_default_input_path() -> Path:
    paths = get_project_paths()
    candidates = (
        paths.data.splits / "qasper_train_small.jsonl",
        paths.data.truncated / "qasper" / "qasper_train_trunc4096.jsonl",
        paths.data.processed / "qasper" / "qasper_train.jsonl",
    )

    for candidate in candidates:
        if candidate.is_file():
            return candidate

    return candidates[-1]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Load CPMB JSONL data and preview normalized QA samples."
    )
    parser.add_argument(
        "--input_path",
        type=Path,
        default=resolve_default_input_path(),
        help="Path to a processed, split, or truncated JSONL dataset.",
    )
    parser.add_argument(
        "--preview_count",
        type=int,
        default=2,
        help="Number of leading samples to preview after loading.",
    )
    return parser


MCQA_FACT_DATASETS = {"openbookqa", "arc_challenge", "mmlu_redux"}


def build_sample_from_record(record: dict[str, object], line_number: int) -> QASample:
    sample_id = coerce_to_text(record.get("id")).strip() or f"line_{line_number}"
    dataset = coerce_to_text(record.get("dataset")).strip()
    if dataset in MCQA_FACT_DATASETS:
        question = coerce_to_text(record.get("receiver_input") or record.get("question"))
        context = coerce_to_text(record.get("sender_input") or record.get("context"))
    else:
        question = coerce_to_text(record.get("question"))
        context = coerce_to_text(record.get("context"))
    answer = coerce_to_text(record.get("answer"))
    raw_choices = record.get("choices")
    choices = raw_choices if isinstance(raw_choices, list) else []
    normalized_choices = [
        {
            "label": coerce_to_text(choice.get("label")).strip(),
            "text": coerce_to_text(choice.get("text")).strip(),
        }
        for choice in choices
        if isinstance(choice, dict)
    ]
    meta = record.get("meta")

    return QASample(
        sample_id=sample_id,
        question=question,
        context=context,
        answer=answer,
        dataset=dataset,
        config=coerce_to_text(record.get("config")).strip(),
        split=coerce_to_text(record.get("split")).strip(),
        sender_input=coerce_to_text(record.get("sender_input")),
        receiver_input=coerce_to_text(record.get("receiver_input")),
        answer_text=coerce_to_text(record.get("answer_text")),
        choices=normalized_choices,
        meta=meta if isinstance(meta, dict) else {},
    )


def iter_jsonl_dataset(path: str | Path) -> Iterator[QASample]:
    dataset_path = Path(path).expanduser().resolve()
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Input file does not exist: {dataset_path}")

    with dataset_path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                warn(f"skip invalid JSON at {dataset_path}:{line_number}: {exc.msg}")
                continue

            if not isinstance(record, dict):
                warn(
                    f"skip non-object record at {dataset_path}:{line_number}: "
                    f"{type(record)!r}"
                )
                continue

            yield build_sample_from_record(record, line_number)


def load_jsonl_dataset(path: str | Path) -> list[QASample]:
    return list(iter_jsonl_dataset(path))


def summarize_lengths(samples: list[QASample]) -> dict[str, dict[str, float]]:
    metrics = {
        "question": [len(sample.question) for sample in samples],
        "context": [len(sample.context) for sample in samples],
        "answer": [len(sample.answer) for sample in samples],
    }
    summary: dict[str, dict[str, float]] = {}

    for field_name, values in metrics.items():
        if not values:
            summary[field_name] = {"min": 0.0, "max": 0.0, "mean": 0.0}
            continue

        summary[field_name] = {
            "min": float(min(values)),
            "max": float(max(values)),
            "mean": float(mean(values)),
        }

    return summary


def print_preview(samples: list[QASample], preview_count: int) -> None:
    for index, sample in enumerate(samples[:preview_count], start=1):
        print(
            f"[dataset_loader] sample[{index}] id={sample.id} "
            f"q_len={len(sample.question)} "
            f"c_len={len(sample.context)} "
            f"a_len={len(sample.answer)}"
        )
        print(
            f"[dataset_loader] sample[{index}] question="
            f"{sample.question[:200].replace(chr(10), ' ')}"
        )
        print(
            f"[dataset_loader] sample[{index}] context="
            f"{sample.context[:200].replace(chr(10), ' ')}"
        )
        print(
            f"[dataset_loader] sample[{index}] answer="
            f"{sample.answer[:200].replace(chr(10), ' ')}"
        )


def main() -> None:
    args = build_arg_parser().parse_args()
    input_path = args.input_path.expanduser().resolve()

    if args.preview_count <= 0:
        raise ValueError("--preview_count must be a positive integer.")

    samples = load_jsonl_dataset(input_path)
    length_summary = summarize_lengths(samples)

    print(f"[dataset_loader] input: {input_path}")
    print(f"[dataset_loader] total_samples: {len(samples)}")
    print(
        "[dataset_loader] question_length_chars: "
        f"min={length_summary['question']['min']:.0f}, "
        f"max={length_summary['question']['max']:.0f}, "
        f"mean={length_summary['question']['mean']:.2f}"
    )
    print(
        "[dataset_loader] context_length_chars: "
        f"min={length_summary['context']['min']:.0f}, "
        f"max={length_summary['context']['max']:.0f}, "
        f"mean={length_summary['context']['mean']:.2f}"
    )
    print(
        "[dataset_loader] answer_length_chars: "
        f"min={length_summary['answer']['min']:.0f}, "
        f"max={length_summary['answer']['max']:.0f}, "
        f"mean={length_summary['answer']['mean']:.2f}"
    )

    if samples:
        print_preview(samples, args.preview_count)
        first_sample = samples[0]
        print(
            "[dataset_loader] first_sample_question_context_preview="
            f"{build_question_context_text(first_sample)[:240].replace(chr(10), ' ')}"
        )
        print(
            "[dataset_loader] first_sample_question_only_preview="
            f"{build_question_only_text(first_sample)[:240].replace(chr(10), ' ')}"
        )
        print(
            "[dataset_loader] first_sample_full_preview="
            f"{build_full_text(first_sample)[:240].replace(chr(10), ' ')}"
        )


if __name__ == "__main__":
    main()
