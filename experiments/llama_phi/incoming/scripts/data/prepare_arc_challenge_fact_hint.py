from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any


SPLIT_FILENAMES = {
    "train": "train-00000-of-00001.with_fact_hint.parquet",
    "validation": "validation-00000-of-00001.with_fact_hint.parquet",
    "test": "test-00000-of-00001.with_fact_hint.parquet",
}
OPTION_LABELS = ("A", "B", "C", "D")


class NonFourChoiceError(ValueError):
    pass


def clean_text(value: Any) -> str:
    if value is None:
        return ""
    try:
        import pandas as pd

        if pd.isna(value):
            return ""
    except Exception:
        pass
    return str(value).strip()


def to_plain_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, tuple):
        value = list(value)
    if isinstance(value, list):
        return value
    return [value]


def normalize_choices(raw_choices: Any) -> tuple[list[str], list[str], dict[str, str]]:
    labels: list[Any] = []
    texts: list[Any] = []
    if isinstance(raw_choices, dict):
        labels_value = raw_choices.get("label")
        if labels_value is None:
            labels_value = raw_choices.get("labels")
        texts_value = raw_choices.get("text")
        if texts_value is None:
            texts_value = raw_choices.get("texts")
        labels = to_plain_list(labels_value)
        texts = to_plain_list(texts_value)
    elif isinstance(raw_choices, list):
        if raw_choices and all(isinstance(item, dict) for item in raw_choices):
            labels = [item.get("label") for item in raw_choices]
            texts = [item.get("text") for item in raw_choices]
        else:
            texts = raw_choices

    normalized_texts = [clean_text(text) for text in texts]
    raw_labels = [clean_text(label).upper() for label in labels]
    normalized_labels = list(raw_labels)
    if not normalized_labels:
        normalized_labels = list(OPTION_LABELS[: len(normalized_texts)])

    if len(normalized_labels) != len(normalized_texts):
        raise ValueError(
            "choices label/text length mismatch: "
            f"labels={normalized_labels}, texts={normalized_texts}"
        )
    if len(normalized_labels) != 4:
        raise NonFourChoiceError(
            "ARC-Challenge MCQA conversion expects exactly four choices. "
            f"Got labels={normalized_labels}"
        )
    if set(normalized_labels) == {"1", "2", "3", "4"}:
        label_map = {str(index + 1): label for index, label in enumerate(OPTION_LABELS)}
        normalized_labels = [label_map[label] for label in normalized_labels]
    elif set(normalized_labels) == set(OPTION_LABELS):
        label_map = {label: label for label in normalized_labels}
    else:
        raise ValueError(
            "ARC-Challenge labels must be A/B/C/D or 1/2/3/4 before normalization. "
            f"Got labels={normalized_labels}"
        )
    if any(not text for text in normalized_texts):
        raise ValueError(f"choices contain an empty option: {normalized_texts}")
    return normalized_labels, normalized_texts, label_map


def format_question_with_choices(question: str, labels: list[str], texts: list[str]) -> str:
    choice_lines = [f"{label}. {text}" for label, text in zip(labels, texts)]
    return f"{question.strip()}\n\nChoices:\n" + "\n".join(choice_lines)


def format_context(fact1: str, hint: str) -> str:
    parts = []
    if fact1:
        parts.append(f"Fact: {fact1}")
    if hint:
        parts.append(f"Hint: {hint}")
    return "\n".join(parts).strip()


def safe_sample_id(raw_id: str, fallback: str) -> str:
    source = raw_id.strip() or fallback
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", source).strip("._")
    return safe or fallback


def build_record(row: dict[str, Any], split: str, row_number: int) -> dict[str, Any]:
    raw_id = clean_text(row.get("id"))
    sample_id = safe_sample_id(raw_id, f"{split}_{row_number}")
    question_stem = clean_text(row.get("question"))
    if not question_stem:
        raise ValueError(f"empty question at split={split}, row={row_number}")

    labels, texts, label_map = normalize_choices(row.get("choices"))
    raw_answer = clean_text(row.get("answerKey")).upper()
    answer = label_map.get(raw_answer, raw_answer)
    if answer not in OPTION_LABELS:
        raise ValueError(
            f"answerKey must be one of A/B/C/D at split={split}, row={row_number}: {answer!r}"
        )
    if answer not in labels:
        raise ValueError(
            f"answerKey not present in choices at split={split}, row={row_number}: {answer!r}"
        )

    fact1 = clean_text(row.get("deepseek_fact1"))
    hint = clean_text(row.get("deepseek_hint"))
    context = format_context(fact1, hint)
    if not context:
        raise ValueError(f"empty fact/hint context at split={split}, row={row_number}")

    question = format_question_with_choices(question_stem, labels, texts)
    return {
        "id": sample_id,
        "question": question,
        "context": context,
        "answer": answer,
        "metadata": {
            "source_dataset": "ARC-Challenge",
            "source_split": split,
            "raw_id": raw_id,
            "choice_labels": labels,
            "choice_texts": texts,
            "question_stem": question_stem,
        },
    }


def validate_visibility(record: dict[str, Any]) -> None:
    question = str(record["question"])
    context = str(record["context"])
    metadata = record.get("metadata", {})
    if "Fact:" in question or "Hint:" in question:
        raise ValueError(
            "Visibility violation: student question should not contain fact/hint "
            f"prefixes for id={record['id']}"
        )
    if "Fact:" not in context and "Hint:" not in context:
        raise ValueError(
            "Visibility violation: sender/teacher context should contain fact/hint "
            f"prefixes for id={record['id']}"
        )

    metadata_text = json.dumps(metadata, ensure_ascii=False)
    if "answerKey" in metadata_text or '"answer"' in metadata_text:
        raise ValueError(
            "Visibility violation: answer metadata should not be duplicated outside "
            f"the target field for id={record['id']}"
        )


def read_parquet_records(path: Path) -> list[dict[str, Any]]:
    try:
        import pandas as pd
    except ImportError as exc:
        raise ImportError(
            "pandas with a parquet engine is required to prepare ARC-Challenge data."
        ) from exc

    dataframe = pd.read_parquet(path)
    required_columns = {
        "id",
        "question",
        "choices",
        "answerKey",
        "deepseek_fact1",
        "deepseek_hint",
    }
    missing = sorted(required_columns - set(dataframe.columns))
    if missing:
        raise ValueError(f"Missing required parquet columns in {path}: {missing}")
    return dataframe.to_dict(orient="records")


def convert_split(
    input_dir: Path,
    output_dir: Path,
    split: str,
    max_samples: int | None,
    overwrite: bool,
    dry_run: bool,
    fail_on_non_four_choice: bool,
) -> dict[str, Any]:
    input_path = input_dir / SPLIT_FILENAMES[split]
    if not input_path.is_file():
        raise FileNotFoundError(f"Missing ARC-Challenge parquet file: {input_path}")

    output_path = output_dir / f"arc_challenge_{split}.jsonl"
    if output_path.exists() and not overwrite and not dry_run:
        raise FileExistsError(
            f"Output already exists: {output_path}. Pass --overwrite to replace it."
        )

    rows = read_parquet_records(input_path)
    if max_samples is not None:
        rows = rows[:max_samples]

    records = []
    seen_ids: Counter[str] = Counter()
    skipped_non_four_choice = 0
    for row_number, row in enumerate(rows, start=1):
        try:
            record = build_record(row, split=split, row_number=row_number)
        except NonFourChoiceError:
            if fail_on_non_four_choice:
                raise
            skipped_non_four_choice += 1
            continue
        seen_ids[record["id"]] += 1
        if seen_ids[record["id"]] > 1:
            record = {
                **record,
                "id": f"{record['id']}_dup{seen_ids[record['id']]}",
            }
        validate_visibility(record)
        records.append(record)

    if not dry_run:
        output_dir.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    preview = records[0] if records else None
    return {
        "split": split,
        "input_path": str(input_path),
        "output_path": str(output_path),
        "count": len(records),
        "skipped_non_four_choice": skipped_non_four_choice,
        "dry_run": dry_run,
        "preview": preview,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert ARC-Challenge fact/hint parquet files to CPMB JSONL."
    )
    parser.add_argument(
        "--input_dir",
        type=Path,
        required=True,
        help="Directory containing *.with_fact_hint.parquet files.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        required=True,
        help="Directory for arc_challenge_{split}.jsonl outputs.",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=tuple(SPLIT_FILENAMES.keys()),
        default=tuple(SPLIT_FILENAMES.keys()),
    )
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--fail_on_non_four_choice",
        action="store_true",
        help="Raise on 3/5-choice ARC rows instead of dropping them.",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Validate and print previews without writing JSONL files.",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.max_samples is not None and args.max_samples <= 0:
        raise ValueError("--max_samples must be positive when provided.")

    input_dir = args.input_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    summaries = []
    for split in args.splits:
        summary = convert_split(
            input_dir=input_dir,
            output_dir=output_dir,
            split=split,
            max_samples=args.max_samples,
            overwrite=args.overwrite,
            dry_run=args.dry_run,
            fail_on_non_four_choice=args.fail_on_non_four_choice,
        )
        summaries.append(summary)
        preview = summary.get("preview")
        print(
            "[prepare_arc_challenge_fact_hint] "
            f"split={split} count={summary['count']} "
            f"skipped_non_four_choice={summary['skipped_non_four_choice']} "
            f"output={summary['output_path']} "
            f"dry_run={summary['dry_run']}"
        )
        if preview is not None:
            print(
                "[prepare_arc_challenge_fact_hint] preview="
                f"{json.dumps(preview, ensure_ascii=False)[:1200]}"
            )

    print(
        "[prepare_arc_challenge_fact_hint] summary="
        f"{json.dumps(summaries, ensure_ascii=False)}"
    )


if __name__ == "__main__":
    main()
