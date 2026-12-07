from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Iterable

try:
    from cpmb.data.input_builders import build_openbookqa_receiver_input
    from cpmb.utils.config import ensure_project_dirs, get_project_paths
except ImportError:
    sys.path.append(str(Path(__file__).resolve().parents[2]))
    from cpmb.data.input_builders import build_openbookqa_receiver_input
    from cpmb.utils.config import ensure_project_dirs, get_project_paths


SPLIT_TO_FILE = {
    "train": "train-00000-of-00001.with_fact_hint.parquet",
    "validation": "validation-00000-of-00001.with_fact_hint.parquet",
    "test": "test-00000-of-00001.with_fact_hint.parquet",
}
REQUIRED_FIELDS = {
    "id",
    "question",
    "choices",
    "answerKey",
    "deepseek_fact1",
    "deepseek_hint",
}
DEFAULT_LABELS = ["A", "B", "C", "D"]
NUMERIC_LABEL_MAP = {"1": "A", "2": "B", "3": "C", "4": "D"}


def warn(message: str) -> None:
    print(f"[preprocess_arc_challenge] warning: {message}", file=sys.stderr)


def normalize_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return " ".join(value.split()).strip()
    return str(value).strip()


def as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if hasattr(value, "as_py"):
        value = value.as_py()
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    try:
        import numpy as np

        if isinstance(value, np.ndarray):
            return value.tolist()
    except ImportError:
        pass
    return [value]


def normalize_label(value: Any) -> str:
    label = normalize_text(value).upper()
    return NUMERIC_LABEL_MAP.get(label, label)


def parse_choices(raw_choices: Any) -> list[dict[str, str]]:
    if raw_choices is None:
        return []
    if hasattr(raw_choices, "as_py"):
        raw_choices = raw_choices.as_py()

    if isinstance(raw_choices, dict):
        labels = (
            raw_choices.get("label")
            or raw_choices.get("labels")
            or raw_choices.get("key")
            or raw_choices.get("keys")
        )
        texts = (
            raw_choices.get("text")
            or raw_choices.get("texts")
            or raw_choices.get("choice")
            or raw_choices.get("choices")
        )
        label_list = as_list(labels)
        text_list = as_list(texts)
        if text_list:
            if not label_list or len(label_list) != len(text_list):
                label_list = DEFAULT_LABELS[: len(text_list)]
            return [
                {"label": normalize_label(label), "text": normalize_text(text)}
                for label, text in zip(label_list, text_list)
                if normalize_text(text)
            ]
        if raw_choices.get("items") is not None:
            return parse_choices(raw_choices["items"])

    parsed: list[dict[str, str]] = []
    for index, item in enumerate(as_list(raw_choices)):
        if hasattr(item, "as_py"):
            item = item.as_py()
        default_label = DEFAULT_LABELS[index] if index < len(DEFAULT_LABELS) else str(index + 1)
        if isinstance(item, dict):
            label = normalize_label(
                item.get("label")
                or item.get("key")
                or item.get("answerKey")
                or default_label
            )
            text = normalize_text(item.get("text") or item.get("choice") or item.get("value"))
        else:
            label = normalize_label(default_label)
            text = normalize_text(item)
        if text:
            parsed.append({"label": label, "text": text})
    return parsed


def read_parquet_records(path: Path) -> tuple[list[dict[str, Any]], set[str]]:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ImportError(
            "pyarrow is required to read ARC-Challenge parquet files. "
            "Install project dependencies or run `pip install pyarrow` in your environment."
        ) from exc

    table = pq.read_table(path)
    return [record for record in table.to_pylist() if isinstance(record, dict)], set(
        table.column_names
    )


def build_sender_input(fact1: str) -> str:
    return f"Fact:\n{fact1.strip()}".strip()


def convert_record(
    record: dict[str, Any],
    *,
    split: str,
    line_number: int,
) -> dict[str, Any]:
    sample_id = normalize_text(record.get("id")) or f"arc_challenge_{split}_{line_number}"
    question = normalize_text(record.get("question"))
    choices = parse_choices(record.get("choices"))
    answer = normalize_label(record.get("answerKey") or record.get("answer"))
    fact1 = normalize_text(record.get("deepseek_fact1"))
    deepseek_hint = normalize_text(record.get("deepseek_hint"))

    if answer not in {"A", "B", "C", "D"}:
        warn(f"unexpected answerKey: split={split}, id={sample_id}, answer={answer!r}")
    if not fact1:
        warn(f"empty deepseek_fact1: split={split}, id={sample_id}")

    answer_text = ""
    for choice in choices:
        if normalize_label(choice.get("label")) == answer:
            answer_text = choice.get("text", "")
            break
    if not answer_text:
        warn(f"answer label not found in choices: split={split}, id={sample_id}, answer={answer}")

    sender_input = build_sender_input(fact1)
    receiver_input = build_openbookqa_receiver_input(question, choices)
    return {
        "id": sample_id,
        "sample_id": sample_id,
        "dataset": "arc_challenge",
        "config": "deepseek_fact",
        "split": split,
        "question": question,
        "choices": choices,
        "answer": answer,
        "answerKey": answer,
        "gold": answer,
        "answer_text": answer_text,
        "fact1": fact1,
        "fact": fact1,
        "context": fact1,
        "sender_input": sender_input,
        "receiver_input": receiver_input,
        "meta": {
            "deepseek_fact1": fact1,
            "deepseek_hint": deepseek_hint,
        },
    }


def validate_processed_record(record: dict[str, Any]) -> list[str]:
    issues: list[str] = []
    if not record.get("id"):
        issues.append("missing id")
    if not record.get("question"):
        issues.append("missing question")
    choices = record.get("choices")
    if not isinstance(choices, list) or len(choices) < 2:
        issues.append("choices has fewer than 2 entries")
    if record.get("answer") not in {"A", "B", "C", "D"}:
        issues.append(f"unexpected answer={record.get('answer')!r}")
    if not record.get("answer_text"):
        issues.append("missing answer_text")
    if record.get("fact1") != record.get("meta", {}).get("deepseek_fact1"):
        issues.append("fact1 does not match meta.deepseek_fact1")
    if record.get("meta", {}).get("deepseek_hint") and record.get("meta", {}).get(
        "deepseek_hint"
    ) in str(record.get("fact1", "")):
        issues.append("deepseek_hint appears in fact1")
    return issues


def write_jsonl(records: Iterable[dict[str, Any]], output_path: Path) -> int:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with output_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    return count


def process_split(
    *,
    input_dir: Path,
    output_dir: Path,
    split: str,
    max_samples: int | None,
    overwrite: bool,
) -> int:
    input_path = input_dir / SPLIT_TO_FILE[split]
    output_path = output_dir / f"arc_challenge_{split}.jsonl"
    if not input_path.is_file():
        raise FileNotFoundError(f"Missing ARC-Challenge parquet for split={split}: {input_path}")
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"Output exists; pass --overwrite to replace it: {output_path}")

    raw_records, columns = read_parquet_records(input_path)
    missing_fields = sorted(REQUIRED_FIELDS - columns)
    if missing_fields:
        raise ValueError(f"Missing required columns in {input_path}: {missing_fields}")

    processed = [
        convert_record(record, split=split, line_number=index)
        for index, record in enumerate(raw_records, start=1)
    ]
    if max_samples is not None:
        processed = processed[:max_samples]
    written = write_jsonl(processed, output_path)

    issue_counts: dict[str, int] = {}
    for record in processed:
        for issue in validate_processed_record(record):
            issue_counts[issue] = issue_counts.get(issue, 0) + 1
    print(f"[preprocess_arc_challenge] split={split} input={input_path}")
    print(f"[preprocess_arc_challenge] split={split} output={output_path}")
    print(f"[preprocess_arc_challenge] split={split} samples={written}")
    print(
        "[preprocess_arc_challenge] "
        f"split={split} field_check={json.dumps(issue_counts, ensure_ascii=False)}"
    )
    if processed:
        print(
            "[preprocess_arc_challenge] "
            f"split={split} preview={json.dumps(processed[0], ensure_ascii=False)[:1200]}"
        )
    return written


def build_arg_parser() -> argparse.ArgumentParser:
    paths = get_project_paths()
    parser = argparse.ArgumentParser(
        description="Preprocess local ARC-Challenge parquet files with DeepSeek facts."
    )
    parser.add_argument(
        "--input_dir",
        type=Path,
        default=paths.data.raw / "arc_challenge" / "deepseek_fact",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=paths.data.processed / "arc_challenge" / "deepseek_fact",
    )
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=tuple(SPLIT_TO_FILE.keys()),
        default=["train", "validation", "test"],
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> None:
    ensure_project_dirs()
    args = build_arg_parser().parse_args()
    if args.max_samples is not None and args.max_samples <= 0:
        raise ValueError("--max_samples must be positive when provided.")
    input_dir = args.input_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    total = 0
    for split in args.splits:
        total += process_split(
            input_dir=input_dir,
            output_dir=output_dir,
            split=split,
            max_samples=args.max_samples,
            overwrite=args.overwrite,
        )
    print(f"[preprocess_arc_challenge] done total_samples={total}")


if __name__ == "__main__":
    main()
