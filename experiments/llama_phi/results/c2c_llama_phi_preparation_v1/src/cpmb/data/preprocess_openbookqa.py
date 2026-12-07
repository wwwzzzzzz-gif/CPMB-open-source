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
    "train": "train-00000-of-00001.parquet",
    "validation": "validation-00000-of-00001.parquet",
    "test": "test-00000-of-00001.parquet",
}
SPLIT_TO_JSONL_FILE = {
    "train": "train.jsonl",
    "validation": "validation.jsonl",
    "test": "test.jsonl",
}
DEFAULT_LABELS = ["A", "B", "C", "D"]


def warn(message: str) -> None:
    print(f"[preprocess_openbookqa] warning: {message}", file=sys.stderr)


def normalize_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return " ".join(value.split()).strip()
    return str(value).strip()


def as_list(value: Any) -> list[Any]:
    if value is None:
        return []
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
    return normalize_text(value).upper()


def parse_choices(raw_choices: Any) -> list[dict[str, str]]:
    """
    Normalize HF OpenBookQA choice payloads across pyarrow/pandas object shapes.
    Expected official shape is dict-like with parallel `label` and `text` arrays.
    """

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

        items = raw_choices.get("items")
        if items is not None:
            return parse_choices(items)

    parsed: list[dict[str, str]] = []
    for index, item in enumerate(as_list(raw_choices)):
        if hasattr(item, "as_py"):
            item = item.as_py()
        if isinstance(item, dict):
            default_label = DEFAULT_LABELS[index] if index < len(DEFAULT_LABELS) else str(index)
            label = normalize_label(
                item.get("label")
                or item.get("key")
                or item.get("answerKey")
                or default_label
            )
            text = normalize_text(
                item.get("text")
                or item.get("choice")
                or item.get("value")
            )
        else:
            label = DEFAULT_LABELS[index] if index < len(DEFAULT_LABELS) else str(index)
            text = normalize_text(item)
        if text:
            parsed.append({"label": label, "text": text})
    return parsed


def read_parquet_records(path: Path) -> list[dict[str, Any]]:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ImportError(
            "pyarrow is required to read OpenBookQA parquet files. "
            "Install project dependencies or run `pip install pyarrow` in your environment."
        ) from exc

    table = pq.read_table(path)
    return [record for record in table.to_pylist() if isinstance(record, dict)]


def read_jsonl_records(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            if not isinstance(record, dict):
                raise ValueError(f"Expected JSON object at {path}:{line_number}")
            records.append(record)
    return records


def build_sender_input(fact1: str) -> str:
    return f"Fact:\n{fact1.strip()}"


def convert_record(
    record: dict[str, Any],
    *,
    split: str,
    line_number: int,
) -> dict[str, Any]:
    sample_id = normalize_text(record.get("id")) or f"openbookqa_{split}_{line_number}"
    question = normalize_text(record.get("question_stem") or record.get("question"))
    fact1 = normalize_text(record.get("fact1"))
    if not fact1:
        warn(f"empty fact1: split={split}, id={sample_id}")
    choices = parse_choices(record.get("choices"))
    answer = normalize_label(record.get("answerKey") or record.get("answer"))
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
        "dataset": "openbookqa",
        "config": "additional",
        "split": split,
        "question": question,
        "choices": choices,
        "answer": answer,
        "answer_text": answer_text,
        "sender_input": sender_input,
        "receiver_input": receiver_input,
        "meta": {
            "fact1": fact1,
            "humanScore": record.get("humanScore"),
            "clarity": record.get("clarity"),
            "turkIdAnonymized": record.get("turkIdAnonymized"),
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
    if "answer" in str(record.get("sender_input", "")).lower():
        issues.append("sender_input may contain answer marker")
    if record.get("answer_text") and record.get("answer_text") in str(record.get("receiver_input", "")):
        # The answer text is expected to appear as one of the choices.
        pass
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
    parquet_path = input_dir / SPLIT_TO_FILE[split]
    jsonl_path = input_dir / SPLIT_TO_JSONL_FILE[split]
    input_path = parquet_path if parquet_path.is_file() else jsonl_path
    output_path = output_dir / f"openbookqa_{split}.jsonl"
    if not input_path.is_file():
        raise FileNotFoundError(
            f"Missing OpenBookQA input for split={split}; checked "
            f"{parquet_path} and {jsonl_path}"
        )
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"Output exists; pass --overwrite to replace it: {output_path}")

    raw_records = (
        read_parquet_records(input_path)
        if input_path.suffix == ".parquet"
        else read_jsonl_records(input_path)
    )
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
    print(f"[preprocess_openbookqa] split={split} input={input_path}")
    print(f"[preprocess_openbookqa] split={split} output={output_path}")
    print(f"[preprocess_openbookqa] split={split} samples={written}")
    print(
        "[preprocess_openbookqa] "
        f"split={split} field_check={json.dumps(issue_counts, ensure_ascii=False)}"
    )
    if processed:
        print(
            "[preprocess_openbookqa] "
            f"split={split} preview={json.dumps(processed[0], ensure_ascii=False)[:1200]}"
        )
    return written


def build_arg_parser() -> argparse.ArgumentParser:
    paths = get_project_paths()
    parser = argparse.ArgumentParser(
        description="Preprocess local allenai/openbookqa additional parquet or JSONL files."
    )
    parser.add_argument(
        "--input_dir",
        type=Path,
        default=paths.data.raw / "openbookqa" / "additional",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=paths.data.processed / "openbookqa" / "additional",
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
    print(f"[preprocess_openbookqa] done total_samples={total}")


if __name__ == "__main__":
    main()
