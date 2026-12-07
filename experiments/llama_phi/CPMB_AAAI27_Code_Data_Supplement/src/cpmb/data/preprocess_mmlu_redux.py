from __future__ import annotations

import argparse
import ast
import json
import sys
from collections import Counter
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
    "train": "train.parquet",
    "validation": "validation.parquet",
    "test": "test.parquet",
}
REQUIRED_FIELDS = {
    "subject",
    "question",
    "choices",
    "answer",
    "deepseek_fact1",
}
DEFAULT_LABELS = ["A", "B", "C", "D"]
INDEX_TO_LABEL = {0: "A", 1: "B", 2: "C", 3: "D"}
NUMERIC_LABEL_MAP = {
    "0": "A",
    "1": "B",
    "2": "C",
    "3": "D",
}
LETTER_LABELS = {"A", "B", "C", "D"}


class BadRecordError(ValueError):
    pass


def normalize_text(value: Any) -> str:
    if value is None:
        return ""
    try:
        import pandas as pd

        if pd.isna(value):
            return ""
    except (ImportError, TypeError, ValueError):
        pass
    if isinstance(value, str):
        return " ".join(value.split()).strip()
    return str(value).strip()


def raw_meta_value(value: Any) -> Any:
    if value is None:
        return None
    try:
        import pandas as pd

        if pd.isna(value):
            return None
    except (ImportError, TypeError, ValueError):
        pass
    if hasattr(value, "as_py"):
        value = value.as_py()
    try:
        import numpy as np

        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, np.ndarray):
            return value.tolist()
    except ImportError:
        pass
    return value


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
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            try:
                parsed = ast.literal_eval(stripped)
            except (SyntaxError, ValueError):
                parsed = None
            if isinstance(parsed, (list, tuple)):
                return list(parsed)
    return [value]


def parse_choices(raw_choices: Any) -> list[dict[str, str]]:
    choices: list[dict[str, str]] = []
    for index, item in enumerate(as_list(raw_choices)):
        if hasattr(item, "as_py"):
            item = item.as_py()
        default_label = DEFAULT_LABELS[index] if index < len(DEFAULT_LABELS) else str(index)
        if isinstance(item, dict):
            text = normalize_text(item.get("text") or item.get("choice") or item.get("value"))
            label = normalize_answer_label(item.get("label") or item.get("key") or default_label)
        else:
            text = normalize_text(item)
            label = DEFAULT_LABELS[index] if index < len(DEFAULT_LABELS) else normalize_text(index)
        if text:
            choices.append({"label": label, "text": text})
    if len(choices) == 4:
        return [
            {"label": DEFAULT_LABELS[index], "text": choice["text"]}
            for index, choice in enumerate(choices)
        ]
    return choices


def normalize_answer_label(value: Any) -> str:
    if value is None:
        return ""
    if hasattr(value, "as_py"):
        value = value.as_py()
    try:
        import numpy as np

        if isinstance(value, np.generic):
            value = value.item()
    except ImportError:
        pass
    if isinstance(value, bool):
        return ""
    if isinstance(value, int):
        return INDEX_TO_LABEL.get(value, "")
    if isinstance(value, float) and value.is_integer():
        return INDEX_TO_LABEL.get(int(value), "")
    text = normalize_text(value).upper()
    if text in LETTER_LABELS:
        return text
    return NUMERIC_LABEL_MAP.get(text, "")


def read_parquet_records(path: Path) -> tuple[list[dict[str, Any]], set[str]]:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ImportError(
            "pyarrow is required to read MMLU-Redux parquet files. "
            "Install project dependencies or run `pip install pyarrow` in your environment."
        ) from exc

    table = pq.read_table(path)
    return [record for record in table.to_pylist() if isinstance(record, dict)], set(
        table.column_names
    )


def build_sender_input(fact1: str) -> str:
    return f"Fact:\n{fact1.strip()}".strip()


def choose_gold_label(record: dict[str, Any]) -> tuple[str, str]:
    correct_label = normalize_answer_label(record.get("correct_answer"))
    if correct_label:
        return correct_label, "correct_answer"
    return normalize_answer_label(record.get("answer")), "answer"


def convert_record(
    record: dict[str, Any],
    *,
    split: str,
    row_index: int,
) -> dict[str, Any]:
    sample_id = normalize_text(record.get("id")) or f"mmlu_redux_{split}_{row_index}"
    subject = normalize_text(record.get("subject"))
    question = normalize_text(record.get("question"))
    choices = parse_choices(record.get("choices"))
    gold, gold_source = choose_gold_label(record)
    fact1 = normalize_text(record.get("deepseek_fact1"))
    deepseek_hint = normalize_text(record.get("deepseek_hint"))

    answer_text = ""
    for choice in choices:
        if choice.get("label") == gold:
            answer_text = choice.get("text", "")
            break

    sender_input = build_sender_input(fact1)
    receiver_input = build_openbookqa_receiver_input(question, choices)
    processed = {
        "id": sample_id,
        "sample_id": sample_id,
        "dataset": "mmlu_redux",
        "config": "deepseek_fact",
        "split": split,
        "subject": subject,
        "question": question,
        "choices": choices,
        "answer": gold,
        "gold": gold,
        "answer_text": answer_text,
        "fact1": fact1,
        "fact": fact1,
        "context": fact1,
        "sender_input": sender_input,
        "receiver_input": receiver_input,
        "meta": {
            "subject": subject,
            "error_type": normalize_text(record.get("error_type")),
            "source": normalize_text(record.get("source")),
            "potential_reason": normalize_text(record.get("potential_reason")),
            "deepseek_fact1": fact1,
            "deepseek_hint": deepseek_hint,
            "original_answer": raw_meta_value(record.get("answer")),
            "correct_answer": raw_meta_value(record.get("correct_answer")),
            "gold_source": gold_source,
        },
    }
    issues = validate_processed_record(processed)
    if issues:
        raise BadRecordError(
            f"invalid record split={split} id={sample_id}: {', '.join(issues)}"
        )
    return processed


def validate_processed_record(record: dict[str, Any]) -> list[str]:
    issues: list[str] = []
    if not record.get("question"):
        issues.append("missing question")
    choices = record.get("choices")
    if not isinstance(choices, list) or len(choices) != 4:
        issues.append("choices must have exactly 4 entries")
    else:
        labels = [choice.get("label") for choice in choices if isinstance(choice, dict)]
        texts = [choice.get("text") for choice in choices if isinstance(choice, dict)]
        if labels != DEFAULT_LABELS:
            issues.append(f"choices labels must be A/B/C/D, got {labels!r}")
        if any(not normalize_text(text) for text in texts):
            issues.append("choices contain empty text")
    if record.get("gold") not in LETTER_LABELS:
        issues.append(f"unexpected gold={record.get('gold')!r}")
    if record.get("answer") != record.get("gold"):
        issues.append("answer does not match gold")
    if not record.get("answer_text"):
        issues.append("gold label not found in choices")
    if not record.get("fact1"):
        issues.append("missing deepseek_fact1")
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
    skip_bad: bool,
) -> dict[str, Any]:
    input_path = input_dir / SPLIT_TO_FILE[split]
    output_path = output_dir / f"mmlu_redux_{split}.jsonl"
    if not input_path.is_file():
        raise FileNotFoundError(f"Missing MMLU-Redux parquet for split={split}: {input_path}")
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"Output exists; pass --overwrite to replace it: {output_path}")

    raw_records, columns = read_parquet_records(input_path)
    missing_fields = sorted(REQUIRED_FIELDS - columns)
    if missing_fields:
        raise ValueError(f"Missing required columns in {input_path}: {missing_fields}")

    processed: list[dict[str, Any]] = []
    skipped = 0
    for row_index, record in enumerate(raw_records):
        if max_samples is not None and len(processed) >= max_samples:
            break
        try:
            processed.append(convert_record(record, split=split, row_index=row_index))
        except BadRecordError:
            if not skip_bad:
                raise
            skipped += 1

    written = write_jsonl(processed, output_path)
    gold_counts = Counter(record["gold"] for record in processed)
    subjects = {record.get("subject", "") for record in processed if record.get("subject")}
    correct_answer_overrides = sum(
        1 for record in processed if record.get("meta", {}).get("gold_source") == "correct_answer"
    )
    summary = {
        "split": split,
        "input": str(input_path),
        "output": str(output_path),
        "total": written,
        "skipped": skipped,
        "gold_distribution": dict(sorted(gold_counts.items())),
        "subject_count": len(subjects),
        "correct_answer_overrides": correct_answer_overrides,
    }
    print(f"[preprocess_mmlu_redux] split={split} input={input_path}")
    print(f"[preprocess_mmlu_redux] split={split} output={output_path}")
    print(f"[preprocess_mmlu_redux] split={split} summary={json.dumps(summary, ensure_ascii=False)}")
    if processed:
        print(
            "[preprocess_mmlu_redux] "
            f"split={split} preview={json.dumps(processed[0], ensure_ascii=False)[:1600]}"
        )
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    paths = get_project_paths()
    parser = argparse.ArgumentParser(
        description="Preprocess local MMLU-Redux DeepSeek fact parquet files."
    )
    parser.add_argument(
        "--input_dir",
        type=Path,
        default=paths.data.raw / "mmlu_redux" / "deepseek_fact",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=paths.data.processed / "mmlu_redux" / "deepseek_fact",
    )
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=tuple(SPLIT_TO_FILE.keys()),
        default=["train", "validation", "test"],
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--skip_bad", action="store_true")
    return parser


def main() -> None:
    ensure_project_dirs()
    args = build_arg_parser().parse_args()
    if args.max_samples is not None and args.max_samples <= 0:
        raise ValueError("--max_samples must be positive when provided.")
    input_dir = args.input_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    summaries = []
    for split in args.splits:
        summaries.append(
            process_split(
                input_dir=input_dir,
                output_dir=output_dir,
                split=split,
                max_samples=args.max_samples,
                overwrite=args.overwrite,
                skip_bad=args.skip_bad,
            )
        )
    total = sum(int(summary["total"]) for summary in summaries)
    skipped = sum(int(summary["skipped"]) for summary in summaries)
    print(f"[preprocess_mmlu_redux] done total_samples={total} skipped={skipped}")


if __name__ == "__main__":
    main()
