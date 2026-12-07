from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any, Callable

try:
    from cpmb.utils.config import get_project_paths
except ImportError:
    sys.path.append(str(Path(__file__).resolve().parents[2]))
    from cpmb.utils.config import get_project_paths


FIELD_NAMES = ("question", "context", "answer")


@dataclass(frozen=True)
class FieldStats:
    field_name: str
    count: int
    minimum: int
    maximum: int
    mean_value: float
    p50: float
    p90: float
    p95: float
    missing_count: int


def build_arg_parser() -> argparse.ArgumentParser:
    paths = get_project_paths()
    default_input = paths.data.splits / "qasper_train_small.jsonl"
    fallback_input = paths.data.processed / "qasper" / "qasper_train.jsonl"

    parser = argparse.ArgumentParser(
        description="Compute character-length statistics for Qasper JSONL fields."
    )
    parser.add_argument(
        "--input_path",
        type=Path,
        default=default_input if default_input.exists() else fallback_input,
        help="Path to a processed JSONL file or a small split JSONL file.",
    )
    parser.add_argument(
        "--pretty",
        action="store_true",
        help="Print a more structured, aligned report.",
    )
    return parser


def as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def compute_character_length(text: str) -> int:
    return len(text)


def percentile(values: list[int], q: float) -> float:
    if not values:
        return 0.0

    sorted_values = sorted(values)
    if len(sorted_values) == 1:
        return float(sorted_values[0])

    position = (len(sorted_values) - 1) * q
    lower_index = math.floor(position)
    upper_index = math.ceil(position)

    if lower_index == upper_index:
        return float(sorted_values[lower_index])

    lower_value = sorted_values[lower_index]
    upper_value = sorted_values[upper_index]
    weight = position - lower_index
    return lower_value + (upper_value - lower_value) * weight


def load_jsonl_records(path: Path) -> tuple[list[dict[str, Any]], int]:
    records: list[dict[str, Any]] = []
    skipped_lines = 0

    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                skipped_lines += 1
                print(
                    f"[check_lengths] warning: skip invalid JSON at "
                    f"{path}:{line_number}"
                )
                continue

            if not isinstance(record, dict):
                skipped_lines += 1
                print(
                    f"[check_lengths] warning: skip non-object record at "
                    f"{path}:{line_number}"
                )
                continue

            records.append(record)

    return records, skipped_lines


def summarize_field(
    records: list[dict[str, Any]],
    field_name: str,
    length_fn: Callable[[str], int],
) -> FieldStats:
    lengths: list[int] = []
    missing_count = 0

    for record in records:
        if field_name not in record or record.get(field_name) is None:
            missing_count += 1

        text = as_text(record.get(field_name))
        lengths.append(length_fn(text))

    if not lengths:
        return FieldStats(
            field_name=field_name,
            count=0,
            minimum=0,
            maximum=0,
            mean_value=0.0,
            p50=0.0,
            p90=0.0,
            p95=0.0,
            missing_count=missing_count,
        )

    return FieldStats(
        field_name=field_name,
        count=len(lengths),
        minimum=min(lengths),
        maximum=max(lengths),
        mean_value=mean(lengths),
        p50=percentile(lengths, 0.50),
        p90=percentile(lengths, 0.90),
        p95=percentile(lengths, 0.95),
        missing_count=missing_count,
    )


def print_plain_report(input_path: Path, stats: list[FieldStats], skipped_lines: int) -> None:
    print(f"[check_lengths] input: {input_path}")
    print("[check_lengths] length mode: character count")
    print(f"[check_lengths] valid records: {stats[0].count if stats else 0}")
    print(f"[check_lengths] skipped lines: {skipped_lines}")

    for field_stat in stats:
        print(
            "[check_lengths] "
            f"{field_stat.field_name}: count={field_stat.count}, "
            f"min={field_stat.minimum}, max={field_stat.maximum}, "
            f"mean={field_stat.mean_value:.2f}, p50={field_stat.p50:.2f}, "
            f"p90={field_stat.p90:.2f}, p95={field_stat.p95:.2f}, "
            f"missing={field_stat.missing_count}"
        )


def print_pretty_report(input_path: Path, stats: list[FieldStats], skipped_lines: int) -> None:
    print(f"Input File : {input_path}")
    print("Length Mode: characters")
    print(f"Records    : {stats[0].count if stats else 0}")
    print(f"Skipped    : {skipped_lines}")
    print("")
    print(
        f"{'field':<12} {'count':>8} {'min':>8} {'max':>8} {'mean':>10} "
        f"{'p50':>10} {'p90':>10} {'p95':>10} {'missing':>10}"
    )
    print("-" * 90)

    for field_stat in stats:
        print(
            f"{field_stat.field_name:<12} "
            f"{field_stat.count:>8d} "
            f"{field_stat.minimum:>8d} "
            f"{field_stat.maximum:>8d} "
            f"{field_stat.mean_value:>10.2f} "
            f"{field_stat.p50:>10.2f} "
            f"{field_stat.p90:>10.2f} "
            f"{field_stat.p95:>10.2f} "
            f"{field_stat.missing_count:>10d}"
        )


def main() -> None:
    args = build_arg_parser().parse_args()
    input_path = args.input_path.expanduser().resolve()

    if not input_path.is_file():
        raise FileNotFoundError(f"Input file does not exist: {input_path}")

    records, skipped_lines = load_jsonl_records(input_path)
    stats: list[FieldStats] = []
    for field_name in FIELD_NAMES:
        stats.append(
            summarize_field(
                records=records,
                field_name=field_name,
                length_fn=compute_character_length,
            )
        )

    if args.pretty:
        print_pretty_report(input_path=input_path, stats=stats, skipped_lines=skipped_lines)
    else:
        print_plain_report(input_path=input_path, stats=stats, skipped_lines=skipped_lines)


if __name__ == "__main__":
    main()
