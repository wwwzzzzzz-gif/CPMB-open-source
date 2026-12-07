from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any

try:
    from cpmb.utils.config import get_project_paths
except ImportError:
    sys.path.append(str(Path(__file__).resolve().parents[2]))
    from cpmb.utils.config import get_project_paths


DEFAULT_TOKENIZER_NAME = "meta-llama/Llama-3.1-8B-Instruct"
METRIC_ORDER = (
    "question_tokens",
    "context_tokens",
    "question_plus_context_tokens",
    "answer_tokens",
)


@dataclass(frozen=True)
class TokenMetricStats:
    metric_name: str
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
        description="Compute tokenizer-based length statistics for Qasper JSONL files."
    )
    parser.add_argument(
        "--input_path",
        type=Path,
        default=default_input if default_input.exists() else fallback_input,
        help="Input JSONL path. Defaults to train_small if present, else full train.",
    )
    parser.add_argument(
        "--tokenizer_name",
        type=str,
        default=DEFAULT_TOKENIZER_NAME,
        help="Hugging Face tokenizer name or local tokenizer path.",
    )
    parser.add_argument(
        "--pretty",
        action="store_true",
        help="Print a more structured report.",
    )
    parser.add_argument(
        "--max_records",
        type=int,
        default=None,
        help="Only analyze the first N valid records.",
    )
    return parser


def load_tokenizer(tokenizer_name: str) -> Any:
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise ImportError(
            "transformers is required for tokenizer length statistics."
        ) from exc

    try:
        # `trust_remote_code=True` keeps the CLI compatible with tokenizers
        # that ship custom code, including some MPT-family checkpoints.
        return AutoTokenizer.from_pretrained(
            tokenizer_name,
            use_fast=True,
            trust_remote_code=True,
        )
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load tokenizer `{tokenizer_name}`. "
            "Ensure the tokenizer exists, dependencies are installed, and "
            "Hugging Face access/auth is available if the repo is gated."
        ) from exc


def as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def build_question_context_text(question: str, context: str) -> str:
    question = question.strip()
    context = context.strip()

    if question and context:
        # Keep a minimal separator and avoid assuming a chat template at
        # the data-tool stage. Truncation uses the same composition rule.
        return f"{question}\n\n{context}"
    return question or context


def count_tokens(tokenizer: Any, text: str) -> int:
    return len(tokenizer.encode(text, add_special_tokens=False))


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


def load_jsonl_records(path: Path, max_records: int | None) -> tuple[list[dict[str, Any]], int]:
    records: list[dict[str, Any]] = []
    skipped_lines = 0

    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            if max_records is not None and len(records) >= max_records:
                break

            line = raw_line.strip()
            if not line:
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                skipped_lines += 1
                print(
                    f"[token_length_stats] warning: skip invalid JSON at "
                    f"{path}:{line_number}"
                )
                continue

            if not isinstance(record, dict):
                skipped_lines += 1
                print(
                    f"[token_length_stats] warning: skip non-object record at "
                    f"{path}:{line_number}"
                )
                continue

            records.append(record)

    return records, skipped_lines


def collect_metric_values(records: list[dict[str, Any]], tokenizer: Any) -> dict[str, Any]:
    values: dict[str, list[int]] = {metric_name: [] for metric_name in METRIC_ORDER}
    missing_counts = {
        "question_tokens": 0,
        "context_tokens": 0,
        "question_plus_context_tokens": 0,
        "answer_tokens": 0,
    }

    for record in records:
        question_missing = "question" not in record or record.get("question") is None
        context_missing = "context" not in record or record.get("context") is None
        answer_missing = "answer" not in record or record.get("answer") is None

        if question_missing:
            missing_counts["question_tokens"] += 1
        if context_missing:
            missing_counts["context_tokens"] += 1
        if question_missing or context_missing:
            missing_counts["question_plus_context_tokens"] += 1
        if answer_missing:
            missing_counts["answer_tokens"] += 1

        question = as_text(record.get("question"))
        context = as_text(record.get("context"))
        answer = as_text(record.get("answer"))

        values["question_tokens"].append(count_tokens(tokenizer, question))
        values["context_tokens"].append(count_tokens(tokenizer, context))
        values["question_plus_context_tokens"].append(
            count_tokens(tokenizer, build_question_context_text(question, context))
        )
        values["answer_tokens"].append(count_tokens(tokenizer, answer))

    return {"values": values, "missing_counts": missing_counts}


def summarize_metric(
    metric_name: str,
    metric_values: list[int],
    missing_count: int,
) -> TokenMetricStats:
    if not metric_values:
        return TokenMetricStats(
            metric_name=metric_name,
            count=0,
            minimum=0,
            maximum=0,
            mean_value=0.0,
            p50=0.0,
            p90=0.0,
            p95=0.0,
            missing_count=missing_count,
        )

    return TokenMetricStats(
        metric_name=metric_name,
        count=len(metric_values),
        minimum=min(metric_values),
        maximum=max(metric_values),
        mean_value=mean(metric_values),
        p50=percentile(metric_values, 0.50),
        p90=percentile(metric_values, 0.90),
        p95=percentile(metric_values, 0.95),
        missing_count=missing_count,
    )


def print_plain_report(
    input_path: Path,
    tokenizer_name: str,
    stats: list[TokenMetricStats],
    skipped_lines: int,
) -> None:
    print(f"[token_length_stats] input: {input_path}")
    print(f"[token_length_stats] tokenizer: {tokenizer_name}")
    print(f"[token_length_stats] valid records: {stats[0].count if stats else 0}")
    print(f"[token_length_stats] skipped lines: {skipped_lines}")

    for metric in stats:
        print(
            "[token_length_stats] "
            f"{metric.metric_name}: count={metric.count}, "
            f"min={metric.minimum}, max={metric.maximum}, "
            f"mean={metric.mean_value:.2f}, p50={metric.p50:.2f}, "
            f"p90={metric.p90:.2f}, p95={metric.p95:.2f}, "
            f"missing={metric.missing_count}"
        )


def print_pretty_report(
    input_path: Path,
    tokenizer_name: str,
    stats: list[TokenMetricStats],
    skipped_lines: int,
) -> None:
    print(f"Input File : {input_path}")
    print(f"Tokenizer  : {tokenizer_name}")
    print(f"Records    : {stats[0].count if stats else 0}")
    print(f"Skipped    : {skipped_lines}")
    print("")
    print(
        f"{'metric':<28} {'count':>8} {'min':>8} {'max':>8} {'mean':>10} "
        f"{'p50':>10} {'p90':>10} {'p95':>10} {'missing':>10}"
    )
    print("-" * 108)

    for metric in stats:
        print(
            f"{metric.metric_name:<28} "
            f"{metric.count:>8d} "
            f"{metric.minimum:>8d} "
            f"{metric.maximum:>8d} "
            f"{metric.mean_value:>10.2f} "
            f"{metric.p50:>10.2f} "
            f"{metric.p90:>10.2f} "
            f"{metric.p95:>10.2f} "
            f"{metric.missing_count:>10d}"
        )


def main() -> None:
    args = build_arg_parser().parse_args()
    input_path = args.input_path.expanduser().resolve()

    if not input_path.is_file():
        raise FileNotFoundError(f"Input file does not exist: {input_path}")

    if args.max_records is not None and args.max_records <= 0:
        raise ValueError("--max_records must be a positive integer.")

    tokenizer = load_tokenizer(args.tokenizer_name)
    records, skipped_lines = load_jsonl_records(input_path, args.max_records)
    collected = collect_metric_values(records, tokenizer)

    stats = [
        summarize_metric(
            metric_name=metric_name,
            metric_values=collected["values"][metric_name],
            missing_count=collected["missing_counts"][metric_name],
        )
        for metric_name in METRIC_ORDER
    ]

    if args.pretty:
        print_pretty_report(input_path, args.tokenizer_name, stats, skipped_lines)
    else:
        print_plain_report(input_path, args.tokenizer_name, stats, skipped_lines)


if __name__ == "__main__":
    main()
