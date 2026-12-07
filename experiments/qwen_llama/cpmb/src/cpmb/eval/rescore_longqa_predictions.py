from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

try:
    from cpmb.eval.longqa_cleaning import (
        add_metric_sums,
        empty_metric_sums,
        extract_gold_answers,
        score_cleaners,
        summarize_metric_sums,
    )
except ImportError:
    sys.path.append(str(Path(__file__).resolve().parents[2]))
    from cpmb.eval.longqa_cleaning import (
        add_metric_sums,
        empty_metric_sums,
        extract_gold_answers,
        score_cleaners,
        summarize_metric_sums,
    )


def default_output_path(input_path: Path) -> Path:
    if input_path.name.endswith(".jsonl"):
        return input_path.with_name(f"{input_path.stem}.rescored.jsonl")
    return input_path.with_suffix(input_path.suffix + ".rescored")


def default_summary_path(output_path: Path) -> Path:
    if output_path.name.endswith(".jsonl"):
        return output_path.with_name("summary.rescored.json")
    return output_path.with_suffix(output_path.suffix + ".summary.json")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            payload = json.loads(line)
            if not isinstance(payload, dict):
                raise ValueError(f"Expected JSON object at {path}:{line_number}")
            records.append(payload)
    return records


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Offline rescore long QA predictions with all transfer cleaners."
    )
    parser.add_argument("--input_path", type=Path, required=True)
    parser.add_argument("--output_path", type=Path, default=None)
    parser.add_argument("--summary_output_path", type=Path, default=None)
    parser.add_argument("--default_cleaner", type=str, default="c2c_like")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    input_path = args.input_path.expanduser().resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"Input predictions file does not exist: {input_path}")

    output_path = (
        args.output_path.expanduser().resolve()
        if args.output_path is not None
        else default_output_path(input_path)
    )
    summary_output_path = (
        args.summary_output_path.expanduser().resolve()
        if args.summary_output_path is not None
        else default_summary_path(output_path)
    )

    records = read_jsonl(input_path)
    metric_sums = empty_metric_sums()
    invalid_count = 0
    total = 0
    dataset = None
    mode = None

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for record in records:
            raw_prediction = str(
                record.get("raw_prediction")
                if record.get("raw_prediction") is not None
                else record.get("prediction", "")
            )
            gold_answers = extract_gold_answers(record)
            cleaned_predictions, metrics_by_cleaner = score_cleaners(
                raw_prediction,
                gold_answers,
            )
            add_metric_sums(metric_sums, metrics_by_cleaner)
            if not raw_prediction.strip() or record.get("error"):
                invalid_count += 1
            total += 1
            dataset = dataset or record.get("dataset")
            mode = mode or record.get("mode")

            default_metrics = metrics_by_cleaner.get(args.default_cleaner, {})
            rescored_record = {
                **record,
                "raw_prediction": raw_prediction,
                "gold_answers": gold_answers,
                "cleaned_predictions": cleaned_predictions,
                "normalized_prediction": cleaned_predictions["normalized"],
                "metrics_by_cleaner": metrics_by_cleaner,
                "prediction": cleaned_predictions.get(args.default_cleaner, raw_prediction.strip()),
                "em": default_metrics.get("em", 0.0),
                "f1": default_metrics.get("f1", 0.0),
            }
            handle.write(json.dumps(rescored_record, ensure_ascii=False) + "\n")

    metrics_by_cleaner_summary = summarize_metric_sums(metric_sums, total)
    default_metrics = metrics_by_cleaner_summary.get(
        args.default_cleaner,
        {"exact_match": 0.0, "token_f1": 0.0},
    )
    summary = {
        "dataset": dataset,
        "mode": mode,
        "total": total,
        "invalid_count": invalid_count,
        "default_cleaner": args.default_cleaner,
        "exact_match": default_metrics["exact_match"],
        "token_f1": default_metrics["token_f1"],
        "avg_context_tokens": 0.0,
        "avg_generated_tokens": 0.0,
        "metrics_by_cleaner": metrics_by_cleaner_summary,
        "input_path": str(input_path),
        "output_path": str(output_path),
    }
    write_json(summary_output_path, summary)
    print(
        "[rescore_longqa_predictions] summary: "
        + json.dumps(summary, ensure_ascii=False)
    )
    print(f"[rescore_longqa_predictions] predictions written to: {output_path}")
    print(f"[rescore_longqa_predictions] summary written to: {summary_output_path}")


if __name__ == "__main__":
    main()
