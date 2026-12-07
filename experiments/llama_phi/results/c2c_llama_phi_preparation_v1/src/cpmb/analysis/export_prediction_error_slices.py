from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any

try:
    from cpmb.eval.metrics import score_prediction
except ImportError:
    sys.path.append(str(Path(__file__).resolve().parents[2]))
    from cpmb.eval.metrics import score_prediction


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export lightweight high/low-F1 slices for CPMB prediction JSONL files."
    )
    parser.add_argument(
        "--input_path",
        type=Path,
        required=True,
        help="A predictions.jsonl file or an eval output directory.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=None,
        help="Directory for CSV/JSON/Markdown exports. Defaults to <eval_dir>/error_slices.",
    )
    parser.add_argument("--top_k", type=int, default=50)
    return parser


def resolve_prediction_paths(input_path: Path) -> list[Path]:
    path = input_path.expanduser().resolve()
    if path.is_file():
        return [path]
    if not path.is_dir():
        raise FileNotFoundError(f"Input path does not exist: {path}")

    preferred = [
        path / "predictions.jsonl",
        path / "cpmb_eval_predictions.jsonl",
    ]
    for candidate in preferred:
        if candidate.is_file():
            return [candidate]

    candidates = [
        candidate
        for candidate in sorted(path.rglob("*.jsonl"))
        if "prediction" in candidate.name.lower()
    ]
    if candidates:
        return candidates
    return sorted(path.rglob("*.jsonl"))


def default_output_dir(input_path: Path) -> Path:
    path = input_path.expanduser().resolve()
    if path.is_file():
        return path.parent / "error_slices"
    return path / "error_slices"


def first_present(record: dict[str, Any], keys: list[str]) -> Any:
    for key in keys:
        value = record.get(key)
        if value not in (None, ""):
            return value
    return ""


def stringify_answer(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return " | ".join(stringify_answer(item) for item in value)
    if isinstance(value, dict):
        for key in ("answer", "text", "gold_answer"):
            if key in value:
                return stringify_answer(value[key])
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return str(value)


def safe_float(value: Any) -> float | None:
    if value in (None, "") or isinstance(value, bool):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def token_len(text: str) -> int:
    return len(text.split())


def load_records(prediction_paths: list[Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in prediction_paths:
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    raw_record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(raw_record, dict):
                    continue
                prediction = stringify_answer(
                    first_present(raw_record, ["prediction", "predicted_answer", "answer"])
                )
                gold_answer = stringify_answer(
                    first_present(raw_record, ["gold_answer", "gold", "answers", "reference"])
                )
                f1 = safe_float(raw_record.get("f1"))
                exact_match = safe_float(raw_record.get("exact_match"))
                if f1 is None or exact_match is None:
                    metrics = score_prediction(prediction, gold_answer)
                    f1 = metrics.f1 if f1 is None else f1
                    exact_match = metrics.exact_match if exact_match is None else exact_match
                row = {
                    "id": first_present(raw_record, ["id", "sample_id", "qid"]),
                    "source_path": str(path),
                    "source_line": line_number,
                    "question": stringify_answer(first_present(raw_record, ["question", "query"])),
                    "prediction": prediction,
                    "gold_answer": gold_answer,
                    "exact_match": float(exact_match or 0.0),
                    "f1": float(f1 or 0.0),
                    "prediction_char_len": len(prediction),
                    "gold_char_len": len(gold_answer),
                    "prediction_token_len": token_len(prediction),
                    "gold_token_len": token_len(gold_answer),
                }
                row["length_ratio_pred_to_gold"] = (
                    float(row["prediction_token_len"]) / float(row["gold_token_len"])
                    if row["gold_token_len"]
                    else None
                )
                rows.append(row)
    return rows


def percentile(sorted_values: list[float], q: float) -> float | None:
    if not sorted_values:
        return None
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    position = (len(sorted_values) - 1) * q
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return float(sorted_values[lower])
    weight = position - lower
    return float(sorted_values[lower] * (1 - weight) + sorted_values[upper] * weight)


def summarize_lengths(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for field in [
        "prediction_char_len",
        "gold_char_len",
        "prediction_token_len",
        "gold_token_len",
        "length_ratio_pred_to_gold",
    ]:
        values = [safe_float(row.get(field)) for row in rows]
        filtered = sorted(value for value in values if value is not None)
        if not filtered:
            summary[field] = {"count": 0}
            continue
        summary[field] = {
            "count": len(filtered),
            "min": float(filtered[0]),
            "p25": percentile(filtered, 0.25),
            "mean": float(statistics.mean(filtered)),
            "median": percentile(filtered, 0.50),
            "p75": percentile(filtered, 0.75),
            "max": float(filtered[-1]),
        }
    return summary


def build_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(rows)
    if not total:
        return {
            "count": 0,
            "length_stats": {},
        }
    exact_count = sum(1 for row in rows if safe_float(row.get("exact_match")) == 1.0)
    partial_count = sum(
        1
        for row in rows
        if safe_float(row.get("exact_match")) == 0.0
        and (safe_float(row.get("f1")) or 0.0) > 0.0
    )
    zero_overlap_count = sum(1 for row in rows if (safe_float(row.get("f1")) or 0.0) == 0.0)
    empty_prediction_count = sum(1 for row in rows if not str(row.get("prediction") or "").strip())
    em0_count = total - exact_count
    return {
        "count": total,
        "mean_f1": float(statistics.mean(float(row["f1"]) for row in rows)),
        "exact_match_rate": exact_count / total,
        "exact_match_0_f1_gt_0_ratio": partial_count / total,
        "exact_match_0_f1_gt_0_ratio_among_em0": partial_count / em0_count if em0_count else 0.0,
        "zero_overlap_ratio": zero_overlap_count / total,
        "empty_prediction_ratio": empty_prediction_count / total,
        "length_stats": summarize_lengths(rows),
        "counts": {
            "exact": exact_count,
            "partial_non_exact": partial_count,
            "zero_overlap": zero_overlap_count,
            "empty_prediction": empty_prediction_count,
        },
    }


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fieldnames})


def format_float(value: Any) -> str:
    number = safe_float(value)
    if number is None:
        return ""
    return f"{number:.4f}"


def write_markdown(
    path: Path,
    *,
    prediction_paths: list[Path],
    summary: dict[str, Any],
    high_rows: list[dict[str, Any]],
    low_rows: list[dict[str, Any]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    length_stats = summary.get("length_stats", {})
    with path.open("w", encoding="utf-8") as handle:
        handle.write("# Prediction Error Slice Summary\n\n")
        handle.write("## Inputs\n\n")
        for prediction_path in prediction_paths:
            handle.write(f"- `{prediction_path}`\n")
        handle.write("\n## Aggregate\n\n")
        handle.write(f"- count: {summary.get('count', 0)}\n")
        handle.write(f"- mean_f1: {format_float(summary.get('mean_f1'))}\n")
        handle.write(f"- exact_match_rate: {format_float(summary.get('exact_match_rate'))}\n")
        handle.write(
            "- exact_match=0 and f1>0 ratio: "
            f"{format_float(summary.get('exact_match_0_f1_gt_0_ratio'))}\n"
        )
        handle.write(f"- zero_overlap_ratio: {format_float(summary.get('zero_overlap_ratio'))}\n")
        handle.write(f"- empty_prediction_ratio: {format_float(summary.get('empty_prediction_ratio'))}\n")
        handle.write("\n## Length Stats\n\n")
        handle.write("| field | mean | median | p75 | max |\n")
        handle.write("| --- | --- | --- | --- | --- |\n")
        for field, stats in length_stats.items():
            handle.write(
                "| "
                + " | ".join(
                    [
                        field,
                        format_float(stats.get("mean")),
                        format_float(stats.get("median")),
                        format_float(stats.get("p75")),
                        format_float(stats.get("max")),
                    ]
                )
                + " |\n"
            )
        handle.write("\n## Reading Guide\n\n")
        handle.write(
            "- High zero-overlap points to unrelated answers or severe retrieval/packet failure.\n"
        )
        handle.write(
            "- High exact_match=0 and f1>0 points to partial hits, missing details, or formatting mismatch.\n"
        )
        handle.write(
            "- Large prediction/gold length skew points to truncation, verbosity, or answer-format drift.\n"
        )
        handle.write("\n## Top High-F1 Samples\n\n")
        write_sample_table(handle, high_rows[:10])
        handle.write("\n## Top Low-F1 Samples\n\n")
        write_sample_table(handle, low_rows[:10])


def truncate_text(text: Any, limit: int = 120) -> str:
    value = str(text or "").replace("\n", " ")
    if len(value) <= limit:
        return value.replace("|", "\\|")
    return (value[: limit - 3] + "...").replace("|", "\\|")


def write_sample_table(handle: Any, rows: list[dict[str, Any]]) -> None:
    handle.write("| id | f1 | em | pred_len | gold_len | prediction | gold |\n")
    handle.write("| --- | --- | --- | --- | --- | --- | --- |\n")
    for row in rows:
        handle.write(
            "| "
            + " | ".join(
                [
                    truncate_text(row.get("id"), 40),
                    format_float(row.get("f1")),
                    format_float(row.get("exact_match")),
                    str(row.get("prediction_token_len") or 0),
                    str(row.get("gold_token_len") or 0),
                    truncate_text(row.get("prediction")),
                    truncate_text(row.get("gold_answer")),
                ]
            )
            + " |\n"
        )


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.top_k <= 0:
        raise ValueError("--top_k must be positive.")
    prediction_paths = resolve_prediction_paths(args.input_path)
    if not prediction_paths:
        raise FileNotFoundError(f"No prediction JSONL files found under {args.input_path}")
    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else default_output_dir(args.input_path)
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = load_records(prediction_paths)
    high_rows = sorted(rows, key=lambda row: (row["f1"], row["exact_match"]), reverse=True)[
        : args.top_k
    ]
    low_rows = sorted(rows, key=lambda row: (row["f1"], -row["prediction_token_len"]))[
        : args.top_k
    ]
    fieldnames = [
        "id",
        "source_path",
        "source_line",
        "f1",
        "exact_match",
        "prediction_token_len",
        "gold_token_len",
        "length_ratio_pred_to_gold",
        "question",
        "prediction",
        "gold_answer",
    ]
    summary = build_summary(rows)

    write_csv(output_dir / "top_high_f1.csv", high_rows, fieldnames)
    write_csv(output_dir / "top_low_f1.csv", low_rows, fieldnames)
    with (output_dir / "top_high_f1.json").open("w", encoding="utf-8") as handle:
        json.dump({"rows": high_rows}, handle, ensure_ascii=False, indent=2)
    with (output_dir / "top_low_f1.json").open("w", encoding="utf-8") as handle:
        json.dump({"rows": low_rows}, handle, ensure_ascii=False, indent=2)
    with (output_dir / "length_stats.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    write_markdown(
        output_dir / "analysis_summary.md",
        prediction_paths=prediction_paths,
        summary=summary,
        high_rows=high_rows,
        low_rows=low_rows,
    )

    print(f"[export_prediction_error_slices] records={len(rows)}")
    print(f"[export_prediction_error_slices] output_dir={output_dir}")


if __name__ == "__main__":
    main()
