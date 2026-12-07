from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from cpmb.eval.longqa_cleaning import (
    add_metric_sums,
    empty_metric_sums,
    extract_gold_answers,
    score_cleaners,
    summarize_metric_sums,
)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Rescore generated Long QA answers against dataset references.")
    parser.add_argument("--dataset_path", type=Path, required=True)
    parser.add_argument("--predictions_path", type=Path, required=True)
    parser.add_argument("--output_path", type=Path, required=True)
    parser.add_argument("--summary_path", type=Path, required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--method", required=True)
    args = parser.parse_args()

    references = {
        str(row.get("id") or row.get("sample_id")): extract_gold_answers(row)
        for row in read_jsonl(args.dataset_path)
    }
    predictions = read_jsonl(args.predictions_path)
    sums = empty_metric_sums()
    invalid = 0
    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    with args.output_path.open("w", encoding="utf-8") as handle:
        for row in predictions:
            sample_id = str(row.get("id") or row.get("sample_id"))
            gold_answers = references.get(sample_id, [])
            if not gold_answers:
                raise ValueError(f"no reference answers for prediction id={sample_id}")
            raw_prediction = str(row.get("raw_prediction", row.get("prediction", "")))
            cleaned, metrics = score_cleaners(raw_prediction, gold_answers)
            add_metric_sums(sums, metrics)
            invalid += int(not raw_prediction.strip())
            handle.write(
                json.dumps(
                    {
                        **row,
                        "gold_answers": gold_answers,
                        "cleaned_predictions": cleaned,
                        "metrics_by_cleaner": metrics,
                        "prediction": cleaned["c2c_like"],
                        "em": metrics["c2c_like"]["em"],
                        "f1": metrics["c2c_like"]["f1"],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    aggregate = summarize_metric_sums(sums, len(predictions))
    selected = aggregate["c2c_like"]
    summary = {
        "dataset": args.dataset,
        "mode": args.method,
        "total": len(predictions),
        "invalid_count": invalid,
        "default_cleaner": "c2c_like",
        "exact_match": selected["exact_match"],
        "token_f1": selected["token_f1"],
        "metrics_by_cleaner": aggregate,
        "dataset_path": str(args.dataset_path),
        "raw_predictions_path": str(args.predictions_path),
        "output_path": str(args.output_path),
    }
    args.summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
