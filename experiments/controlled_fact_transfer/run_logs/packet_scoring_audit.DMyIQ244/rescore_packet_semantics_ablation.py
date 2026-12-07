#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import json
import re
import string
import subprocess
import sys
from collections import Counter
from pathlib import Path

VARIANTS = ["full", "zero", "random", "mismatched", "same_label_mismatched", "hard_negative"]

LABELS = {
    "full": "CPMB-Full",
    "zero": "CPMB-Zero",
    "random": "CPMB-Random",
    "mismatched": "CPMB-Mismatched",
    "same_label_mismatched": "CPMB-SameLabelMismatch",
    "hard_negative": "CPMB-HardNegative",
}

SOURCES = {
    "full": "Current sample",
    "zero": "Zero",
    "random": "Random",
    "mismatched": "Other sample",
    "same_label_mismatched": "Same answer / fallback",
    "hard_negative": "Similar question, different answer",
}

INTERPRETATIONS = {
    "full": "完整 packet 通信。",
    "zero": "无 packet 信息。",
    "random": "随机非零 packet，数值尺度匹配。",
    "mismatched": "其他样本 packet。",
    "same_label_mismatched": "同答案字符串 packet；找不到则 fallback。",
    "hard_negative": "问题相近但答案不同的 packet。",
}

def normalize_answer(text: str) -> str:
    text = str(text).lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())

def score(pred: str, gold: str) -> tuple[float, float]:
    norm_pred = normalize_answer(pred)
    norm_gold = normalize_answer(gold)
    em = float(norm_pred == norm_gold)
    pred_tokens = norm_pred.split()
    gold_tokens = norm_gold.split()
    if not pred_tokens and not gold_tokens:
        return em, 1.0
    if not pred_tokens or not gold_tokens:
        return em, 0.0
    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return em, 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    return em, 2 * precision * recall / (precision + recall)

def first_line(text: str) -> str:
    for line in str(text).splitlines():
        line = line.strip()
        if line:
            return line
    return ""

def clean_prediction(pred: str, cleaner: str) -> str:
    text = str(pred).strip()
    if cleaner == "raw":
        return text
    if cleaner == "first_line":
        return first_line(text)
    if cleaner == "answer_only":
        if re.search(r"(?i)\banswer\s*:", text):
            text = re.split(r"(?i)\banswer\s*:", text)[-1]
        return first_line(text)
    if cleaner == "c2c_like":
        text = re.split(r"\n\s*(Question|Q)\s*:", text, maxsplit=1)[0]
        text = re.split(r"\n\s*(Context|Evidence)\s*:", text, maxsplit=1)[0]
        if re.search(r"(?i)\banswer\s*:", text):
            text = re.split(r"(?i)\banswer\s*:", text)[-1]
        return first_line(text)
    raise ValueError(f"unknown cleaner: {cleaner}")

def load_summary(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)

def save_summary(path: Path, payload: dict) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", type=Path, required=True)
    parser.add_argument("--prediction_cleaner", default="c2c_like", choices=["raw", "first_line", "c2c_like", "answer_only"])
    parser.add_argument("--skip_plots", action="store_true")
    args = parser.parse_args()

    run_dir = args.run_dir.expanduser().resolve()
    table_rows = []
    full_f1 = None

    for variant in VARIANTS:
        pred_path = run_dir / variant / "predictions.jsonl"
        summary_path = run_dir / variant / "summary.json"
        if not pred_path.exists() or not summary_path.exists():
            print(f"[skip] {variant}: missing predictions or summary")
            continue

        rows = []
        em_sum = 0.0
        f1_sum = 0.0
        raw_em_sum = 0.0
        raw_f1_sum = 0.0
        fallback_count = 0

        with pred_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                raw_pred = row.get("raw_prediction", row.get("prediction", ""))
                gold = row.get("gold_answer", row.get("gold", ""))
                cleaned = clean_prediction(raw_pred, args.prediction_cleaner)

                em, f1 = score(cleaned, gold)
                raw_em, raw_f1 = score(raw_pred, gold)

                row["raw_prediction"] = raw_pred
                row["prediction"] = cleaned
                row["cleaned_prediction"] = cleaned
                row["cleaned_predictions"] = {
                    "raw": raw_pred,
                    args.prediction_cleaner: cleaned,
                }
                row["default_cleaner"] = args.prediction_cleaner
                row["exact_match"] = em
                row["em"] = em
                row["f1"] = f1
                row["token_f1"] = f1
                row["raw_exact_match"] = raw_em
                row["raw_f1"] = raw_f1
                row["is_correct"] = bool(em >= 1.0)
                row["metrics_by_cleaner"] = {
                    args.prediction_cleaner: {"exact_match": em, "token_f1": f1},
                    "raw": {"exact_match": raw_em, "token_f1": raw_f1},
                }

                if row.get("fallback_type"):
                    fallback_count += 1

                rows.append(row)
                em_sum += em
                f1_sum += f1
                raw_em_sum += raw_em
                raw_f1_sum += raw_f1

        count = len(rows)
        with pred_path.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

        payload = load_summary(summary_path)
        summary = payload.get("summary", payload)
        summary["count"] = count
        summary["num_samples"] = count
        summary["exact_match"] = em_sum / count if count else 0.0
        summary["em"] = summary["exact_match"]
        summary["f1"] = f1_sum / count if count else 0.0
        summary["token_f1"] = summary["f1"]
        summary["raw_exact_match"] = raw_em_sum / count if count else 0.0
        summary["raw_f1"] = raw_f1_sum / count if count else 0.0
        summary["fallback_count"] = fallback_count
        summary["default_cleaner"] = args.prediction_cleaner
        summary["metric"] = "token_f1"
        summary["metrics_by_cleaner"] = {
            args.prediction_cleaner: {
                "exact_match": summary["exact_match"],
                "token_f1": summary["token_f1"],
            },
            "raw": {
                "exact_match": summary["raw_exact_match"],
                "token_f1": summary["raw_f1"],
            },
        }

        if "summary" in payload:
            payload["summary"] = summary
            if isinstance(payload.get("config"), dict):
                payload["config"]["prediction_cleaner"] = args.prediction_cleaner
        else:
            payload = summary
        save_summary(summary_path, payload)

        if variant == "full":
            full_f1 = summary["token_f1"]

        table_rows.append((variant, summary))
        print(f"{variant}: EM={summary['exact_match']:.4f} F1={summary['token_f1']:.4f} raw_F1={summary['raw_f1']:.4f}")

    if full_f1 is None:
        raise RuntimeError("full summary not found; cannot compute drop_from_full")

    fields = ["Method", "Metric", "Score", "Drop from Full", "Packet Source", "Interpretation", "num_samples", "fallback_count"]
    csv_path = run_dir / "packet_semantics_ablation_table.csv"
    md_path = run_dir / "packet_semantics_ablation_table.md"

    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for variant, summary in table_rows:
            writer.writerow({
                "Method": LABELS[variant],
                "Metric": "F1",
                "Score": summary["token_f1"],
                "Drop from Full": full_f1 - summary["token_f1"],
                "Packet Source": SOURCES[variant],
                "Interpretation": INTERPRETATIONS[variant],
                "num_samples": summary.get("count", summary.get("num_samples")),
                "fallback_count": summary.get("fallback_count", 0),
            })

    with md_path.open("w", encoding="utf-8") as f:
        f.write("| " + " | ".join(fields) + " |\n")
        f.write("| " + " | ".join(["---"] * len(fields)) + " |\n")
        for variant, summary in table_rows:
            values = [
                LABELS[variant],
                "F1",
                f"{summary['token_f1']:.4f}",
                f"{full_f1 - summary['token_f1']:.4f}",
                SOURCES[variant],
                INTERPRETATIONS[variant],
                str(summary.get("count", summary.get("num_samples"))),
                str(summary.get("fallback_count", 0)),
            ]
            f.write("| " + " | ".join(values) + " |\n")

    if not args.skip_plots:
        plot_script = Path(__file__).with_name("plot_packet_semantics_ablation.py")
        subprocess.run(
            [sys.executable, str(plot_script), "--run_dir", str(run_dir), "--metric", "f1"],
            check=True,
        )

if __name__ == "__main__":
    main()
