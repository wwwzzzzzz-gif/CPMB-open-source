from __future__ import annotations

import re
from typing import Any

try:
    from cpmb.eval.metrics import normalize_answer, score_prediction
except ImportError:
    import sys
    from pathlib import Path

    sys.path.append(str(Path(__file__).resolve().parents[2]))
    from cpmb.eval.metrics import normalize_answer, score_prediction


CLEANER_NAMES = ("raw", "first_line", "c2c_like", "answer_only", "normalized")

C2C_TRUNCATION_MARKERS = (
    "\nQuestion:",
    "\nContext:",
    "\nAnswer:",
    "\nExplanation:",
    "\nReasoning:",
    "\nOutput:",
    "\nInput:",
    " Question:",
    " Context:",
    " Explanation:",
    " Reasoning:",
)


def clean_raw(text: str) -> str:
    return (text or "").strip()


def clean_first_line(text: str) -> str:
    for line in clean_raw(text).splitlines():
        stripped = line.strip()
        if stripped:
            return stripped
    return ""


def remove_answer_prefixes(text: str) -> str:
    cleaned = text.strip()
    cleaned = re.sub(r"(?i)^\s*answer\s*:\s*", "", cleaned, count=1).strip()
    cleaned = re.sub(r"(?i)^\s*the\s+answer\s+is\s*:?\s*", "", cleaned, count=1).strip()
    return cleaned


def clean_c2c_like(text: str) -> str:
    cleaned = clean_raw(text)
    cut_positions = [
        cleaned.find(marker)
        for marker in C2C_TRUNCATION_MARKERS
        if cleaned.find(marker) >= 0
    ]
    if cut_positions:
        cleaned = cleaned[: min(cut_positions)]
    return remove_answer_prefixes(cleaned)


def remove_short_answer_prefixes(text: str) -> str:
    cleaned = text.strip()
    prefix_patterns = (
        r"(?i)^\s*answer\s*:\s*",
        r"(?i)^\s*the\s+answer\s+is\s*:?\s*",
        r"(?i)^\s*it\s+is\s*",
        r"(?i)^\s*it\s+was\s*",
    )
    changed = True
    while changed:
        changed = False
        for pattern in prefix_patterns:
            next_cleaned = re.sub(pattern, "", cleaned, count=1).strip()
            if next_cleaned != cleaned:
                cleaned = next_cleaned
                changed = True
    return cleaned


def clean_answer_only(text: str) -> str:
    cleaned = remove_short_answer_prefixes(clean_c2c_like(text))
    cut_positions = [
        position
        for position in (cleaned.find("."), cleaned.find(";"), cleaned.find("\n"))
        if position >= 0
    ]
    if cut_positions:
        cleaned = cleaned[: min(cut_positions)]
    return remove_short_answer_prefixes(cleaned).strip()


def clean_prediction(raw_prediction: str, cleaner: str) -> str:
    if cleaner == "raw":
        return clean_raw(raw_prediction)
    if cleaner == "first_line":
        return clean_first_line(raw_prediction)
    if cleaner == "c2c_like":
        return clean_c2c_like(raw_prediction)
    if cleaner == "answer_only":
        return clean_answer_only(raw_prediction)
    if cleaner == "normalized":
        return normalize_answer(clean_raw(raw_prediction))
    raise ValueError(f"Unknown cleaner: {cleaner}")


def build_cleaned_predictions(raw_prediction: str) -> dict[str, str]:
    return {
        cleaner: clean_prediction(raw_prediction, cleaner)
        for cleaner in CLEANER_NAMES
    }


def score_against_answers(prediction: str, answers: list[str]) -> dict[str, float]:
    if not answers:
        return {"em": 0.0, "f1": 0.0}
    scores = [score_prediction(prediction, answer) for answer in answers]
    return {
        "em": max(score.exact_match for score in scores),
        "f1": max(score.f1 for score in scores),
    }


def score_cleaners(
    raw_prediction: str,
    gold_answers: list[str],
) -> tuple[dict[str, str], dict[str, dict[str, float]]]:
    cleaned_predictions = build_cleaned_predictions(raw_prediction)
    metrics_by_cleaner = {
        cleaner: score_against_answers(prediction, gold_answers)
        for cleaner, prediction in cleaned_predictions.items()
    }
    return cleaned_predictions, metrics_by_cleaner


def empty_metric_sums() -> dict[str, dict[str, float]]:
    return {
        cleaner: {"em": 0.0, "f1": 0.0}
        for cleaner in CLEANER_NAMES
    }


def add_metric_sums(
    metric_sums: dict[str, dict[str, float]],
    metrics_by_cleaner: dict[str, dict[str, float]],
) -> None:
    for cleaner in CLEANER_NAMES:
        metrics = metrics_by_cleaner.get(cleaner, {})
        metric_sums[cleaner]["em"] += float(metrics.get("em", 0.0))
        metric_sums[cleaner]["f1"] += float(metrics.get("f1", 0.0))


def summarize_metric_sums(
    metric_sums: dict[str, dict[str, float]],
    total: int,
) -> dict[str, dict[str, float]]:
    return {
        cleaner: {
            "exact_match": values["em"] / total if total else 0.0,
            "token_f1": values["f1"] / total if total else 0.0,
        }
        for cleaner, values in metric_sums.items()
    }


def extract_gold_answers(record: dict[str, Any]) -> list[str]:
    answers = record.get("gold_answers") or record.get("answers")
    if isinstance(answers, list):
        gold_answers = [str(answer).strip() for answer in answers if str(answer).strip()]
    elif answers is not None:
        gold_answers = [str(answers).strip()] if str(answers).strip() else []
    else:
        gold_answers = []
    fallback_answer = record.get("gold_answer") or record.get("answer")
    if fallback_answer is not None:
        answer_text = str(fallback_answer).strip()
        if answer_text and answer_text not in gold_answers:
            gold_answers.insert(0, answer_text)
    return gold_answers
