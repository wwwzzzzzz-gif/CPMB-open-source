from __future__ import annotations

import re
import string
from collections import Counter
from dataclasses import dataclass


_ARTICLES_PATTERN = re.compile(r"\b(a|an|the)\b", flags=re.IGNORECASE)


@dataclass(frozen=True)
class QAMetricResult:
    exact_match: float
    f1: float


def normalize_answer(text: str) -> str:
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = _ARTICLES_PATTERN.sub(" ", text)
    return " ".join(text.split())


def compute_exact_match(prediction: str, gold_answer: str) -> float:
    return float(normalize_answer(prediction) == normalize_answer(gold_answer))


def compute_token_f1(prediction: str, gold_answer: str) -> float:
    normalized_prediction = normalize_answer(prediction)
    normalized_gold_answer = normalize_answer(gold_answer)

    prediction_tokens = normalized_prediction.split()
    gold_tokens = normalized_gold_answer.split()
    if not prediction_tokens and not gold_tokens:
        return 1.0
    if not prediction_tokens or not gold_tokens:
        return 0.0

    common = Counter(prediction_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0

    precision = num_same / len(prediction_tokens)
    recall = num_same / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def score_prediction(prediction: str, gold_answer: str) -> QAMetricResult:
    return QAMetricResult(
        exact_match=compute_exact_match(prediction, gold_answer),
        f1=compute_token_f1(prediction, gold_answer),
    )
