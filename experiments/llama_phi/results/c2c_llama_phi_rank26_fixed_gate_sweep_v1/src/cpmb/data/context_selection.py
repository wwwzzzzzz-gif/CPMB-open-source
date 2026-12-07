from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any


WORD_PATTERN = re.compile(r"[^\W_]+(?:[-'][^\W_]+)*", flags=re.UNICODE)
STOP_WORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "did",
    "do",
    "does",
    "for",
    "from",
    "had",
    "has",
    "have",
    "how",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "their",
    "this",
    "to",
    "was",
    "were",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
    "with",
}


@dataclass(frozen=True)
class RelevantContextSelection:
    text: str
    selected_unit_indices: list[int]
    total_unit_count: int
    token_length: int


def lexical_terms(text: str) -> list[str]:
    return [
        token
        for token in (match.group(0).casefold() for match in WORD_PATTERN.finditer(text))
        if len(token) > 2 and token not in STOP_WORDS
    ]


def split_context_units(context: str) -> list[str]:
    return [line.strip() for line in context.splitlines() if line.strip()]


def _bm25_scores(question: str, units: list[str]) -> list[float]:
    query_terms = lexical_terms(question)
    if not query_terms:
        return [0.0] * len(units)

    unit_terms = [lexical_terms(unit) for unit in units]
    document_frequency = Counter(
        term
        for terms in unit_terms
        for term in set(terms)
    )
    average_length = (
        sum(len(terms) for terms in unit_terms) / len(unit_terms)
        if unit_terms
        else 1.0
    )
    average_length = max(average_length, 1.0)
    query_counts = Counter(query_terms)
    unit_count = len(units)
    scores: list[float] = []
    k1 = 1.2
    b = 0.75

    for unit, terms in zip(units, unit_terms):
        term_counts = Counter(terms)
        length_normalizer = k1 * (
            1.0 - b + b * len(terms) / average_length
        )
        score = 0.0
        for term, query_frequency in query_counts.items():
            frequency = term_counts.get(term, 0)
            if frequency == 0:
                continue
            frequency_weight = (
                frequency * (k1 + 1.0) / (frequency + length_normalizer)
            )
            inverse_document_frequency = math.log(
                1.0
                + (
                    unit_count
                    - document_frequency.get(term, 0)
                    + 0.5
                )
                / (document_frequency.get(term, 0) + 0.5)
            )
            score += query_frequency * inverse_document_frequency * frequency_weight

        lowered_unit = unit.casefold()
        if question.strip().casefold() in lowered_unit:
            score += 2.0
        if unit.startswith(("Title:", "Section:")):
            score *= 1.15
        scores.append(score)

    return scores


def _priority_indices(scores: list[float]) -> list[int]:
    ranked = sorted(range(len(scores)), key=lambda index: (-scores[index], index))
    if not any(score > 0.0 for score in scores):
        return ranked

    priority: list[int] = []
    seen: set[int] = set()

    def add(index: int) -> None:
        if 0 <= index < len(scores) and index not in seen:
            priority.append(index)
            seen.add(index)

    for index in ranked:
        if scores[index] <= 0.0:
            break
        add(index)
        add(index - 1)
        add(index + 1)

    add(0)
    for index in ranked:
        add(index)
    return priority


def select_question_relevant_context(
    *,
    tokenizer: Any,
    question: str,
    context: str,
    max_context_tokens: int,
) -> RelevantContextSelection:
    if max_context_tokens <= 0:
        raise ValueError("max_context_tokens must be positive.")

    units = split_context_units(context)
    if not units:
        context_ids = tokenizer.encode(context, add_special_tokens=False)
        selected_ids = context_ids[:max_context_tokens]
        return RelevantContextSelection(
            text=tokenizer.decode(
                selected_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            ).strip(),
            selected_unit_indices=[],
            total_unit_count=0,
            token_length=len(selected_ids),
        )

    unit_token_ids = [
        tokenizer.encode(unit, add_special_tokens=False)
        for unit in units
    ]
    scores = _bm25_scores(question, units)
    selected: dict[int, str] = {}
    used_tokens = 0

    for index in _priority_indices(scores):
        separator_cost = 1 if selected else 0
        remaining = max_context_tokens - used_tokens - separator_cost
        if remaining <= 0:
            break
        token_ids = unit_token_ids[index]
        if len(token_ids) <= remaining:
            selected[index] = units[index]
            used_tokens += len(token_ids) + separator_cost
        elif not selected:
            selected[index] = tokenizer.decode(
                token_ids[:remaining],
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            ).strip()
            used_tokens += remaining

    selected_indices = sorted(selected)
    selected_text = "\n".join(selected[index] for index in selected_indices).strip()
    selected_ids = tokenizer.encode(selected_text, add_special_tokens=False)
    if len(selected_ids) > max_context_tokens:
        selected_ids = selected_ids[:max_context_tokens]
        selected_text = tokenizer.decode(
            selected_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        ).strip()

    return RelevantContextSelection(
        text=selected_text,
        selected_unit_indices=selected_indices,
        total_unit_count=len(units),
        token_length=len(selected_ids),
    )
