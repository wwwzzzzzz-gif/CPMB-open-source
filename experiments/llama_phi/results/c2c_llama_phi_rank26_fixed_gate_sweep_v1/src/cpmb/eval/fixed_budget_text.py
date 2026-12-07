from __future__ import annotations

import hashlib
import math
import re
from dataclasses import asdict, dataclass
from typing import Any


LEXICAL_RE = re.compile(r"\w+", flags=re.UNICODE)
SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?。！？])(?:\s+|(?=[^\s]))")


@dataclass(frozen=True)
class CandidateUnit:
    index: int
    text: str
    lexical_tokens: tuple[str, ...]


@dataclass(frozen=True)
class SelectionDiagnostics:
    source_receiver_tokens: int
    selected_receiver_tokens: int
    budget: int
    full_message_fit: bool
    truncated: bool
    selected_unit_indices: list[int]
    selected_unit_scores: list[float]
    all_zero_fallback_used: bool
    partial_final_unit_used: bool
    selected_utf8_bytes: int


@dataclass(frozen=True)
class SelectionResult:
    selected_text: str
    diagnostics: SelectionDiagnostics

    def to_dict(self) -> dict[str, Any]:
        return {"selected_text": self.selected_text, **asdict(self.diagnostics)}


def unicode_lexical_tokens(text: str) -> list[str]:
    return [token.lower() for token in LEXICAL_RE.findall(text or "")]


def receiver_token_ids(tokenizer: Any, text: str) -> list[int]:
    encoded = tokenizer(text or "", add_special_tokens=False)
    ids = encoded["input_ids"] if isinstance(encoded, dict) else encoded.input_ids
    return list(ids)


def receiver_token_count(tokenizer: Any, text: str) -> int:
    return len(receiver_token_ids(tokenizer, text))


def _decode(tokenizer: Any, token_ids: list[int]) -> str:
    return tokenizer.decode(
        token_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    ).strip()


def _split_natural_units(text: str) -> list[str]:
    paragraphs = [
        paragraph.strip()
        for paragraph in re.split(r"\n\s*\n+", text.strip())
        if paragraph.strip()
    ]
    units: list[str] = []
    for paragraph in paragraphs:
        sentences = [
            sentence.strip()
            for sentence in SENTENCE_BOUNDARY_RE.split(paragraph)
            if sentence.strip()
        ]
        units.extend(sentences or [paragraph])
    return units


def build_candidate_units(text: str, tokenizer: Any, budget: int) -> list[CandidateUnit]:
    if budget <= 0:
        raise ValueError("budget must be positive")
    candidates: list[CandidateUnit] = []
    for natural_unit in _split_natural_units(text):
        token_ids = receiver_token_ids(tokenizer, natural_unit)
        chunks = [token_ids[index : index + budget] for index in range(0, len(token_ids), budget)]
        if not chunks:
            chunks = [[]]
        for chunk in chunks:
            chunk_text = _decode(tokenizer, chunk) if chunk else natural_unit.strip()
            if not chunk_text:
                continue
            candidates.append(
                CandidateUnit(
                    index=len(candidates),
                    text=chunk_text,
                    lexical_tokens=tuple(unicode_lexical_tokens(chunk_text)),
                )
            )
    return candidates


def bm25_scores(
    query_text: str,
    units: list[CandidateUnit],
    *,
    k1: float = 1.2,
    b: float = 0.75,
) -> list[float]:
    if not units:
        return []
    query_terms = set(unicode_lexical_tokens(query_text))
    if not query_terms:
        return [0.0] * len(units)
    lengths = [len(unit.lexical_tokens) for unit in units]
    avgdl = sum(lengths) / len(lengths) if lengths else 0.0
    document_frequency = {
        term: sum(1 for unit in units if term in set(unit.lexical_tokens))
        for term in query_terms
    }
    scores: list[float] = []
    for unit, length in zip(units, lengths):
        frequencies: dict[str, int] = {}
        for token in unit.lexical_tokens:
            frequencies[token] = frequencies.get(token, 0) + 1
        score = 0.0
        for term in query_terms:
            frequency = frequencies.get(term, 0)
            if not frequency:
                continue
            df = document_frequency[term]
            inverse_document_frequency = math.log(
                1.0 + (len(units) - df + 0.5) / (df + 0.5)
            )
            normalization = frequency + k1 * (
                1.0 - b + b * (length / avgdl if avgdl else 0.0)
            )
            score += inverse_document_frequency * frequency * (k1 + 1.0) / normalization
        scores.append(score)
    return scores


def _packed_text(selected: list[tuple[int, str]]) -> str:
    return "\n".join(text for _, text in sorted(selected, key=lambda item: item[0])).strip()


def _largest_fitting_prefix(
    *,
    tokenizer: Any,
    selected: list[tuple[int, str]],
    candidate: CandidateUnit,
    budget: int,
) -> str:
    token_ids = receiver_token_ids(tokenizer, candidate.text)
    low, high = 0, len(token_ids)
    best = ""
    while low <= high:
        middle = (low + high) // 2
        prefix = _decode(tokenizer, token_ids[:middle]) if middle else ""
        packed = _packed_text([*selected, (candidate.index, prefix)]) if prefix else _packed_text(selected)
        if receiver_token_count(tokenizer, packed) <= budget:
            best = prefix
            low = middle + 1
        else:
            high = middle - 1
    return best


def select_prefix_budget_text(
    *,
    source_text: str,
    tokenizer: Any,
    budget: int,
) -> SelectionResult:
    if budget <= 0:
        raise ValueError("budget must be positive")
    source_text = source_text or ""
    source_token_ids = receiver_token_ids(tokenizer, source_text)
    source_tokens = len(source_token_ids)
    if source_tokens <= budget:
        selected_text = source_text.strip()
        selected_tokens = receiver_token_count(tokenizer, selected_text)
        diagnostics = SelectionDiagnostics(
            source_receiver_tokens=source_tokens,
            selected_receiver_tokens=selected_tokens,
            budget=budget,
            full_message_fit=True,
            truncated=False,
            selected_unit_indices=[0] if selected_text else [],
            selected_unit_scores=[0.0] if selected_text else [],
            all_zero_fallback_used=False,
            partial_final_unit_used=False,
            selected_utf8_bytes=len(selected_text.encode("utf-8")),
        )
        return SelectionResult(selected_text, diagnostics)

    selected_text = _decode(tokenizer, source_token_ids[:budget])
    selected_tokens = receiver_token_count(tokenizer, selected_text)
    if selected_tokens > budget:
        raise RuntimeError(
            f"prefix selector overflow: selected={selected_tokens}, budget={budget}"
        )
    diagnostics = SelectionDiagnostics(
        source_receiver_tokens=source_tokens,
        selected_receiver_tokens=selected_tokens,
        budget=budget,
        full_message_fit=False,
        truncated=True,
        selected_unit_indices=[0] if selected_text else [],
        selected_unit_scores=[0.0] if selected_text else [],
        all_zero_fallback_used=False,
        partial_final_unit_used=True,
        selected_utf8_bytes=len(selected_text.encode("utf-8")),
    )
    return SelectionResult(selected_text, diagnostics)


def select_fixed_budget_text(
    *,
    source_text: str,
    query_text: str,
    tokenizer: Any,
    budget: int,
    k1: float = 1.2,
    b: float = 0.75,
) -> SelectionResult:
    source_text = (source_text or "").strip()
    source_tokens = receiver_token_count(tokenizer, source_text)
    if not source_text:
        diagnostics = SelectionDiagnostics(
            source_receiver_tokens=0,
            selected_receiver_tokens=0,
            budget=budget,
            full_message_fit=True,
            truncated=False,
            selected_unit_indices=[],
            selected_unit_scores=[],
            all_zero_fallback_used=False,
            partial_final_unit_used=False,
            selected_utf8_bytes=0,
        )
        return SelectionResult("", diagnostics)
    if source_tokens <= budget:
        diagnostics = SelectionDiagnostics(
            source_receiver_tokens=source_tokens,
            selected_receiver_tokens=source_tokens,
            budget=budget,
            full_message_fit=True,
            truncated=False,
            selected_unit_indices=[0],
            selected_unit_scores=[0.0],
            all_zero_fallback_used=False,
            partial_final_unit_used=False,
            selected_utf8_bytes=len(source_text.encode("utf-8")),
        )
        return SelectionResult(source_text, diagnostics)

    units = build_candidate_units(source_text, tokenizer, budget)
    scores = bm25_scores(query_text, units, k1=k1, b=b)
    all_zero = not any(score > 0.0 for score in scores)
    ranked = (
        list(range(len(units)))
        if all_zero
        else sorted(range(len(units)), key=lambda index: (-scores[index], units[index].index))
    )
    selected: list[tuple[int, str]] = []
    selected_scores: dict[int, float] = {}
    partial_used = False
    for ranked_index in ranked:
        unit = units[ranked_index]
        proposed = _packed_text([*selected, (unit.index, unit.text)])
        if receiver_token_count(tokenizer, proposed) <= budget:
            selected.append((unit.index, unit.text))
            selected_scores[unit.index] = scores[ranked_index]
            continue
        prefix = _largest_fitting_prefix(
            tokenizer=tokenizer,
            selected=selected,
            candidate=unit,
            budget=budget,
        )
        if prefix:
            selected.append((unit.index, prefix))
            selected_scores[unit.index] = scores[ranked_index]
            partial_used = prefix != unit.text
        break

    selected_text = _packed_text(selected)
    selected_tokens = receiver_token_count(tokenizer, selected_text)
    if selected_tokens > budget:
        raise RuntimeError(
            f"fixed-budget selector overflow: selected={selected_tokens}, budget={budget}"
        )
    selected_indices = sorted(index for index, _ in selected)
    diagnostics = SelectionDiagnostics(
        source_receiver_tokens=source_tokens,
        selected_receiver_tokens=selected_tokens,
        budget=budget,
        full_message_fit=False,
        truncated=True,
        selected_unit_indices=selected_indices,
        selected_unit_scores=[selected_scores[index] for index in selected_indices],
        all_zero_fallback_used=all_zero,
        partial_final_unit_used=partial_used,
        selected_utf8_bytes=len(selected_text.encode("utf-8")),
    )
    return SelectionResult(selected_text, diagnostics)


def text_sha256(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()
