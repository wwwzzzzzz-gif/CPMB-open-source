from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import dataclass, field
from itertools import zip_longest
from pathlib import Path
from typing import Any, Iterable

try:
    from cpmb.eval.model_wrappers import load_tokenizer
    from cpmb.utils.config import ensure_project_dirs, get_project_paths
except ImportError:
    sys.path.append(str(Path(__file__).resolve().parents[2]))
    from cpmb.eval.model_wrappers import load_tokenizer
    from cpmb.utils.config import ensure_project_dirs, get_project_paths


SUPPORTED_DATASETS = {
    "hotpotqa",
    "2wikimultihopqa",
    "musique",
    "longbench_hotpotqa",
    "longbench_2wikimqa",
    "longbench_musique",
}
SUPPORTED_SUFFIXES = {".json", ".jsonl", ".parquet"}


@dataclass(frozen=True)
class LongQATransferSample:
    sample_id: str
    dataset: str
    split: str
    question: str
    context: str
    answers: list[str]
    answer: str
    source: str
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "id": self.sample_id,
            "dataset": self.dataset,
            "split": self.split,
            "question": self.question,
            "context": self.context,
            "answers": self.answers,
            "answer": self.answer,
            "source": self.source,
        }
        payload.update(self.extra)
        return payload


def normalize_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return " ".join(value.split()).strip()
    if isinstance(value, dict):
        return " ".join(
            part for part in (normalize_text(item) for item in value.values()) if part
        ).strip()
    if isinstance(value, (list, tuple, set)):
        return " ".join(
            part for part in (normalize_text(item) for item in value) if part
        ).strip()
    return str(value).strip()


def normalize_multiline(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return "\n".join(line.strip() for line in value.splitlines()).strip()
    return normalize_text(value)


def as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    return [value]


def unique_nonempty_texts(values: Iterable[Any]) -> list[str]:
    seen = set()
    texts = []
    for value in values:
        text = normalize_text(value)
        if not text or text in seen:
            continue
        seen.add(text)
        texts.append(text)
    return texts


def select_answer(record: dict[str, Any]) -> tuple[str, list[str]]:
    raw_answers = (
        record.get("answers")
        or record.get("answer_aliases")
        or record.get("answer")
        or record.get("target")
    )
    answers = unique_nonempty_texts(as_list(raw_answers))
    if not answers:
        answer = normalize_text(record.get("answer") or record.get("target"))
        answers = [answer] if answer else []
    return (answers[0] if answers else ""), answers


def read_json_records(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        if path.suffix == ".jsonl":
            records = [json.loads(line) for line in handle if line.strip()]
        else:
            loaded = json.load(handle)
            if isinstance(loaded, list):
                records = loaded
            elif isinstance(loaded, dict):
                records = loaded.get("data") if isinstance(loaded.get("data"), list) else [loaded]
            else:
                raise ValueError(f"Unsupported JSON payload in {path}")
    return [record for record in records if isinstance(record, dict)]


def read_parquet_records(path: Path) -> list[dict[str, Any]]:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ImportError(
            "pyarrow is required to read parquet inputs. Install pyarrow in this "
            "environment before preprocessing HotpotQA or 2WikiMultihopQA parquet files."
        ) from exc

    table = pq.read_table(path)
    print(f"[preprocess_longqa_transfer] parquet columns for {path}: {table.column_names}")
    return [record for record in table.to_pylist() if isinstance(record, dict)]


def read_records(path: Path) -> list[dict[str, Any]]:
    if path.suffix == ".parquet":
        return read_parquet_records(path)
    if path.suffix in {".json", ".jsonl"}:
        return read_json_records(path)
    raise ValueError(f"Unsupported input file type: {path}")


def discover_input_files(input_path: Path) -> list[Path]:
    if input_path.is_file():
        if input_path.suffix not in SUPPORTED_SUFFIXES:
            raise ValueError(f"Unsupported input file type: {input_path}")
        return [input_path]
    if input_path.is_dir():
        files = sorted(
            path
            for path in input_path.rglob("*")
            if path.is_file() and path.suffix in SUPPORTED_SUFFIXES
        )
        if not files:
            raise FileNotFoundError(f"No supported input files found under: {input_path}")
        return files
    raise FileNotFoundError(f"Input path does not exist: {input_path}")


def build_hotpot_context(raw_context: Any) -> str:
    parts: list[str] = []
    if isinstance(raw_context, dict):
        titles = as_list(raw_context.get("title") or raw_context.get("titles"))
        sentences_by_doc = as_list(raw_context.get("sentences") or raw_context.get("sentence"))
        for title, sentences in zip_longest(titles, sentences_by_doc, fillvalue=[]):
            title_text = normalize_text(title)
            sentence_text = " ".join(
                text for text in (normalize_text(item) for item in as_list(sentences)) if text
            )
            if title_text or sentence_text:
                parts.append(f"Title: {title_text}\n{sentence_text}".strip())
        return "\n\n".join(parts).strip()

    for item in as_list(raw_context):
        title = ""
        sentences: Any = []
        if isinstance(item, dict):
            title = normalize_text(item.get("title") or item.get("name"))
            sentences = item.get("sentences") or item.get("text") or item.get("paragraph")
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            title = normalize_text(item[0])
            sentences = item[1]
        else:
            text = normalize_multiline(item)
            if text:
                parts.append(text)
            continue
        sentence_text = " ".join(
            text for text in (normalize_text(sentence) for sentence in as_list(sentences)) if text
        )
        if title or sentence_text:
            parts.append(f"Title: {title}\n{sentence_text}".strip())
    return "\n\n".join(parts).strip()


def build_2wiki_context(raw_context: Any, record: dict[str, Any]) -> str:
    parts: list[str] = []
    if isinstance(raw_context, dict):
        title_keys = ("title", "titles", "name")
        text_keys = ("sentences", "paragraphs", "text", "texts", "context")
        titles = []
        texts = []
        for key in title_keys:
            if key in raw_context:
                titles = as_list(raw_context.get(key))
                break
        for key in text_keys:
            if key in raw_context:
                texts = as_list(raw_context.get(key))
                break
        if titles or texts:
            for title, text in zip_longest(titles, texts, fillvalue=""):
                title_text = normalize_text(title)
                body = normalize_text(text)
                if title_text or body:
                    parts.append(f"Title: {title_text}\n{body}".strip())
            return "\n\n".join(parts).strip()
        return normalize_multiline(raw_context)

    for item in as_list(raw_context):
        if isinstance(item, dict):
            title = normalize_text(item.get("title") or item.get("name"))
            text = normalize_text(
                item.get("text")
                or item.get("paragraph")
                or item.get("paragraph_text")
                or item.get("sentences")
            )
            if title or text:
                parts.append(f"Title: {title}\n{text}".strip())
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            title = normalize_text(item[0])
            text = normalize_text(item[1])
            if title or text:
                parts.append(f"Title: {title}\n{text}".strip())
        else:
            text = normalize_multiline(item)
            if text:
                parts.append(text)

    if parts:
        return "\n\n".join(parts).strip()

    fallbacks = (
        record.get("evidences"),
        record.get("supporting_facts"),
        record.get("supporting_facts_text"),
    )
    return "\n\n".join(normalize_text(item) for item in fallbacks if normalize_text(item)).strip()


def build_musique_context(record: dict[str, Any]) -> str:
    parts: list[str] = []
    for paragraph in as_list(record.get("paragraphs")):
        if not isinstance(paragraph, dict):
            text = normalize_multiline(paragraph)
            if text:
                parts.append(text)
            continue
        title = normalize_text(paragraph.get("title"))
        text = normalize_text(
            paragraph.get("paragraph_text") or paragraph.get("text") or paragraph.get("paragraph")
        )
        supporting = paragraph.get("is_supporting")
        header_parts = []
        if title:
            header_parts.append(f"Title: {title}")
        if supporting is not None:
            header_parts.append(f"is_supporting: {bool(supporting)}")
        block = "\n".join(header_parts + ([text] if text else [])).strip()
        if block:
            parts.append(block)
    return "\n\n".join(parts).strip()


def build_sample_id(dataset: str, split: str, record: dict[str, Any], index: int) -> str:
    raw_id = (
        record.get("id")
        or record.get("_id")
        or record.get("question_id")
        or record.get("qid")
    )
    normalized = normalize_text(raw_id)
    return normalized or f"{dataset}_{split}_{index}"


def convert_record(
    dataset: str,
    split: str,
    record: dict[str, Any],
    source: str,
    index: int,
) -> LongQATransferSample:
    source_dataset = dataset
    extra: dict[str, Any] = {}

    if dataset.startswith("longbench_"):
        source_dataset = normalize_text(record.get("dataset")) or dataset
        question = normalize_text(record.get("input"))
        context = normalize_multiline(record.get("context"))
        answer, answers = select_answer(record)
    elif dataset == "hotpotqa":
        question = normalize_text(record.get("question"))
        context = build_hotpot_context(record.get("context"))
        answer, answers = select_answer(record)
        if "supporting_facts" in record:
            extra["supporting_facts"] = record.get("supporting_facts")
    elif dataset == "2wikimultihopqa":
        question = normalize_text(record.get("question") or record.get("query"))
        answer, answers = select_answer(record)
        context_field = (
            record.get("context")
            or record.get("contexts")
            or record.get("paragraphs")
            or record.get("documents")
        )
        context = build_2wiki_context(context_field, record)
        if "supporting_facts" in record:
            extra["supporting_facts"] = record.get("supporting_facts")
    elif dataset == "musique":
        if record.get("answerable") is False:
            raise ValueError("skip_unanswerable")
        question = normalize_text(record.get("question"))
        context = build_musique_context(record)
        answer, answers = select_answer(record)
        if "question_decomposition" in record:
            extra["question_decomposition"] = record.get("question_decomposition")
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")

    if not question:
        raise ValueError(f"Could not parse question for dataset={dataset}, source={source}, index={index}")
    if not context:
        raise ValueError(
            f"Could not parse context for dataset={dataset}, source={source}, index={index}. "
            f"Available columns/keys: {sorted(record.keys())}"
        )
    if not answer:
        raise ValueError(
            f"Could not parse answer for dataset={dataset}, source={source}, index={index}. "
            f"Available columns/keys: {sorted(record.keys())}"
        )

    return LongQATransferSample(
        sample_id=build_sample_id(dataset, split, record, index),
        dataset=source_dataset,
        split=split,
        question=question,
        context=context,
        answers=answers or [answer],
        answer=answer,
        source=source,
        extra=extra,
    )


def find_first_answer_span(context: str, answers: list[str]) -> int | None:
    lowered_context = context.lower()
    for answer in answers:
        answer_text = normalize_text(answer)
        if not answer_text:
            continue
        index = lowered_context.find(answer_text.lower())
        if index >= 0:
            return index
    return None


def truncate_context_to_token_budget(
    context: str,
    answers: list[str],
    tokenizer: Any,
    max_context_tokens: int,
) -> tuple[str, int, int, bool, str]:
    encoded = tokenizer(context, add_special_tokens=False)
    input_ids = encoded["input_ids"]
    original_length = len(input_ids)
    if original_length <= max_context_tokens:
        return context, original_length, original_length, False, "none"

    prefix = tokenizer.decode(input_ids[:max_context_tokens], skip_special_tokens=True)
    answer_span = find_first_answer_span(context, answers)
    if answer_span is None or find_first_answer_span(prefix, answers) is not None:
        adjusted = prefix
        strategy = "prefix"
    else:
        start = max(0, answer_span - 2000)
        answer_window = context[start:].strip()
        window_ids = tokenizer(answer_window, add_special_tokens=False)["input_ids"]
        adjusted = tokenizer.decode(window_ids[:max_context_tokens], skip_special_tokens=True)
        strategy = "answer_anchored"

    adjusted_length = len(tokenizer(adjusted, add_special_tokens=False)["input_ids"])
    return adjusted, original_length, adjusted_length, True, strategy


def apply_context_truncation(
    sample: LongQATransferSample,
    tokenizer: Any | None,
    max_context_tokens: int,
) -> LongQATransferSample:
    if tokenizer is None:
        return sample
    adjusted_context, original_tokens, adjusted_tokens, was_truncated, strategy = (
        truncate_context_to_token_budget(
            sample.context,
            sample.answers,
            tokenizer,
            max_context_tokens,
        )
    )
    print(
        "[preprocess_longqa_transfer] "
        f"id={sample.sample_id} context_tokens={original_tokens}->{adjusted_tokens} "
        f"truncated={was_truncated} strategy={strategy}"
    )
    return LongQATransferSample(
        sample_id=sample.sample_id,
        dataset=sample.dataset,
        split=sample.split,
        question=sample.question,
        context=adjusted_context,
        answers=sample.answers,
        answer=sample.answer,
        source=sample.source,
        extra={
            **sample.extra,
            "original_context_tokens": original_tokens,
            "adjusted_context_tokens": adjusted_tokens,
            "context_was_truncated": was_truncated,
            "context_truncation_strategy": strategy,
        },
    )


def build_arg_parser() -> argparse.ArgumentParser:
    paths = get_project_paths()
    parser = argparse.ArgumentParser(
        description="Preprocess long-context multi-hop QA transfer datasets into JSONL."
    )
    parser.add_argument("--dataset", choices=sorted(SUPPORTED_DATASETS), required=True)
    parser.add_argument("--input_path", type=Path, required=True)
    parser.add_argument(
        "--output_path",
        type=Path,
        default=paths.data.processed / "longqa_transfer" / "data.jsonl",
    )
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--skip_samples", type=int, default=0)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--max_context_tokens", type=int, default=8192)
    parser.add_argument("--tokenizer_path", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main() -> None:
    ensure_project_dirs()
    args = build_arg_parser().parse_args()
    if args.max_samples is not None and args.max_samples <= 0:
        raise ValueError("--max_samples must be positive when provided.")
    if args.skip_samples < 0:
        raise ValueError("--skip_samples must be non-negative.")
    if args.max_context_tokens <= 0:
        raise ValueError("--max_context_tokens must be positive.")
    random.seed(args.seed)

    input_path = args.input_path.expanduser().resolve()
    output_path = args.output_path.expanduser().resolve()
    tokenizer = load_tokenizer(args.tokenizer_path) if args.tokenizer_path else None

    samples: list[LongQATransferSample] = []
    skipped = 0
    converted = 0
    for input_file in discover_input_files(input_path):
        records = read_records(input_file)
        for index, record in enumerate(records):
            try:
                sample = convert_record(
                    dataset=args.dataset,
                    split=args.split,
                    record=record,
                    source=str(input_file),
                    index=index,
                )
            except ValueError as exc:
                if str(exc) == "skip_unanswerable":
                    skipped += 1
                    continue
                raise
            if converted < args.skip_samples:
                converted += 1
                continue
            converted += 1
            samples.append(
                apply_context_truncation(
                    sample=sample,
                    tokenizer=tokenizer,
                    max_context_tokens=args.max_context_tokens,
                )
            )
            if args.max_samples is not None and len(samples) >= args.max_samples:
                break
        if args.max_samples is not None and len(samples) >= args.max_samples:
            break

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for sample in samples:
            handle.write(json.dumps(sample.to_dict(), ensure_ascii=False) + "\n")

    print(
        "[preprocess_longqa_transfer] done: "
        f"dataset={args.dataset} split={args.split} wrote={len(samples)} "
        f"skip_samples={args.skip_samples} "
        f"skipped={skipped} output={output_path}"
    )


if __name__ == "__main__":
    main()
