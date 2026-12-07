from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Iterable

try:
    from cpmb.utils.config import ensure_project_dirs
except ImportError:
    sys.path.append(str(Path(__file__).resolve().parents[2]))
    from cpmb.utils.config import ensure_project_dirs


SUPPORTED_SUFFIXES = {".json", ".jsonl"}


def normalize_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return " ".join(value.split()).strip()
    if isinstance(value, dict):
        return " ".join(
            item for item in (normalize_text(part) for part in value.values()) if item
        ).strip()
    if isinstance(value, (list, tuple, set)):
        return " ".join(
            item for item in (normalize_text(part) for part in value) if item
        ).strip()
    return str(value).strip()


def as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    return [value]


def unique_nonempty_texts(values: Iterable[Any]) -> list[str]:
    seen: set[str] = set()
    output: list[str] = []
    for value in values:
        text = normalize_text(value)
        if not text or text in seen:
            continue
        seen.add(text)
        output.append(text)
    return output


def read_records(path: Path) -> list[dict[str, Any]]:
    if path.suffix not in SUPPORTED_SUFFIXES:
        raise ValueError(f"Unsupported input file type: {path}")
    with path.open("r", encoding="utf-8") as handle:
        if path.suffix == ".jsonl":
            loaded = [json.loads(line) for line in handle if line.strip()]
        else:
            loaded = json.load(handle)
    if isinstance(loaded, list):
        return [record for record in loaded if isinstance(record, dict)]
    if isinstance(loaded, dict):
        data = loaded.get("data")
        if isinstance(data, list):
            return [record for record in data if isinstance(record, dict)]
        return [loaded]
    raise ValueError(f"Unsupported JSON payload in {path}")


def normalize_supporting_titles(raw_supporting_facts: Any) -> set[str]:
    titles: set[str] = set()
    for item in as_list(raw_supporting_facts):
        title = ""
        if isinstance(item, dict):
            title = normalize_text(item.get("title") or item.get("name"))
        elif isinstance(item, (list, tuple)) and item:
            title = normalize_text(item[0])
        else:
            title = normalize_text(item)
        if title:
            titles.add(title)
    return titles


def coerce_sentences(value: Any) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, dict):
        for key in ("sentences", "text", "paragraph", "paragraph_text"):
            if key in value:
                return coerce_sentences(value.get(key))
        return normalize_text(value)
    return " ".join(
        sentence for sentence in (normalize_text(item) for item in as_list(value)) if sentence
    ).strip()


def build_paragraphs(raw_context: Any) -> list[tuple[str, str]]:
    if isinstance(raw_context, str):
        text = raw_context.strip()
        return [("", text)] if text else []

    paragraphs: list[tuple[str, str]] = []
    if isinstance(raw_context, dict):
        if "context" in raw_context and raw_context.get("context") is not raw_context:
            return build_paragraphs(raw_context.get("context"))
        titles = as_list(raw_context.get("title") or raw_context.get("titles"))
        sentence_groups = as_list(
            raw_context.get("sentences")
            or raw_context.get("paragraphs")
            or raw_context.get("text")
            or raw_context.get("texts")
        )
        if titles or sentence_groups:
            total = max(len(titles), len(sentence_groups))
            for index in range(total):
                title = normalize_text(titles[index]) if index < len(titles) else ""
                body = coerce_sentences(sentence_groups[index]) if index < len(sentence_groups) else ""
                if title or body:
                    paragraphs.append((title, body))
            return paragraphs
        text = normalize_text(raw_context)
        return [("", text)] if text else []

    for item in as_list(raw_context):
        title = ""
        body = ""
        if isinstance(item, dict):
            title = normalize_text(item.get("title") or item.get("name"))
            body = coerce_sentences(
                item.get("sentences")
                or item.get("text")
                or item.get("paragraph")
                or item.get("paragraph_text")
            )
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            title = normalize_text(item[0])
            body = coerce_sentences(item[1])
        else:
            body = normalize_text(item)
        if title or body:
            paragraphs.append((title, body))
    return paragraphs


def order_paragraphs(
    paragraphs: list[tuple[str, str]],
    supporting_facts: Any,
    support_first: bool,
) -> list[tuple[str, str]]:
    if not support_first:
        return paragraphs
    supporting_titles = normalize_supporting_titles(supporting_facts)
    if not supporting_titles:
        return paragraphs
    return [
        paragraph
        for _index, paragraph in sorted(
            enumerate(paragraphs),
            key=lambda item: (0 if item[1][0] in supporting_titles else 1, item[0]),
        )
    ]


def render_context(paragraphs: list[tuple[str, str]], max_context_chars: int | None) -> str:
    blocks = []
    for title, body in paragraphs:
        block = f"[{title}] {body}".strip() if title else body.strip()
        if block:
            blocks.append(block)
    context = "\n\n".join(blocks).strip()
    if max_context_chars is not None:
        context = context[:max_context_chars].rstrip()
    return context


def build_sample(
    record: dict[str, Any],
    *,
    index: int,
    split: str,
    dataset_name: str,
    source: str,
    support_first: bool,
    max_context_chars: int | None,
) -> dict[str, Any]:
    sample_id = normalize_text(
        record.get("id") or record.get("_id") or record.get("question_id") or record.get("qid")
    ) or f"{dataset_name}_{split}_{index}"
    question = normalize_text(record.get("question"))
    answers = unique_nonempty_texts(
        as_list(
            record.get("answers")
            or record.get("gold_answers")
            or record.get("answer")
            or record.get("target")
        )
    )
    answer = normalize_text(record.get("answer")) or (answers[0] if answers else "")
    if answer and answer not in answers:
        answers.insert(0, answer)
    paragraphs = build_paragraphs(record.get("context"))
    ordered_paragraphs = order_paragraphs(
        paragraphs,
        record.get("supporting_facts"),
        support_first,
    )
    context = render_context(ordered_paragraphs, max_context_chars)

    if not question:
        raise ValueError(f"Missing question for source={source} index={index}")
    if not context:
        raise ValueError(f"Missing context for source={source} index={index}")
    if not answer:
        raise ValueError(f"Missing answer for source={source} index={index}")

    return {
        "id": sample_id,
        "dataset": dataset_name,
        "split": split,
        "question": question,
        "context": context,
        "answers": answers or [answer],
        "gold_answers": answers or [answer],
        "answer": answer,
        "supporting_facts": record.get("supporting_facts", []),
        "source": source,
        "context_tokens": len(context.split()),
        "paragraph_count": len(paragraphs),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Preprocess ordinary HotpotQA into CPMB longqa JSONL."
    )
    parser.add_argument("--input_path", type=Path, required=True)
    parser.add_argument("--output_path", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "validation", "test"), required=True)
    parser.add_argument("--dataset_name", type=str, default="hotpotqa_ordinary")
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--max_context_chars", type=int, default=None)
    parser.add_argument("--support_first", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main() -> None:
    ensure_project_dirs()
    args = build_arg_parser().parse_args()
    if args.max_samples is not None and args.max_samples <= 0:
        raise ValueError("--max_samples must be positive when provided.")
    if args.max_context_chars is not None and args.max_context_chars <= 0:
        raise ValueError("--max_context_chars must be positive when provided.")

    random.seed(args.seed)
    input_path = args.input_path.expanduser().resolve()
    output_path = args.output_path.expanduser().resolve()
    records = read_records(input_path)

    samples: list[dict[str, Any]] = []
    skipped = 0
    paragraph_counts: list[int] = []
    context_chars: list[int] = []
    for index, record in enumerate(records):
        try:
            sample = build_sample(
                record,
                index=index,
                split=args.split,
                dataset_name=args.dataset_name,
                source=str(input_path),
                support_first=args.support_first,
                max_context_chars=args.max_context_chars,
            )
        except ValueError as exc:
            skipped += 1
            print(f"[preprocess_hotpotqa_longqa] skip index={index}: {exc}", file=sys.stderr)
            continue
        samples.append(sample)
        paragraph_counts.append(int(sample["paragraph_count"]))
        context_chars.append(len(str(sample["context"])))
        if args.max_samples is not None and len(samples) >= args.max_samples:
            break

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for sample in samples:
            handle.write(json.dumps(sample, ensure_ascii=False) + "\n")

    avg_context_chars = sum(context_chars) / len(context_chars) if context_chars else 0.0
    avg_paragraph_count = sum(paragraph_counts) / len(paragraph_counts) if paragraph_counts else 0.0
    print(
        "[preprocess_hotpotqa_longqa] done: "
        f"input={input_path} output={output_path} split={args.split} "
        f"total_read={len(records)} written={len(samples)} skipped={skipped} "
        f"avg_context_chars={avg_context_chars:.2f} "
        f"avg_paragraph_count={avg_paragraph_count:.2f}"
    )


if __name__ == "__main__":
    main()
