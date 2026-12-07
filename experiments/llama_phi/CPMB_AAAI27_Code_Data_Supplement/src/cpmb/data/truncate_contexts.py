from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

try:
    from cpmb.utils.config import ensure_project_dirs, get_project_paths
except ImportError:
    sys.path.append(str(Path(__file__).resolve().parents[2]))
    from cpmb.utils.config import ensure_project_dirs, get_project_paths


DEFAULT_TOKENIZER_NAME = "meta-llama/Llama-3.1-8B-Instruct"


@dataclass(frozen=True)
class ContextStructure:
    title_line: str
    abstract_line: str
    section_blocks: list[list[str]]


@dataclass(frozen=True)
class TruncationOutcome:
    record: dict[str, Any]
    was_truncated: bool
    question_was_truncated: bool
    original_total_tokens: int
    final_total_tokens: int


def build_arg_parser() -> argparse.ArgumentParser:
    paths = get_project_paths()
    parser = argparse.ArgumentParser(
        description="Truncate Qasper contexts to a fixed question+context token budget."
    )
    parser.add_argument(
        "--input_path",
        type=Path,
        default=paths.data.processed / "qasper" / "qasper_train.jsonl",
        help="Input processed JSONL path.",
    )
    parser.add_argument(
        "--output_path",
        type=Path,
        default=paths.data.truncated / "qasper" / "qasper_train_trunc4096.jsonl",
        help="Output JSONL path for budget-controlled data.",
    )
    parser.add_argument(
        "--tokenizer_name",
        type=str,
        default=DEFAULT_TOKENIZER_NAME,
        help="Hugging Face tokenizer name or local tokenizer path.",
    )
    parser.add_argument(
        "--max_total_tokens",
        type=int,
        default=4096,
        help="Maximum allowed tokens for question + context.",
    )
    parser.add_argument(
        "--max_records",
        type=int,
        default=None,
        help="Only process the first N valid records.",
    )
    parser.add_argument(
        "--pretty",
        action="store_true",
        help="Print a slightly more detailed summary.",
    )
    return parser


def load_tokenizer(tokenizer_name: str) -> Any:
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise ImportError(
            "transformers is required for tokenizer-based truncation."
        ) from exc

    try:
        return AutoTokenizer.from_pretrained(
            tokenizer_name,
            use_fast=True,
            trust_remote_code=True,
        )
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load tokenizer `{tokenizer_name}`. "
            "Ensure the tokenizer exists, dependencies are installed, and "
            "Hugging Face access/auth is available if the repo is gated."
        ) from exc


def as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def build_question_context_text(question: str, context: str) -> str:
    question = question.strip()
    context = context.strip()

    if question and context:
        return f"{question}\n\n{context}"
    return question or context


def count_tokens(tokenizer: Any, text: str) -> int:
    return len(tokenizer.encode(text, add_special_tokens=False))


def count_total_tokens(tokenizer: Any, question: str, context: str) -> int:
    return count_tokens(tokenizer, build_question_context_text(question, context))


def iter_jsonl_records(path: Path, max_records: int | None) -> Iterator[dict[str, Any]]:
    yielded = 0
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            if max_records is not None and yielded >= max_records:
                break

            line = raw_line.strip()
            if not line:
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                print(
                    f"[truncate_contexts] warning: skip invalid JSON at "
                    f"{path}:{line_number}"
                )
                continue

            if not isinstance(record, dict):
                print(
                    f"[truncate_contexts] warning: skip non-object record at "
                    f"{path}:{line_number}"
                )
                continue

            yielded += 1
            yield record


def join_lines(lines: list[str]) -> str:
    return "\n".join(line for line in lines if line).strip()


def parse_context_structure(context: str) -> ContextStructure:
    title_line = ""
    abstract_line = ""
    non_empty_lines = [line.rstrip() for line in context.splitlines() if line.strip()]
    body_lines: list[str] = []

    for line in non_empty_lines:
        stripped = line.strip()
        if not title_line and stripped.startswith("Title:"):
            title_line = stripped
            continue
        if not abstract_line and stripped.startswith("Abstract:"):
            abstract_line = stripped
            continue
        body_lines.append(line.rstrip())

    section_blocks: list[list[str]] = []
    current_section_block: list[str] = []
    free_lines: list[str] = []

    for line in body_lines:
        stripped = line.strip()
        if stripped.startswith("Section:"):
            if free_lines:
                section_blocks.append(free_lines)
                free_lines = []
            if current_section_block:
                section_blocks.append(current_section_block)
            current_section_block = [stripped]
            continue

        if current_section_block:
            current_section_block.append(line.rstrip())
        else:
            free_lines.append(line.rstrip())

    if free_lines:
        section_blocks.append(free_lines)
    if current_section_block:
        section_blocks.append(current_section_block)

    return ContextStructure(
        title_line=title_line,
        abstract_line=abstract_line,
        section_blocks=section_blocks,
    )


def truncate_text_prefix_to_fit(
    tokenizer: Any,
    question: str,
    current_lines: list[str],
    line: str,
    max_total_tokens: int,
) -> str:
    base_lines = list(current_lines)
    left = 0
    right = len(line)
    best = ""

    while left <= right:
        mid = (left + right) // 2
        candidate_line = line[:mid].rstrip()
        candidate_context = join_lines(base_lines + [candidate_line]) if candidate_line else join_lines(base_lines)

        if count_total_tokens(tokenizer, question, candidate_context) <= max_total_tokens:
            best = candidate_line
            left = mid + 1
        else:
            right = mid - 1

    return best


def append_line_with_budget(
    tokenizer: Any,
    question: str,
    current_lines: list[str],
    line: str,
    max_total_tokens: int,
    allow_partial: bool,
) -> tuple[list[str], bool]:
    candidate_lines = current_lines + [line]
    candidate_context = join_lines(candidate_lines)
    if count_total_tokens(tokenizer, question, candidate_context) <= max_total_tokens:
        return candidate_lines, False

    if not allow_partial:
        return current_lines, True

    truncated_line = truncate_text_prefix_to_fit(
        tokenizer=tokenizer,
        question=question,
        current_lines=current_lines,
        line=line,
        max_total_tokens=max_total_tokens,
    )
    if truncated_line:
        return current_lines + [truncated_line], True
    return current_lines, True


def truncate_context_prefix_to_fit(
    tokenizer: Any,
    question: str,
    context: str,
    max_total_tokens: int,
) -> str:
    left = 0
    right = len(context)
    best = ""

    while left <= right:
        mid = (left + right) // 2
        candidate_context = context[:mid].rstrip()
        if count_total_tokens(tokenizer, question, candidate_context) <= max_total_tokens:
            best = candidate_context
            left = mid + 1
        else:
            right = mid - 1

    return best


def truncate_record_to_budget(
    record: dict[str, Any],
    tokenizer: Any,
    max_total_tokens: int,
) -> TruncationOutcome:
    question = as_text(record.get("question"))
    context = as_text(record.get("context"))
    answer = record.get("answer")

    original_total_tokens = count_total_tokens(tokenizer, question, context)
    if original_total_tokens <= max_total_tokens:
        return TruncationOutcome(
            record=dict(record),
            was_truncated=False,
            question_was_truncated=False,
            original_total_tokens=original_total_tokens,
            final_total_tokens=original_total_tokens,
        )

    question_was_truncated = False
    question_token_count = count_tokens(tokenizer, question)
    if question_token_count > max_total_tokens:
        question = truncate_text_prefix_to_fit(
            tokenizer=tokenizer,
            question="",
            current_lines=[],
            line=question,
            max_total_tokens=max_total_tokens,
        )
        question_was_truncated = True
        context = ""
    else:
        structure = parse_context_structure(context)
        retained_lines: list[str] = []
        budget_hit = False

        for line in (structure.title_line, structure.abstract_line):
            if not line:
                continue
            retained_lines, budget_hit = append_line_with_budget(
                tokenizer=tokenizer,
                question=question,
                current_lines=retained_lines,
                line=line,
                max_total_tokens=max_total_tokens,
                allow_partial=True,
            )
            if budget_hit:
                break

        if not budget_hit:
            for block in structure.section_blocks:
                candidate_context = join_lines(retained_lines + block)
                if count_total_tokens(tokenizer, question, candidate_context) <= max_total_tokens:
                    retained_lines.extend(block)
                    continue

                for line in block:
                    allow_partial = not line.strip().startswith("Section:")
                    retained_lines, budget_hit = append_line_with_budget(
                        tokenizer=tokenizer,
                        question=question,
                        current_lines=retained_lines,
                        line=line,
                        max_total_tokens=max_total_tokens,
                        allow_partial=allow_partial,
                    )
                    if budget_hit:
                        break
                break

        context = join_lines(retained_lines)
        if count_total_tokens(tokenizer, question, context) > max_total_tokens:
            context = truncate_context_prefix_to_fit(
                tokenizer=tokenizer,
                question=question,
                context=context,
                max_total_tokens=max_total_tokens,
            )

    final_total_tokens = count_total_tokens(tokenizer, question, context)
    if final_total_tokens > max_total_tokens:
        if count_tokens(tokenizer, question) > max_total_tokens:
            question = truncate_text_prefix_to_fit(
                tokenizer=tokenizer,
                question="",
                current_lines=[],
                line=question,
                max_total_tokens=max_total_tokens,
            )
            context = ""
            question_was_truncated = True
        else:
            context = truncate_context_prefix_to_fit(
                tokenizer=tokenizer,
                question=question,
                context=context,
                max_total_tokens=max_total_tokens,
            )
        final_total_tokens = count_total_tokens(tokenizer, question, context)

    if final_total_tokens > max_total_tokens:
        raise RuntimeError(
            f"Failed to fit record within token budget: id={record.get('id')!r}, "
            f"final_total_tokens={final_total_tokens}, "
            f"max_total_tokens={max_total_tokens}"
        )

    updated_record = dict(record)
    updated_record["question"] = question
    updated_record["context"] = context
    updated_record["answer"] = answer

    return TruncationOutcome(
        record=updated_record,
        was_truncated=True,
        question_was_truncated=question_was_truncated,
        original_total_tokens=original_total_tokens,
        final_total_tokens=final_total_tokens,
    )


def main() -> None:
    ensure_project_dirs()
    args = build_arg_parser().parse_args()

    input_path = args.input_path.expanduser().resolve()
    output_path = args.output_path.expanduser().resolve()

    if not input_path.is_file():
        raise FileNotFoundError(f"Input file does not exist: {input_path}")
    if args.max_total_tokens <= 0:
        raise ValueError("--max_total_tokens must be a positive integer.")
    if args.max_records is not None and args.max_records <= 0:
        raise ValueError("--max_records must be a positive integer.")

    tokenizer = load_tokenizer(args.tokenizer_name)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    processed_records = 0
    truncated_records = 0
    unchanged_records = 0
    question_truncated_records = 0

    with output_path.open("w", encoding="utf-8") as handle:
        for record in iter_jsonl_records(input_path, args.max_records):
            outcome = truncate_record_to_budget(
                record=record,
                tokenizer=tokenizer,
                max_total_tokens=args.max_total_tokens,
            )
            handle.write(json.dumps(outcome.record, ensure_ascii=False) + "\n")

            processed_records += 1
            if outcome.was_truncated:
                truncated_records += 1
            else:
                unchanged_records += 1
            if outcome.question_was_truncated:
                question_truncated_records += 1

    if args.pretty:
        print(f"Input File     : {input_path}")
        print(f"Output File    : {output_path}")
        print(f"Tokenizer      : {args.tokenizer_name}")
        print(f"Max Tokens     : {args.max_total_tokens}")
        print(f"Processed      : {processed_records}")
        print(f"Unchanged      : {unchanged_records}")
        print(f"Truncated      : {truncated_records}")
        print(f"Question Cut   : {question_truncated_records}")
    else:
        print(f"[truncate_contexts] input: {input_path}")
        print(f"[truncate_contexts] output: {output_path}")
        print(f"[truncate_contexts] tokenizer: {args.tokenizer_name}")
        print(f"[truncate_contexts] max_total_tokens: {args.max_total_tokens}")
        print(f"[truncate_contexts] processed: {processed_records}")
        print(f"[truncate_contexts] unchanged: {unchanged_records}")
        print(f"[truncate_contexts] truncated: {truncated_records}")
        print(f"[truncate_contexts] question_truncated: {question_truncated_records}")


if __name__ == "__main__":
    main()
