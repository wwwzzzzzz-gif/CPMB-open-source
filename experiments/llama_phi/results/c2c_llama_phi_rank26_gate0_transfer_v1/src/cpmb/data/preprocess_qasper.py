from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from itertools import zip_longest
from pathlib import Path
from typing import Any, Iterable

try:
    from cpmb.utils.config import ensure_project_dirs, get_project_paths
except ImportError:
    # Allows direct execution via:
    # python cpmb/src/cpmb/data/preprocess_qasper.py
    sys.path.append(str(Path(__file__).resolve().parents[2]))
    from cpmb.utils.config import ensure_project_dirs, get_project_paths


MIN_CONTEXT_CHARS = 32
SUPPORTED_SUFFIXES = {".json", ".jsonl", ".parquet"}


@dataclass(frozen=True)
class ProcessedSample:
    sample_id: str
    question: str
    context: str
    answer: str
    answers: list[str]

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.sample_id,
            "question": self.question,
            "context": self.context,
            "answer": self.answer,
            "answers": self.answers,
        }


def build_arg_parser() -> argparse.ArgumentParser:
    paths = get_project_paths()
    parser = argparse.ArgumentParser(
        description="Preprocess Qasper raw files into normalized JSONL samples."
    )
    parser.add_argument(
        "--input_path",
        type=Path,
        default=paths.data.raw / "qasper",
        help="Path to a raw Qasper file or a directory that contains raw files.",
    )
    parser.add_argument(
        "--output_path",
        type=Path,
        default=paths.data.processed / "qasper",
        help="Output file or directory for processed JSONL data.",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="Optional cap on the number of processed samples to emit.",
    )
    return parser


def normalize_text(value: Any) -> str:
    """Convert nested / noisy values into a compact string."""

    if value is None:
        return ""

    if isinstance(value, str):
        cleaned = " ".join(value.split())
        return cleaned.strip()

    if isinstance(value, dict):
        parts = [normalize_text(item) for item in value.values()]
        return " ".join(part for part in parts if part).strip()

    if isinstance(value, (list, tuple, set)):
        parts = [normalize_text(item) for item in value]
        return " ".join(part for part in parts if part).strip()

    return str(value).strip()


def as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    return [value]


def is_meaningful_heading(value: str) -> bool:
    stripped = value.strip()
    if not stripped:
        return False
    return any(char.isalnum() for char in stripped)


def extract_sections(full_text: Any) -> list[tuple[str, list[str]]]:
    """
    Convert different Qasper full_text layouts into:
    [(section_name, [paragraph, ...]), ...]

    The official parquet export stores `full_text` as a dict with parallel
    `section_name` and `paragraphs` lists. Some alternate exports flatten it
    into a list of section dicts, so both shapes are handled here.
    """

    sections: list[tuple[str, list[str]]] = []

    if isinstance(full_text, dict):
        nested_sections = full_text.get("sections")
        if isinstance(nested_sections, list) and any(
            isinstance(item, dict) for item in nested_sections
        ):
            return extract_sections(nested_sections)

        section_names = as_list(
            full_text.get("section_name")
            or full_text.get("section_names")
        )
        paragraphs_by_section = as_list(
            full_text.get("paragraphs")
            or full_text.get("section_text")
            or full_text.get("texts")
        )

        for name, paragraphs in zip_longest(
            section_names,
            paragraphs_by_section,
            fillvalue=[],
        ):
            normalized_paragraphs = [
                paragraph
                for paragraph in (normalize_text(item) for item in as_list(paragraphs))
                if paragraph
            ]
            sections.append((normalize_text(name), normalized_paragraphs))

        return sections

    for item in as_list(full_text):
        if not isinstance(item, dict):
            text = normalize_text(item)
            if text:
                sections.append(("", [text]))
            continue

        name = normalize_text(
            item.get("section_name")
            or item.get("section_title")
            or item.get("heading")
            or item.get("title")
        )
        paragraphs = item.get("paragraphs") or item.get("section_text") or item.get("text")
        normalized_paragraphs = [
            paragraph
            for paragraph in (normalize_text(part) for part in as_list(paragraphs))
            if paragraph
        ]
        sections.append((name, normalized_paragraphs))

    return sections


def build_context(record: dict[str, Any]) -> str:
    parts: list[str] = []

    title = normalize_text(record.get("title"))
    if title:
        parts.append(f"Title: {title}")

    abstract = normalize_text(record.get("abstract"))
    if abstract:
        parts.append(f"Abstract: {abstract}")

    for section_name, paragraphs in extract_sections(record.get("full_text")):
        if is_meaningful_heading(section_name):
            parts.append(f"Section: {section_name}")
        parts.extend(paragraphs)

    return "\n".join(parts).strip()


def has_full_text_content(record: dict[str, Any]) -> bool:
    sections = extract_sections(record.get("full_text"))
    return any(paragraphs for _, paragraphs in sections)


def normalize_answer(answer_candidate: Any) -> str:
    if answer_candidate is None:
        return ""

    if isinstance(answer_candidate, str):
        return normalize_text(answer_candidate)

    if isinstance(answer_candidate, dict):
        nested_answer = answer_candidate.get("answer")
        if nested_answer is not None and nested_answer is not answer_candidate:
            normalized_nested = select_answer_text(nested_answer)
            if normalized_nested:
                return normalized_nested

        if answer_candidate.get("unanswerable") is True:
            return "unanswerable"

        yes_no = answer_candidate.get("yes_no")
        if isinstance(yes_no, bool):
            return "yes" if yes_no else "no"

        free_form = normalize_text(answer_candidate.get("free_form_answer"))
        if free_form:
            return free_form

        extractive = normalize_text(answer_candidate.get("extractive_spans"))
        if extractive:
            return extractive

        return normalize_text(answer_candidate)

    if isinstance(answer_candidate, (list, tuple)):
        return select_answer_text(answer_candidate)

    return normalize_text(answer_candidate)


def select_answer_text(answer_payload: Any) -> str:
    answers = select_answer_texts(answer_payload)
    return answers[0] if answers else ""


def select_answer_texts(answer_payload: Any) -> list[str]:
    answers: list[str] = []
    for candidate in as_list(answer_payload):
        normalized = normalize_answer(candidate)
        if normalized and normalized not in answers:
            answers.append(normalized)
    return answers


def iter_question_records(record: dict[str, Any]) -> Iterable[dict[str, Any]]:
    """
    Yield question-level records.

    Official Qasper rows are paper-level with question arrays under `qas`.
    Some exports are already question-level; those are passed through.
    """

    qas = record.get("qas")
    if isinstance(qas, list):
        for item in qas:
            if not isinstance(item, dict):
                continue
            yield {
                "question": item.get("question"),
                "question_id": item.get("question_id"),
                "answers": item.get("answers") or item.get("answer"),
            }
        return

    if not isinstance(qas, dict):
        yield {
            "question": record.get("question"),
            "question_id": record.get("question_id"),
            "answers": (
                record.get("answers")
                or record.get("answer")
                or record.get("answer_text")
            ),
        }
        return

    questions = as_list(qas.get("question"))
    question_ids = as_list(qas.get("question_id"))
    answers = as_list(qas.get("answers") or qas.get("answer"))

    total = max(len(questions), len(question_ids), len(answers))
    for index in range(total):
        yield {
            "question": questions[index] if index < len(questions) else None,
            "question_id": question_ids[index] if index < len(question_ids) else None,
            "answers": answers[index] if index < len(answers) else None,
        }


def build_sample_id(paper_id: str, question_id: str, question_index: int) -> str:
    if question_id:
        return question_id
    if paper_id:
        return f"{paper_id}_q{question_index}"
    return f"qasper_q{question_index}"


def convert_record_to_samples(record: dict[str, Any]) -> list[ProcessedSample]:
    paper_id = normalize_text(record.get("id"))
    if not has_full_text_content(record):
        return []

    context = build_context(record)
    if len(context) < MIN_CONTEXT_CHARS:
        return []

    samples: list[ProcessedSample] = []
    for index, question_record in enumerate(iter_question_records(record)):
        question = normalize_text(question_record.get("question"))
        answers = select_answer_texts(question_record.get("answers"))
        answer = answers[0] if answers else ""
        question_id = normalize_text(question_record.get("question_id"))

        if not question or not answer:
            continue

        samples.append(
            ProcessedSample(
                sample_id=build_sample_id(paper_id, question_id, index),
                question=question,
                context=context,
                answer=answer,
                answers=answers,
            )
        )

    return samples


def read_json_records(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        if path.suffix == ".jsonl":
            records = [json.loads(line) for line in handle if line.strip()]
        else:
            loaded = json.load(handle)
            if isinstance(loaded, list):
                records = loaded
            elif isinstance(loaded, dict):
                if "data" in loaded and isinstance(loaded["data"], list):
                    records = loaded["data"]
                elif all(isinstance(value, list) for value in loaded.values()):
                    merged: list[dict[str, Any]] = []
                    for value in loaded.values():
                        merged.extend(value)
                    records = merged
                else:
                    records = [loaded]
            else:
                raise ValueError(f"Unsupported JSON payload in {path}")

    return [record for record in records if isinstance(record, dict)]


def read_parquet_records(path: Path) -> list[dict[str, Any]]:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ImportError(
            "pyarrow is required to read parquet Qasper files. Install dependencies first."
        ) from exc

    table = pq.read_table(path)
    records = table.to_pylist()
    return [record for record in records if isinstance(record, dict)]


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
            for path in input_path.iterdir()
            if path.is_file() and path.suffix in SUPPORTED_SUFFIXES
        )
        if not files:
            raise FileNotFoundError(f"No supported raw files found in: {input_path}")
        return files

    raise FileNotFoundError(f"Input path does not exist: {input_path}")


def infer_output_file(input_file: Path, output_path: Path) -> Path:
    if output_path.suffix == ".jsonl":
        output_path.parent.mkdir(parents=True, exist_ok=True)
        return output_path

    output_path.mkdir(parents=True, exist_ok=True)
    stem = input_file.stem
    if stem.startswith("qasper_"):
        name = f"{stem}.jsonl"
    else:
        name = f"qasper_{stem}.jsonl"
    return output_path / name


def write_samples(samples: Iterable[ProcessedSample], output_file: Path) -> int:
    count = 0
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("w", encoding="utf-8") as handle:
        for sample in samples:
            handle.write(json.dumps(sample.to_dict(), ensure_ascii=False) + "\n")
            count += 1
    return count


def process_file(input_file: Path, output_file: Path, max_samples: int | None) -> int:
    raw_records = read_records(input_file)
    processed_samples: list[ProcessedSample] = []

    for record in raw_records:
        processed_samples.extend(convert_record_to_samples(record))
        if max_samples is not None and len(processed_samples) >= max_samples:
            processed_samples = processed_samples[:max_samples]
            break

    return write_samples(processed_samples, output_file)


def main() -> None:
    ensure_project_dirs()
    args = build_arg_parser().parse_args()

    input_path = args.input_path.expanduser().resolve()
    output_path = args.output_path.expanduser().resolve()
    max_samples = args.max_samples

    if max_samples is not None and max_samples <= 0:
        raise ValueError("--max_samples must be a positive integer.")

    input_files = discover_input_files(input_path)
    if len(input_files) > 1 and output_path.suffix == ".jsonl":
        raise ValueError(
            "When --input_path is a directory, --output_path must be a directory too."
        )

    total_written = 0

    for input_file in input_files:
        remaining_budget = None if max_samples is None else max_samples - total_written
        if remaining_budget is not None and remaining_budget <= 0:
            break

        output_file = infer_output_file(input_file, output_path)
        written = process_file(
            input_file=input_file,
            output_file=output_file,
            max_samples=remaining_budget,
        )
        total_written += written
        print(
            f"[preprocess_qasper] {input_file.name} -> {output_file} "
            f"({written} samples)"
        )

    print(f"[preprocess_qasper] done: wrote {total_written} samples.")


if __name__ == "__main__":
    main()
