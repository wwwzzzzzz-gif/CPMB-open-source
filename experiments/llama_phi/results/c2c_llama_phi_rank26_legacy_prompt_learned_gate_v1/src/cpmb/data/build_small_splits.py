from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

try:
    from cpmb.utils.config import ensure_project_dirs, get_project_paths
except ImportError:
    sys.path.append(str(Path(__file__).resolve().parents[2]))
    from cpmb.utils.config import ensure_project_dirs, get_project_paths


@dataclass(frozen=True)
class SplitJob:
    split_name: str
    input_path: Path
    output_path: Path
    requested_size: int


def build_arg_parser() -> argparse.ArgumentParser:
    paths = get_project_paths()
    processed_dir = paths.data.processed / "qasper"

    parser = argparse.ArgumentParser(
        description="Build small Qasper debug splits from processed JSONL files."
    )
    parser.add_argument(
        "--train_input",
        type=Path,
        default=processed_dir / "qasper_train.jsonl",
        help="Processed train JSONL input path.",
    )
    parser.add_argument(
        "--validation_input",
        type=Path,
        default=processed_dir / "qasper_validation.jsonl",
        help="Processed validation JSONL input path.",
    )
    parser.add_argument(
        "--test_input",
        type=Path,
        default=processed_dir / "qasper_test.jsonl",
        help="Processed test JSONL input path.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=paths.data.splits,
        help="Directory that will contain the small split JSONL files.",
    )
    parser.add_argument(
        "--train_size",
        type=int,
        default=100,
        help="Number of train samples to keep.",
    )
    parser.add_argument(
        "--validation_size",
        type=int,
        default=20,
        help="Number of validation samples to keep.",
    )
    parser.add_argument(
        "--test_size",
        type=int,
        default=20,
        help="Number of test samples to keep.",
    )
    return parser


def iter_jsonl_records(path: Path) -> Iterator[dict[str, object]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON at {path}:{line_number}: {exc.msg}"
                ) from exc

            if not isinstance(record, dict):
                raise ValueError(
                    f"Expected JSON object at {path}:{line_number}, got {type(record)!r}"
                )

            yield record


def write_small_split(job: SplitJob) -> int:
    if not job.input_path.is_file():
        raise FileNotFoundError(f"Input file does not exist: {job.input_path}")

    if job.requested_size <= 0:
        raise ValueError(
            f"{job.split_name} size must be a positive integer, got {job.requested_size}."
        )

    job.output_path.parent.mkdir(parents=True, exist_ok=True)

    written = 0
    exhausted_early = True
    with job.output_path.open("w", encoding="utf-8") as handle:
        for record in iter_jsonl_records(job.input_path):
            if written >= job.requested_size:
                exhausted_early = False
                break

            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            written += 1

    if exhausted_early and written < job.requested_size:
        print(
            f"[build_small_splits] {job.split_name}: requested {job.requested_size} "
            f"but only found {written}; wrote all available samples."
        )

    print(
        f"[build_small_splits] {job.split_name}: wrote {written} samples to "
        f"{job.output_path}"
    )
    return written


def main() -> None:
    ensure_project_dirs()
    args = build_arg_parser().parse_args()

    output_dir = args.output_dir.expanduser().resolve()
    jobs = [
        SplitJob(
            split_name="train",
            input_path=args.train_input.expanduser().resolve(),
            output_path=output_dir / "qasper_train_small.jsonl",
            requested_size=args.train_size,
        ),
        SplitJob(
            split_name="validation",
            input_path=args.validation_input.expanduser().resolve(),
            output_path=output_dir / "qasper_validation_small.jsonl",
            requested_size=args.validation_size,
        ),
        SplitJob(
            split_name="test",
            input_path=args.test_input.expanduser().resolve(),
            output_path=output_dir / "qasper_test_small.jsonl",
            requested_size=args.test_size,
        ),
    ]

    total_written = 0
    for job in jobs:
        total_written += write_small_split(job)

    print(f"[build_small_splits] done: wrote {total_written} samples in total.")


if __name__ == "__main__":
    main()
