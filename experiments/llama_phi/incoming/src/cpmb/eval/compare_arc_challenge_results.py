from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def read_accuracy(summary_path: Path) -> tuple[float, dict[str, Any]]:
    with summary_path.expanduser().resolve().open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    summary = payload.get("summary", payload)
    return float(summary.get("accuracy", 0.0)), summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Collect ARC-Challenge no_comm/packet/text_teacher accuracy comparison."
    )
    parser.add_argument("--no_comm_summary", type=Path, required=True)
    parser.add_argument("--packet_student_summary", type=Path, required=True)
    parser.add_argument("--text_teacher_summary", type=Path, required=True)
    parser.add_argument("--output_path", type=Path, required=True)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    no_comm_accuracy, no_comm_summary = read_accuracy(args.no_comm_summary)
    packet_accuracy, packet_summary = read_accuracy(args.packet_student_summary)
    text_accuracy, text_summary = read_accuracy(args.text_teacher_summary)

    comparison = {
        "no_comm_accuracy": no_comm_accuracy,
        "packet_student_accuracy": packet_accuracy,
        "text_teacher_accuracy": text_accuracy,
        "direct_text_accuracy": text_accuracy,
        "packet_gain_over_no_comm": packet_accuracy - no_comm_accuracy,
        "gap_packet_to_text": text_accuracy - packet_accuracy,
        "no_comm_summary_path": str(args.no_comm_summary.expanduser().resolve()),
        "packet_student_summary_path": str(args.packet_student_summary.expanduser().resolve()),
        "text_teacher_summary_path": str(args.text_teacher_summary.expanduser().resolve()),
        "counts": {
            "no_comm": no_comm_summary.get("total", 0),
            "packet_student": packet_summary.get("total", 0),
            "text_teacher": text_summary.get("total", 0),
        },
    }
    output_path = args.output_path.expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(comparison, handle, ensure_ascii=False, indent=2)
    print(f"[compare_arc_challenge_results] {json.dumps(comparison, ensure_ascii=False)}")


if __name__ == "__main__":
    main()
