from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


DATASET_LABELS = {
    "openbookqa": "OpenBookQA", "arc_c": "ARC-C", "mmlu_redux": "MMLU-Redux",
    "hotpotqa_lb": "HotpotQA-LB", "musique_lb": "MuSiQue-LB",
    "qasper": "Qasper", "2wiki": "2Wiki",
}
METHODS = ("no_comm", "text_comm", "cpmb", "c2c")


def metric(payload: dict[str, Any], task: str) -> float | None:
    keys = ("accuracy",) if task == "mcqa" else ("token_f1", "f1")
    for key in keys:
        if key in payload:
            return float(payload[key])
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--results_root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    table: dict[str, dict[str, Any]] = {}
    details: dict[str, Any] = {}
    for dataset, spec in config["datasets"].items():
        row = dict(config.get("completed_results", {}).get(dataset, {}))
        details[dataset] = {}
        for method in METHODS:
            path = args.results_root / dataset / method / "summary.json"
            if not path.is_file():
                continue
            payload = json.loads(path.read_text(encoding="utf-8"))
            value = metric(payload, spec["task"])
            if value is not None:
                row[method] = value
            if spec["task"] == "longqa":
                details[dataset][method] = {
                    "em": payload.get("exact_match"),
                    "f1": payload.get("token_f1", payload.get("f1")),
                    "samples": payload.get("total", payload.get("count")),
                }
        table[dataset] = row
    lines = ["| Dataset | No-Comm | Text-Comm / Teacher | CPMB | C2C / KV Baseline |", "|-|-:|-:|-:|-:|"]
    for dataset in DATASET_LABELS:
        row = table[dataset]
        values = ["" if method not in row else f"{row[method]:.4f}" for method in METHODS]
        lines.append(f"| {DATASET_LABELS[dataset]} | " + " | ".join(values) + " |")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    args.output.with_suffix(".json").write_text(
        json.dumps({"table": table, "longqa_details": details}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n".join(lines))


if __name__ == "__main__":
    main()
