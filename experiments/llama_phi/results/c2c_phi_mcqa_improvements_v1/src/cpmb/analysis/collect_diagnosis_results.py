from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
import sys
from pathlib import Path
from typing import Any

try:
    import torch
except ImportError:  # pragma: no cover - collection should still work without torch
    torch = None

try:
    from cpmb.utils.config import ensure_project_dirs
except ImportError:
    sys.path.append(str(Path(__file__).resolve().parents[2]))
    from cpmb.utils.config import ensure_project_dirs


DIAGNOSIS_TYPES = ("baseline", "ce_only", "budget_off", "capacity_up_1")

OUTPUT_COLUMNS = [
    "run_name",
    "objective_type",
    "sender_path",
    "reader_path",
    "packet_length",
    "packet_proj_dim",
    "t_sel",
    "t_cand",
    "receiver_inject_layer_indices",
    "validation_f1",
    "test_f1",
    "avg_gate_value",
    "avg_gate_activation_ratio",
    "avg_packet_norm",
    "avg_packet_slot_count",
    "kd_valid_ratio",
    "budget_proxy_loss",
]


def build_arg_parser() -> argparse.ArgumentParser:
    paths = ensure_project_dirs()
    default_results_root = (
        paths.artifacts_root
        / "results"
        / "diagnosis"
        / "llama_mistral_v03_stage2_diag"
    )
    default_checkpoint_root = (
        paths.checkpoints.train / "llama_mistral_v03_stage2_diag"
    )
    default_output_prefix = (
        paths.artifacts_root
        / "results"
        / "diagnosis"
        / "llama_mistral_v03_stage2_diag_summary"
    )
    parser = argparse.ArgumentParser(
        description="Collect llama_mistral_v03 stage2 diagnosis rows into CSV/Markdown."
    )
    parser.add_argument("--results_root", type=Path, default=default_results_root)
    parser.add_argument("--checkpoint_root", type=Path, default=default_checkpoint_root)
    parser.add_argument("--manifest_path", type=Path, default=None)
    parser.add_argument("--output_prefix", type=Path, default=default_output_prefix)
    parser.add_argument(
        "--include_extra_paths",
        action="store_true",
        help="Append artifact path columns after the required diagnosis table columns.",
    )
    return parser


def read_json(path: Path | None) -> dict[str, Any]:
    if path is None or not path.is_file():
        return {}
    try:
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except Exception:
        return {}
    return data if isinstance(data, dict) else {}


def read_jsonl(path: Path | None) -> list[dict[str, Any]]:
    if path is None or not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(data, dict):
                rows.append(data)
    return rows


def safe_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def first_present(*values: Any) -> Any:
    for value in values:
        if value is None or value == "":
            continue
        return value
    return ""


def stable_json(value: Any) -> str:
    if value in (None, "", [], {}):
        return ""
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def maybe_load_checkpoint(path: Path | None) -> dict[str, Any]:
    if torch is None or path is None or not path.is_file():
        return {}
    try:
        try:
            payload = torch.load(str(path), map_location="cpu", weights_only=False)
        except TypeError:
            payload = torch.load(str(path), map_location="cpu")
    except Exception:
        return {}
    return payload if isinstance(payload, dict) else {}


def infer_objective_type(run_name: str) -> str:
    for objective_type in sorted(DIAGNOSIS_TYPES, key=len, reverse=True):
        pattern = rf"(?:^|_){re.escape(objective_type)}(?:_seed\d+)?$"
        if re.search(pattern, run_name):
            return objective_type
    for objective_type in DIAGNOSIS_TYPES:
        if objective_type in run_name:
            return objective_type
    return ""


def load_manifest_rows(path: Path | None) -> dict[str, dict[str, Any]]:
    if path is None or not path.is_file():
        return {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        return {
            str(row.get("run_name") or ""): row
            for row in csv.DictReader(handle)
            if row.get("run_name")
        }


def scan_summary_paths(results_root: Path) -> dict[str, Path]:
    if not results_root.exists():
        return {}
    paths: dict[str, Path] = {}
    for summary_path in sorted(results_root.rglob("summary.json")):
        if not summary_path.is_file():
            continue
        payload = read_json(summary_path)
        run_name = str(payload.get("run_name") or "")
        if run_name in {"", "test", "validation"}:
            run_name = (
                summary_path.parent.parent.name
                if summary_path.parent.name in {"test", "validation"}
                else summary_path.parent.name
            )
        if run_name:
            paths[run_name] = summary_path
    return paths


def scan_setup_paths(checkpoint_root: Path) -> dict[str, Path]:
    if not checkpoint_root.exists():
        return {}
    return {
        setup_path.parent.name: setup_path
        for setup_path in sorted(checkpoint_root.rglob("experiment_setup.json"))
        if setup_path.is_file()
    }


def resolve_checkpoint_path(
    *,
    run_name: str,
    manifest_row: dict[str, Any],
    summary_payload: dict[str, Any],
    setup_path: Path | None,
    checkpoint_root: Path,
) -> Path | None:
    for value in (
        manifest_row.get("checkpoint_path"),
        summary_payload.get("config", {}).get("checkpoint_path")
        if isinstance(summary_payload.get("config"), dict)
        else None,
    ):
        if value:
            path = Path(str(value)).expanduser().resolve()
            if path.is_file():
                return path
    candidate_dirs = []
    if setup_path is not None:
        candidate_dirs.append(setup_path.parent)
    candidate_dirs.append(checkpoint_root / run_name)
    for directory in candidate_dirs:
        for filename in ("checkpoint_best.pt", "checkpoint_last.pt", "checkpoint_final.pt"):
            candidate = directory / filename
            if candidate.is_file():
                return candidate.resolve()
    return None


def best_validation_row(checkpoint_dir: Path | None) -> dict[str, Any]:
    rows = read_jsonl(checkpoint_dir / "validation_log.jsonl" if checkpoint_dir else None)
    if not rows:
        return {}

    def score(row: dict[str, Any]) -> tuple[float, int]:
        f1 = safe_float(row.get("validation_f1"))
        step = row.get("step")
        try:
            step_value = int(step)
        except (TypeError, ValueError):
            step_value = -1
        return (f1 if f1 is not None else -1.0, step_value)

    return max(rows, key=score)


def last_train_metrics(checkpoint_dir: Path | None, checkpoint_payload: dict[str, Any]) -> dict[str, Any]:
    payload_metrics = checkpoint_payload.get("last_train_metrics")
    if isinstance(payload_metrics, dict) and payload_metrics:
        return payload_metrics
    rows = read_jsonl(checkpoint_dir / "train_log.jsonl" if checkpoint_dir else None)
    return rows[-1] if rows else {}


def build_row(
    *,
    run_name: str,
    manifest_row: dict[str, Any],
    summary_path: Path | None,
    setup_path: Path | None,
    checkpoint_root: Path,
) -> dict[str, Any]:
    summary_payload = read_json(summary_path)
    setup_payload = read_json(setup_path)
    config = summary_payload.get("config", {})
    config = config if isinstance(config, dict) else {}
    setup_config = setup_payload.get("config", {})
    setup_config = setup_config if isinstance(setup_config, dict) else {}
    summary = summary_payload.get("summary", {})
    summary = summary if isinstance(summary, dict) else {}
    runtime_info = summary_payload.get("runtime_info") or setup_payload.get("runtime_info") or {}
    runtime_info = runtime_info if isinstance(runtime_info, dict) else {}
    checkpoint_path = resolve_checkpoint_path(
        run_name=run_name,
        manifest_row=manifest_row,
        summary_payload=summary_payload,
        setup_path=setup_path,
        checkpoint_root=checkpoint_root,
    )
    checkpoint_payload = maybe_load_checkpoint(checkpoint_path)
    checkpoint_dir = checkpoint_path.parent if checkpoint_path is not None else setup_path.parent if setup_path else None
    validation_row = best_validation_row(checkpoint_dir)
    train_metrics = last_train_metrics(checkpoint_dir, checkpoint_payload)
    training_objective_config = checkpoint_payload.get("training_objective_config")
    if not isinstance(training_objective_config, dict):
        training_objective_config = setup_payload.get("training_objective_config", {})
    if not isinstance(training_objective_config, dict):
        training_objective_config = {}

    packet_proj_dim = first_present(
        manifest_row.get("packet_proj_dim"),
        config.get("packet_proj_dim"),
        setup_config.get("packet_proj_dim"),
        runtime_info.get("packet_input_dim"),
        checkpoint_payload.get("packet_input_dim"),
    )
    row = {
        "run_name": run_name,
        "objective_type": first_present(
            manifest_row.get("objective_type"),
            infer_objective_type(run_name),
        ),
        "sender_path": first_present(
            manifest_row.get("sender_path"),
            config.get("sender_path"),
            setup_config.get("sender_path"),
            checkpoint_payload.get("sender_path"),
        ),
        "reader_path": first_present(
            manifest_row.get("reader_path"),
            config.get("reader_path"),
            setup_config.get("reader_path"),
            runtime_info.get("reader_path"),
            checkpoint_payload.get("reader_path"),
        ),
        "packet_length": first_present(
            manifest_row.get("packet_length"),
            config.get("packet_length"),
            setup_config.get("packet_length"),
            summary.get("avg_packet_slot_count"),
        ),
        "packet_proj_dim": packet_proj_dim,
        "t_sel": first_present(manifest_row.get("t_sel"), config.get("t_sel"), setup_config.get("t_sel")),
        "t_cand": first_present(manifest_row.get("t_cand"), config.get("t_cand"), setup_config.get("t_cand")),
        "receiver_inject_layer_indices": stable_json(
            first_present(
                manifest_row.get("receiver_inject_layer_indices"),
                config.get("receiver_inject_layer_indices"),
                setup_config.get("receiver_inject_layer_indices"),
                runtime_info.get("receiver_inject_layer_indices"),
                checkpoint_payload.get("receiver_inject_layer_indices"),
            )
        ),
        "validation_f1": first_present(
            safe_float(validation_row.get("validation_f1")),
            safe_float(checkpoint_payload.get("best_validation_f1")),
        ),
        "test_f1": safe_float(summary.get("f1")),
        "avg_gate_value": first_present(
            safe_float(summary.get("avg_gate_value")),
            safe_float(validation_row.get("validation_avg_gate_value")),
        ),
        "avg_gate_activation_ratio": first_present(
            safe_float(summary.get("avg_gate_activation_ratio")),
            safe_float(validation_row.get("validation_avg_gate_activation_ratio")),
        ),
        "avg_packet_norm": first_present(
            safe_float(summary.get("avg_packet_norm")),
            safe_float(validation_row.get("validation_avg_packet_norm")),
        ),
        "avg_packet_slot_count": first_present(
            safe_float(summary.get("avg_packet_slot_count")),
            safe_float(validation_row.get("validation_avg_packet_slot_count")),
        ),
        "kd_valid_ratio": safe_float(train_metrics.get("kd_valid_ratio")),
        "budget_proxy_loss": first_present(
            safe_float(summary.get("budget_proxy_loss")),
            safe_float(validation_row.get("validation_budget_proxy_loss")),
            safe_float(train_metrics.get("loss_budget")),
        ),
    }
    row.update(
        {
            "kd_schedule_type": first_present(
                manifest_row.get("kd_schedule_type"),
                config.get("kd_schedule_type"),
                setup_config.get("kd_schedule_type"),
                training_objective_config.get("kd_schedule_type"),
            ),
            "budget_mode": first_present(
                manifest_row.get("budget_mode"),
                config.get("budget_mode"),
                setup_config.get("budget_mode"),
                training_objective_config.get("budget_mode"),
            ),
            "summary_path": str(summary_path) if summary_path is not None else "",
            "checkpoint_path": str(checkpoint_path) if checkpoint_path is not None else "",
        }
    )
    return row


def write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in columns})


def format_cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def write_markdown(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        if not rows:
            handle.write("| status |\n| --- |\n| no rows |\n")
            return
        handle.write("| " + " | ".join(columns) + " |\n")
        handle.write("| " + " | ".join(["---"] * len(columns)) + " |\n")
        for row in rows:
            handle.write(
                "| "
                + " | ".join(format_cell(row.get(column)) for column in columns)
                + " |\n"
            )


def summarize_numeric(rows: list[dict[str, Any]], field: str) -> float | None:
    values = [safe_float(row.get(field)) for row in rows]
    filtered = [value for value in values if value is not None]
    if not filtered:
        return None
    return float(statistics.mean(filtered))


def main() -> None:
    args = build_arg_parser().parse_args()
    results_root = args.results_root.expanduser().resolve()
    checkpoint_root = args.checkpoint_root.expanduser().resolve()
    manifest_path = (
        args.manifest_path.expanduser().resolve()
        if args.manifest_path is not None
        else results_root / "manifest.csv"
    )
    output_prefix = args.output_prefix.expanduser().resolve()

    manifest_rows = load_manifest_rows(manifest_path)
    summary_paths = scan_summary_paths(results_root)
    setup_paths = scan_setup_paths(checkpoint_root)
    run_names = sorted(set(manifest_rows).union(summary_paths).union(setup_paths))

    rows = [
        build_row(
            run_name=run_name,
            manifest_row=manifest_rows.get(run_name, {}),
            summary_path=summary_paths.get(run_name),
            setup_path=setup_paths.get(run_name),
            checkpoint_root=checkpoint_root,
        )
        for run_name in run_names
    ]
    rows.sort(
        key=lambda row: (
            DIAGNOSIS_TYPES.index(row["objective_type"])
            if row.get("objective_type") in DIAGNOSIS_TYPES
            else len(DIAGNOSIS_TYPES),
            str(row.get("run_name") or ""),
        )
    )

    columns = list(OUTPUT_COLUMNS)
    if args.include_extra_paths:
        columns.extend(["kd_schedule_type", "budget_mode", "summary_path", "checkpoint_path"])

    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    with output_prefix.with_suffix(".json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "results_root": str(results_root),
                "checkpoint_root": str(checkpoint_root),
                "manifest_path": str(manifest_path) if manifest_path.is_file() else "",
                "rows": rows,
                "summary": {
                    "run_count": len(rows),
                    "mean_test_f1": summarize_numeric(rows, "test_f1"),
                    "mean_validation_f1": summarize_numeric(rows, "validation_f1"),
                },
            },
            handle,
            ensure_ascii=False,
            indent=2,
        )
    write_csv(output_prefix.with_suffix(".csv"), rows, columns)
    write_markdown(output_prefix.with_suffix(".md"), rows, columns)

    print(f"[collect_diagnosis_results] rows={len(rows)}")
    print(f"[collect_diagnosis_results] csv={output_prefix.with_suffix('.csv')}")
    print(f"[collect_diagnosis_results] md={output_prefix.with_suffix('.md')}")
    print(f"[collect_diagnosis_results] json={output_prefix.with_suffix('.json')}")


if __name__ == "__main__":
    main()
