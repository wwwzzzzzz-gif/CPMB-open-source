from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}, got {type(data)!r}")
    return data


def load_result_rows(input_path: str | Path) -> tuple[list[dict[str, Any]], bool]:
    path = Path(input_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Input file does not exist: {path}")
    if path.suffix.lower() == ".json":
        payload = read_json(path)
        if "aggregated_rows" in payload:
            return list(payload.get("aggregated_rows", [])), True
        if "rows" in payload:
            return list(payload.get("rows", [])), False
        raise ValueError(f"Unsupported JSON bundle format: {path}")
    if path.suffix.lower() == ".csv":
        with path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        aggregated = any("count_runs" in row for row in rows)
        return rows, aggregated
    raise ValueError(f"Unsupported input format: {path.suffix}")


def normalize_scalar(value: Any) -> Any:
    if value == "" or value is None:
        return None
    if isinstance(value, (int, float, bool)):
        return value
    if isinstance(value, str):
        lowered = value.lower()
        if lowered in {"true", "false"}:
            return lowered == "true"
        try:
            if "." in value:
                return float(value)
            return int(value)
        except ValueError:
            return value
    return value


def safe_float(value: Any) -> float | None:
    normalized = normalize_scalar(value)
    if normalized is None or isinstance(normalized, bool):
        return None
    try:
        return float(normalized)
    except (TypeError, ValueError):
        return None


def safe_int(value: Any) -> int | None:
    normalized = normalize_scalar(value)
    if normalized is None or isinstance(normalized, bool):
        return None
    try:
        return int(normalized)
    except (TypeError, ValueError):
        return None


def derive_path_variant(row: dict[str, Any]) -> str:
    baseline_kind = str(row.get("baseline_kind") or "")
    if baseline_kind:
        return baseline_kind
    sender_path = str(row.get("sender_path") or "")
    reader_path = str(row.get("reader_path") or "")
    if sender_path == "simplified":
        return "simplified"
    if sender_path == "final_v2" and reader_path == "legacy":
        return "final_v2_legacy"
    if sender_path == "final_v2" and reader_path == "final_v2":
        return "final_v2_final_v2"
    if sender_path or reader_path:
        return f"{sender_path}_{reader_path}".strip("_")
    return ""


def derive_method_label(row: dict[str, Any]) -> str:
    path_variant = derive_path_variant(row)
    mapping = {
        "no_comm": "no_comm",
        "text_comm": "text_comm",
        "simplified": "simplified",
        "final_v2_legacy": "final_v2+legacy",
        "final_v2_final_v2": "final_v2+final_v2",
    }
    return mapping.get(path_variant, path_variant or "unknown")


def derive_objective_label(row: dict[str, Any]) -> str:
    if row.get("baseline_kind"):
        return "baseline"
    training_objective = str(row.get("training_objective") or "")
    budget_mode = str(row.get("budget_mode") or "")
    kd_schedule_type = str(row.get("kd_schedule_type") or "")
    if "budget" in training_objective or budget_mode not in {"", "off"}:
        return "ce_kd_budget"
    if kd_schedule_type == "linear_warmup":
        return "ce_kd_schedule"
    if kd_schedule_type == "static":
        if training_objective in {"ce_only", "ce_budget"}:
            return "ce"
        return "ce_kd_static"
    if training_objective.startswith("ce"):
        return "ce"
    return training_objective or "unknown"


def metric_field_name(is_aggregated: bool) -> str:
    return "metric_main_mean" if is_aggregated else "metric_main"


def metric_std_field_name(is_aggregated: bool) -> str:
    return "metric_main_std" if is_aggregated else ""


def normalize_table_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    normalized_rows: list[dict[str, Any]] = []
    for row in rows:
        normalized = {key: normalize_scalar(value) for key, value in row.items()}
        normalized["path_variant"] = derive_path_variant(normalized)
        normalized["method_label"] = derive_method_label(normalized)
        normalized["objective_label"] = derive_objective_label(normalized)
        normalized_rows.append(normalized)
    return normalized_rows


def compute_fieldnames(rows: list[dict[str, Any]], priority: list[str]) -> list[str]:
    keys = set()
    for row in rows:
        keys.update(row.keys())
    ordered = [field for field in priority if field in keys]
    remaining = sorted(keys.difference(ordered))
    return ordered + remaining


def write_csv(path: str | Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    output_path = Path(path).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fieldnames})


def format_markdown_cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def write_markdown(path: str | Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    output_path = Path(path).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        if not rows:
            handle.write("| status |\n| --- |\n| no rows |\n")
            return
        handle.write("| " + " | ".join(fieldnames) + " |\n")
        handle.write("| " + " | ".join(["---"] * len(fieldnames)) + " |\n")
        for row in rows:
            values = [format_markdown_cell(row.get(field)) for field in fieldnames]
            handle.write("| " + " | ".join(values) + " |\n")
