from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

try:
    from cpmb.eval.export_utils import (
        load_result_rows,
        metric_field_name,
        metric_std_field_name,
        normalize_table_rows,
        safe_float,
        safe_int,
        write_csv,
        write_markdown,
    )
except ImportError:
    sys.path.append(str(Path(__file__).resolve().parents[2]))
    from cpmb.eval.export_utils import (
        load_result_rows,
        metric_field_name,
        metric_std_field_name,
        normalize_table_rows,
        safe_float,
        safe_int,
        write_csv,
        write_markdown,
    )


TABLE_NAMES = ["main", "objective", "path", "packet_length", "context_length"]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Slice fixed paper tables from raw or aggregated CPMB result exports."
    )
    parser.add_argument("--input_path", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument(
        "--tables",
        type=str,
        default=",".join(TABLE_NAMES),
        help="Comma-separated table names.",
    )
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--prefer_context_length", type=int, default=16384)
    parser.add_argument("--prefer_packet_length", type=int, default=32)
    parser.add_argument("--prefer_method_label", type=str, default="final_v2+final_v2")
    parser.add_argument("--prefer_objective_label", type=str, default="ce_kd_budget")
    return parser


def sort_key_for_objective(objective_label: str) -> int:
    order = {
        "ce": 0,
        "ce_kd_static": 1,
        "ce_kd_schedule": 2,
        "ce_kd_budget": 3,
    }
    return order.get(objective_label, 100)


def row_score(
    row: dict[str, Any],
    *,
    metric_key: str,
    prefer_context_length: int,
    prefer_packet_length: int,
    prefer_method_label: str,
    prefer_objective_label: str,
) -> tuple[float, ...]:
    context_length = safe_int(row.get("context_length")) or -1
    packet_length = safe_int(row.get("packet_length")) or -1
    metric_value = safe_float(row.get(metric_key)) or -1e9
    method_label = str(row.get("method_label") or "")
    objective_label = str(row.get("objective_label") or "")
    return (
        1.0 if context_length == prefer_context_length else 0.0,
        1.0 if packet_length == prefer_packet_length else 0.0,
        1.0 if method_label == prefer_method_label else 0.0,
        1.0 if objective_label == prefer_objective_label else 0.0,
        -abs(context_length - prefer_context_length) if context_length > 0 else -1e9,
        -abs(packet_length - prefer_packet_length) if packet_length > 0 else -1e9,
        metric_value,
    )


def pick_best_row(
    rows: list[dict[str, Any]],
    *,
    metric_key: str,
    prefer_context_length: int,
    prefer_packet_length: int,
    prefer_method_label: str,
    prefer_objective_label: str,
) -> dict[str, Any] | None:
    if not rows:
        return None
    return max(
        rows,
        key=lambda row: row_score(
            row,
            metric_key=metric_key,
            prefer_context_length=prefer_context_length,
            prefer_packet_length=prefer_packet_length,
            prefer_method_label=prefer_method_label,
            prefer_objective_label=prefer_objective_label,
        ),
    )


def with_fixed_columns(rows: list[dict[str, Any]], field_order: list[str]) -> list[dict[str, Any]]:
    return [{field: row.get(field) for field in field_order} for row in rows]


def select_main_table_rows(
    rows: list[dict[str, Any]],
    *,
    metric_key: str,
    prefer_context_length: int,
    prefer_packet_length: int,
) -> list[dict[str, Any]]:
    method_order = [
        "no_comm",
        "text_comm",
        "simplified",
        "final_v2+legacy",
        "final_v2+final_v2",
    ]
    selected: list[dict[str, Any]] = []
    for method_label in method_order:
        candidates = [
            row
            for row in rows
            if str(row.get("method_label") or "") == method_label
        ]
        row = pick_best_row(
            candidates,
            metric_key=metric_key,
            prefer_context_length=prefer_context_length,
            prefer_packet_length=prefer_packet_length,
            prefer_method_label=method_label,
            prefer_objective_label="ce_kd_budget",
        )
        if row is not None:
            selected.append(row)
    return selected


def select_objective_table_rows(
    rows: list[dict[str, Any]],
    *,
    metric_key: str,
    prefer_context_length: int,
    prefer_packet_length: int,
    prefer_method_label: str,
) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    for objective_label in ["ce", "ce_kd_static", "ce_kd_schedule", "ce_kd_budget"]:
        candidates = [
            row
            for row in rows
            if not row.get("baseline_kind")
            and str(row.get("objective_label") or "") == objective_label
        ]
        row = pick_best_row(
            candidates,
            metric_key=metric_key,
            prefer_context_length=prefer_context_length,
            prefer_packet_length=prefer_packet_length,
            prefer_method_label=prefer_method_label,
            prefer_objective_label=objective_label,
        )
        if row is not None:
            selected.append(row)
    return selected


def select_path_table_rows(
    rows: list[dict[str, Any]],
    *,
    metric_key: str,
    prefer_context_length: int,
    prefer_packet_length: int,
    prefer_objective_label: str,
) -> list[dict[str, Any]]:
    method_order = [
        "no_comm",
        "text_comm",
        "simplified",
        "final_v2+legacy",
        "final_v2+final_v2",
    ]
    selected: list[dict[str, Any]] = []
    for method_label in method_order:
        candidates = [
            row
            for row in rows
            if str(row.get("method_label") or "") == method_label
        ]
        row = pick_best_row(
            candidates,
            metric_key=metric_key,
            prefer_context_length=prefer_context_length,
            prefer_packet_length=prefer_packet_length,
            prefer_method_label=method_label,
            prefer_objective_label=prefer_objective_label,
        )
        if row is not None:
            selected.append(row)
    return selected


def select_packet_table_rows(
    rows: list[dict[str, Any]],
    *,
    metric_key: str,
    prefer_context_length: int,
    prefer_method_label: str,
    prefer_objective_label: str,
) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    packet_lengths = sorted(
        {
            packet_length
            for packet_length in (
                safe_int(row.get("packet_length")) for row in rows
            )
            if packet_length is not None
        }
    )
    for packet_length in packet_lengths:
        candidates = [
            row
            for row in rows
            if safe_int(row.get("packet_length")) == packet_length
            and not row.get("baseline_kind")
        ]
        row = pick_best_row(
            candidates,
            metric_key=metric_key,
            prefer_context_length=prefer_context_length,
            prefer_packet_length=packet_length,
            prefer_method_label=prefer_method_label,
            prefer_objective_label=prefer_objective_label,
        )
        if row is not None:
            selected.append(row)
    return selected


def select_context_table_rows(
    rows: list[dict[str, Any]],
    *,
    metric_key: str,
    prefer_packet_length: int,
    prefer_method_label: str,
    prefer_objective_label: str,
) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    context_lengths = sorted(
        {
            context_length
            for context_length in (
                safe_int(row.get("context_length")) for row in rows
            )
            if context_length is not None
        }
    )
    for context_length in context_lengths:
        candidates = [
            row
            for row in rows
            if safe_int(row.get("context_length")) == context_length
            and not row.get("baseline_kind")
        ]
        row = pick_best_row(
            candidates,
            metric_key=metric_key,
            prefer_context_length=context_length,
            prefer_packet_length=prefer_packet_length,
            prefer_method_label=prefer_method_label,
            prefer_objective_label=prefer_objective_label,
        )
        if row is not None:
            selected.append(row)
    return selected


def table_columns(table_name: str, is_aggregated: bool) -> list[str]:
    metric_key = metric_field_name(is_aggregated)
    metric_std_key = metric_std_field_name(is_aggregated)
    base_columns = {
        "main": [
            "method_label",
            "objective_label",
            "split",
            "context_length",
            "packet_length",
            metric_key,
            "f1_mean" if is_aggregated else "f1",
            "exact_match_mean" if is_aggregated else "exact_match",
            "avg_selected_token_count_mean" if is_aggregated else "avg_selected_token_count",
            "avg_packet_slot_count_mean" if is_aggregated else "avg_packet_slot_count",
            "avg_gate_value_mean" if is_aggregated else "avg_gate_value",
            "budget_proxy_loss_mean" if is_aggregated else "budget_proxy_loss",
        ],
        "objective": [
            "objective_label",
            "method_label",
            "context_length",
            "packet_length",
            metric_key,
            "f1_mean" if is_aggregated else "f1",
            "avg_selected_token_count_mean" if is_aggregated else "avg_selected_token_count",
            "avg_packet_slot_count_mean" if is_aggregated else "avg_packet_slot_count",
            "budget_proxy_loss_mean" if is_aggregated else "budget_proxy_loss",
        ],
        "path": [
            "method_label",
            "objective_label",
            "context_length",
            "packet_length",
            metric_key,
            "f1_mean" if is_aggregated else "f1",
            "avg_selected_token_count_mean" if is_aggregated else "avg_selected_token_count",
            "avg_packet_slot_count_mean" if is_aggregated else "avg_packet_slot_count",
            "avg_gate_value_mean" if is_aggregated else "avg_gate_value",
        ],
        "packet_length": [
            "packet_length",
            "method_label",
            "objective_label",
            metric_key,
            "f1_mean" if is_aggregated else "f1",
            "avg_selected_token_count_mean" if is_aggregated else "avg_selected_token_count",
            "avg_packet_slot_count_mean" if is_aggregated else "avg_packet_slot_count",
            "avg_gate_value_mean" if is_aggregated else "avg_gate_value",
        ],
        "context_length": [
            "context_length",
            "method_label",
            "objective_label",
            metric_key,
            "f1_mean" if is_aggregated else "f1",
            "avg_selected_token_count_mean" if is_aggregated else "avg_selected_token_count",
            "avg_packet_slot_count_mean" if is_aggregated else "avg_packet_slot_count",
            "avg_gate_value_mean" if is_aggregated else "avg_gate_value",
        ],
    }
    columns = list(base_columns[table_name])
    if metric_std_key:
        insert_index = columns.index(metric_key) + 1
        columns.insert(insert_index, metric_std_key)
    return columns


def main() -> None:
    args = build_arg_parser().parse_args()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    rows, is_aggregated = load_result_rows(args.input_path)
    rows = normalize_table_rows(rows)
    rows = [row for row in rows if str(row.get("split") or args.split) == args.split]
    metric_key = metric_field_name(is_aggregated)

    selectors = {
        "main": lambda: select_main_table_rows(
            rows,
            metric_key=metric_key,
            prefer_context_length=args.prefer_context_length,
            prefer_packet_length=args.prefer_packet_length,
        ),
        "objective": lambda: select_objective_table_rows(
            rows,
            metric_key=metric_key,
            prefer_context_length=args.prefer_context_length,
            prefer_packet_length=args.prefer_packet_length,
            prefer_method_label=args.prefer_method_label,
        ),
        "path": lambda: select_path_table_rows(
            rows,
            metric_key=metric_key,
            prefer_context_length=args.prefer_context_length,
            prefer_packet_length=args.prefer_packet_length,
            prefer_objective_label=args.prefer_objective_label,
        ),
        "packet_length": lambda: select_packet_table_rows(
            rows,
            metric_key=metric_key,
            prefer_context_length=args.prefer_context_length,
            prefer_method_label=args.prefer_method_label,
            prefer_objective_label=args.prefer_objective_label,
        ),
        "context_length": lambda: select_context_table_rows(
            rows,
            metric_key=metric_key,
            prefer_packet_length=args.prefer_packet_length,
            prefer_method_label=args.prefer_method_label,
            prefer_objective_label=args.prefer_objective_label,
        ),
    }

    table_names = [name.strip() for name in args.tables.split(",") if name.strip()]
    manifest: dict[str, Any] = {}
    for table_name in table_names:
        if table_name not in selectors:
            raise ValueError(f"unknown table: {table_name}")
        selected_rows = selectors[table_name]()
        columns = table_columns(table_name, is_aggregated)
        fieldnames = columns
        ordered_rows = with_fixed_columns(selected_rows, fieldnames)
        csv_path = output_dir / f"{table_name}.csv"
        md_path = output_dir / f"{table_name}.md"
        write_csv(csv_path, ordered_rows, fieldnames)
        write_markdown(md_path, ordered_rows, fieldnames)
        manifest[table_name] = {
            "csv_path": str(csv_path),
            "md_path": str(md_path),
            "row_count": len(ordered_rows),
            "fieldnames": fieldnames,
        }

    manifest_path = output_dir / "table_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
    print(f"[slice_tables] output_dir={output_dir}")
    print(f"[slice_tables] manifest={manifest_path}")


if __name__ == "__main__":
    main()
