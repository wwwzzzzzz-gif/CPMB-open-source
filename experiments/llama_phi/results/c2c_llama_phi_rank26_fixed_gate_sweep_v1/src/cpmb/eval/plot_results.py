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
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plot CPMB experiment summaries from aggregated or raw exports."
    )
    parser.add_argument("--input_path", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--prefer_context_length", type=int, default=16384)
    parser.add_argument("--prefer_packet_length", type=int, default=32)
    parser.add_argument("--prefer_method_label", type=str, default="final_v2+final_v2")
    parser.add_argument("--prefer_objective_label", type=str, default="ce_kd_budget")
    return parser


def best_row(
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

    def score(row: dict[str, Any]) -> tuple[float, ...]:
        metric_value = safe_float(row.get(metric_key)) or -1e9
        context_length = safe_int(row.get("context_length")) or -1
        packet_length = safe_int(row.get("packet_length")) or -1
        return (
            1.0 if context_length == prefer_context_length else 0.0,
            1.0 if packet_length == prefer_packet_length else 0.0,
            1.0 if str(row.get("method_label") or "") == prefer_method_label else 0.0,
            1.0 if str(row.get("objective_label") or "") == prefer_objective_label else 0.0,
            metric_value,
        )

    return max(rows, key=score)


def select_by_x(
    rows: list[dict[str, Any]],
    *,
    x_key: str,
    metric_key: str,
    prefer_context_length: int,
    prefer_packet_length: int,
    prefer_method_label: str,
    prefer_objective_label: str,
    include_baselines: bool = False,
) -> list[dict[str, Any]]:
    values = sorted(
        {
            row.get(x_key)
            for row in rows
            if row.get(x_key) is not None
            and (include_baselines or not row.get("baseline_kind"))
        },
        key=lambda value: (safe_int(value) is None, safe_int(value) or 0, str(value)),
    )
    selected: list[dict[str, Any]] = []
    for value in values:
        candidates = [
            row
            for row in rows
            if row.get(x_key) == value
            and (include_baselines or not row.get("baseline_kind"))
        ]
        row = best_row(
            candidates,
            metric_key=metric_key,
            prefer_context_length=prefer_context_length,
            prefer_packet_length=prefer_packet_length,
            prefer_method_label=prefer_method_label,
            prefer_objective_label=prefer_objective_label,
        )
        if row is not None:
            selected.append(row)
    return selected


def select_objective_rows(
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
            if str(row.get("objective_label") or "") == objective_label
            and not row.get("baseline_kind")
        ]
        row = best_row(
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


def select_path_rows(
    rows: list[dict[str, Any]],
    *,
    metric_key: str,
    prefer_context_length: int,
    prefer_packet_length: int,
    prefer_objective_label: str,
) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    for method_label in [
        "no_comm",
        "text_comm",
        "simplified",
        "final_v2+legacy",
        "final_v2+final_v2",
    ]:
        candidates = [
            row for row in rows if str(row.get("method_label") or "") == method_label
        ]
        row = best_row(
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


def plot_series_with_pillow(
    *,
    rows: list[dict[str, Any]],
    x_key: str,
    x_label: str,
    metric_key: str,
    metric_std_key: str,
    title: str,
    output_path: Path,
    categorical: bool,
) -> None:
    from PIL import Image, ImageDraw, ImageFont

    if not rows:
        return

    width, height = 960, 600
    margin_left, margin_right = 90, 40
    margin_top, margin_bottom = 70, 90
    plot_left = margin_left
    plot_top = margin_top
    plot_right = width - margin_right
    plot_bottom = height - margin_bottom
    plot_width = plot_right - plot_left
    plot_height = plot_bottom - plot_top

    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    line_color = "#4C78A8"
    grid_color = "#D0D7DE"
    axis_color = "#222222"

    x_values = [row.get(x_key) for row in rows]
    y_values = [safe_float(row.get(metric_key)) or 0.0 for row in rows]
    y_errors = [safe_float(row.get(metric_std_key)) or 0.0 for row in rows] if metric_std_key else None

    y_min = min(0.0, min((value - err) for value, err in zip(y_values, y_errors or [0.0] * len(y_values))))
    y_max = max((value + err) for value, err in zip(y_values, y_errors or [0.0] * len(y_values)))
    if y_max <= y_min:
        y_max = y_min + 1.0

    def y_to_px(value: float) -> int:
        ratio = (value - y_min) / (y_max - y_min)
        return int(plot_bottom - ratio * plot_height)

    def text_width(text: str) -> int:
        bbox = draw.textbbox((0, 0), text, font=font)
        return int(bbox[2] - bbox[0])

    draw.line((plot_left, plot_top, plot_left, plot_bottom), fill=axis_color, width=2)
    draw.line((plot_left, plot_bottom, plot_right, plot_bottom), fill=axis_color, width=2)

    for tick_index in range(5):
        value = y_min + (y_max - y_min) * tick_index / 4
        y_px = y_to_px(value)
        draw.line((plot_left, y_px, plot_right, y_px), fill=grid_color, width=1)
        label = f"{value:.3f}"
        draw.text((plot_left - text_width(label) - 8, y_px - 6), label, fill=axis_color, font=font)

    if categorical:
        count = max(len(x_values), 1)
        slot_width = plot_width / count
        bar_width = max(int(slot_width * 0.55), 12)
        for index, (x_value, y_value) in enumerate(zip(x_values, y_values)):
            center_x = int(plot_left + slot_width * (index + 0.5))
            top_y = y_to_px(y_value)
            draw.rectangle(
                (
                    center_x - bar_width // 2,
                    top_y,
                    center_x + bar_width // 2,
                    plot_bottom,
                ),
                fill=line_color,
                outline=line_color,
            )
            if y_errors:
                err = y_errors[index]
                err_top = y_to_px(y_value + err)
                err_bottom = y_to_px(y_value - err)
                draw.line((center_x, err_top, center_x, err_bottom), fill=axis_color, width=2)
                draw.line((center_x - 5, err_top, center_x + 5, err_top), fill=axis_color, width=2)
                draw.line((center_x - 5, err_bottom, center_x + 5, err_bottom), fill=axis_color, width=2)
            label = str(x_value)
            draw.text((center_x - text_width(label) // 2, plot_bottom + 10), label, fill=axis_color, font=font)
    else:
        count = max(len(x_values), 1)
        x_positions: list[int] = []
        for index, x_value in enumerate(x_values):
            if count == 1:
                center_x = plot_left + plot_width // 2
            else:
                center_x = int(plot_left + plot_width * index / (count - 1))
            x_positions.append(center_x)
            label = str(x_value)
            draw.text((center_x - text_width(label) // 2, plot_bottom + 10), label, fill=axis_color, font=font)
        for index in range(len(x_positions) - 1):
            draw.line(
                (
                    x_positions[index],
                    y_to_px(y_values[index]),
                    x_positions[index + 1],
                    y_to_px(y_values[index + 1]),
                ),
                fill=line_color,
                width=3,
            )
        for index, center_x in enumerate(x_positions):
            y_px = y_to_px(y_values[index])
            draw.ellipse((center_x - 5, y_px - 5, center_x + 5, y_px + 5), fill=line_color, outline=line_color)
            if y_errors:
                err = y_errors[index]
                err_top = y_to_px(y_values[index] + err)
                err_bottom = y_to_px(y_values[index] - err)
                draw.line((center_x, err_top, center_x, err_bottom), fill=axis_color, width=2)
                draw.line((center_x - 5, err_top, center_x + 5, err_top), fill=axis_color, width=2)
                draw.line((center_x - 5, err_bottom, center_x + 5, err_bottom), fill=axis_color, width=2)

    draw.text((plot_left, 18), title, fill=axis_color, font=font)
    draw.text((plot_left, height - 30), x_label, fill=axis_color, font=font)
    draw.text((20, plot_top - 16), metric_key, fill=axis_color, font=font)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)


def plot_series(
    *,
    rows: list[dict[str, Any]],
    x_key: str,
    x_label: str,
    metric_key: str,
    metric_std_key: str,
    title: str,
    output_path: Path,
    categorical: bool,
) -> None:
    if not rows:
        return
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        x_values = [row.get(x_key) for row in rows]
        y_values = [safe_float(row.get(metric_key)) or 0.0 for row in rows]
        y_errors = [safe_float(row.get(metric_std_key)) or 0.0 for row in rows] if metric_std_key else None

        plt.figure(figsize=(7, 4))
        if categorical:
            positions = list(range(len(x_values)))
            plt.bar(positions, y_values, yerr=y_errors, color="#4C78A8", alpha=0.9)
            plt.xticks(positions, [str(value) for value in x_values], rotation=20, ha="right")
        else:
            plt.plot(x_values, y_values, marker="o", color="#4C78A8", linewidth=2)
            if y_errors:
                plt.fill_between(
                    x_values,
                    [value - err for value, err in zip(y_values, y_errors)],
                    [value + err for value, err in zip(y_values, y_errors)],
                    color="#4C78A8",
                    alpha=0.2,
                )
        plt.xlabel(x_label)
        plt.ylabel(metric_key)
        plt.title(title)
        plt.grid(alpha=0.25)
        plt.tight_layout()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=160)
        plt.close()
        return
    except ModuleNotFoundError:
        plot_series_with_pillow(
            rows=rows,
            x_key=x_key,
            x_label=x_label,
            metric_key=metric_key,
            metric_std_key=metric_std_key,
            title=title,
            output_path=output_path,
            categorical=categorical,
        )


def main() -> None:
    args = build_arg_parser().parse_args()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    rows, is_aggregated = load_result_rows(args.input_path)
    rows = normalize_table_rows(rows)
    rows = [row for row in rows if str(row.get("split") or args.split) == args.split]
    metric_key = metric_field_name(is_aggregated)
    metric_std_key = metric_std_field_name(is_aggregated)

    packet_rows = select_by_x(
        rows,
        x_key="packet_length",
        metric_key=metric_key,
        prefer_context_length=args.prefer_context_length,
        prefer_packet_length=args.prefer_packet_length,
        prefer_method_label=args.prefer_method_label,
        prefer_objective_label=args.prefer_objective_label,
    )
    context_rows = select_by_x(
        rows,
        x_key="context_length",
        metric_key=metric_key,
        prefer_context_length=args.prefer_context_length,
        prefer_packet_length=args.prefer_packet_length,
        prefer_method_label=args.prefer_method_label,
        prefer_objective_label=args.prefer_objective_label,
    )
    objective_rows = select_objective_rows(
        rows,
        metric_key=metric_key,
        prefer_context_length=args.prefer_context_length,
        prefer_packet_length=args.prefer_packet_length,
        prefer_method_label=args.prefer_method_label,
    )
    path_rows = select_path_rows(
        rows,
        metric_key=metric_key,
        prefer_context_length=args.prefer_context_length,
        prefer_packet_length=args.prefer_packet_length,
        prefer_objective_label=args.prefer_objective_label,
    )

    plots = [
        (
            packet_rows,
            "packet_length",
            "packet_length",
            "Packet Length Ablation",
            output_dir / "packet_length.png",
            False,
        ),
        (
            context_rows,
            "context_length",
            "context_length",
            "Context Length Ablation",
            output_dir / "context_length.png",
            False,
        ),
        (
            objective_rows,
            "objective_label",
            "objective",
            "Objective Comparison",
            output_dir / "objective.png",
            True,
        ),
        (
            path_rows,
            "method_label",
            "method",
            "Path Comparison",
            output_dir / "path.png",
            True,
        ),
    ]

    created_files: list[str] = []
    for plot_rows, x_key, x_label, title, output_path, categorical in plots:
        plot_series(
            rows=plot_rows,
            x_key=x_key,
            x_label=x_label,
            metric_key=metric_key,
            metric_std_key=metric_std_key,
            title=title,
            output_path=output_path,
            categorical=categorical,
        )
        if output_path.is_file():
            created_files.append(str(output_path))

    manifest = {
        "input_path": str(args.input_path.expanduser().resolve()),
        "output_dir": str(output_dir),
        "metric_key": metric_key,
        "metric_std_key": metric_std_key,
        "created_files": created_files,
    }
    manifest_path = output_dir / "plot_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
    print(f"[plot_results] output_dir={output_dir}")
    print(f"[plot_results] created={len(created_files)}")


if __name__ == "__main__":
    main()
