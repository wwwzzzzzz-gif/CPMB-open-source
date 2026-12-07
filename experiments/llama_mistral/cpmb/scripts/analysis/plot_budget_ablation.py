#!/usr/bin/env python
from __future__ import annotations

import csv
import sys
from pathlib import Path


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def as_float(row: dict[str, str], key: str) -> float | None:
    try:
        value = row.get(key, "")
        return None if value == "" else float(value)
    except ValueError:
        return None


def scatter(ax, rows: list[dict[str, str]], x_key: str, y_key: str, title: str, xlabel: str, ylabel: str) -> None:
    points = [(as_float(row, x_key), as_float(row, y_key), row.get("Method", "")) for row in rows]
    points = [(x, y, label) for x, y, label in points if x is not None and y is not None]
    if not points:
        ax.set_axis_off()
        return
    xs, ys, labels = zip(*points)
    ax.scatter(xs, ys, s=42)
    for x, y, label in points:
        ax.annotate(label, (x, y), textcoords="offset points", xytext=(4, 4), fontsize=7)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.25)


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("usage: plot_budget_ablation.py RUN_DIR")
    run_dir = Path(sys.argv[1]).expanduser().resolve()
    table = run_dir / "budget_ablation_table.csv"
    if not table.is_file():
        raise SystemExit(f"Missing table: {table}")

    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        raise SystemExit(f"matplotlib is required for plotting: {exc}")

    rows = load_rows(table)
    fig_dir = run_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    plots = [
        ("effective_M", "F1", "Performance vs Packet Slots", "Packet slots M", "F1"),
        ("packet_bytes", "F1", "Performance vs Packet Bytes", "Packet bytes", "F1"),
        ("compression_ratio_kv", "F1", "Compression Ratio vs Performance", "KV compression ratio", "F1"),
        ("packet_bytes", "drop_from_full_budget", "Drop from Full Budget", "Packet bytes", "F1 drop"),
    ]
    for filename, spec in zip(
        ["performance_vs_m.png", "performance_vs_cost.png", "compression_vs_performance.png", "drop_from_full_budget.png"],
        plots,
    ):
        fig, ax = plt.subplots(figsize=(8, 5))
        scatter(ax, rows, *spec)
        fig.tight_layout()
        fig.savefig(fig_dir / filename, dpi=180)
        plt.close(fig)
        print(f"[plot_budget_ablation] wrote {fig_dir / filename}")


if __name__ == "__main__":
    main()
