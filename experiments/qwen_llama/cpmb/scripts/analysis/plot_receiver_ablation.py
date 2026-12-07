#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


METHOD_ORDER = [
    ("full", "CPMB-Full", "Full receiver Memory-Bus"),
    ("no_injection", "No Injection", "Gate=0 / no packet injection"),
    ("gate_zero", "Gate=0", "Packet path disabled at gate"),
    ("gate_one", "Gate=1", "Force full packet injection"),
    ("no_gate", "w/o Gate", "No learned gate control"),
    ("fixed_gate", "Fixed Gate", "Constant gate=0.5"),
    ("mean_packet_read", "Mean Packet Read", "Mean-pool packet instead of cross-attention"),
    ("linear_add", "Linear Add", "Linear additive packet residual"),
    ("no_memory_bus", "w/o Memory-Bus", "No token-conditioned packet read"),
    ("layer_group_early", "Early Layers", "Early injection layer group"),
    ("layer_group_middle", "Middle Layers", "Middle injection layer group"),
    ("layer_group_late", "Late Layers", "Late injection layer group"),
    ("layer_group_midlate", "Mid-late Layers", "Mid-late injection layer group"),
    ("shared_adapter", "Shared Adapter", "One adapter shared across injection layers"),
    ("rank16", "Rank 16", "Receiver projection rank 16"),
    ("rank32", "Rank 32", "Receiver projection rank 32"),
    ("rank64", "Rank 64", "Receiver projection rank 64"),
    ("rank128", "Rank 128", "Receiver projection rank 128"),
    ("kv_shared_projection", "Shared K/V", "Shared packet-to-K/V projection"),
]


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def unwrap_summary(payload: dict[str, Any]) -> dict[str, Any]:
    summary = payload.get("summary")
    return summary if isinstance(summary, dict) else payload


def score_from_summary(summary: dict[str, Any], metric: str) -> float:
    aliases = {
        "accuracy": ("accuracy", "cleaned_exact_match", "em", "exact_match"),
        "em": ("em", "cleaned_exact_match", "accuracy", "exact_match"),
        "exact_match": ("exact_match", "em", "accuracy"),
        "f1": ("f1",),
        "cleaned_f1": ("cleaned_f1", "f1"),
        "cleaned_exact_match": ("cleaned_exact_match", "em", "accuracy"),
    }
    for key in aliases.get(metric, (metric,)):
        value = summary.get(key)
        if value is not None:
            return float(value)
    return 0.0


def iter_method_specs(run_dir: Path) -> list[tuple[str, str, str]]:
    known = {method for method, _label, _desc in METHOD_ORDER}
    specs = list(METHOD_ORDER)
    for summary_path in sorted(run_dir.glob("*/summary.json")):
        method = summary_path.parent.name
        if method not in known:
            specs.append((method, method.replace("_", " ").title(), ""))
            known.add(method)
    return specs


def write_summary_drop_from_full(path: Path, drop_from_full: float | None) -> None:
    payload = read_json(path)
    if isinstance(payload.get("summary"), dict):
        payload["summary"]["drop_from_full"] = drop_from_full
    else:
        payload["drop_from_full"] = drop_from_full
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def load_rows(run_dir: Path, metric: str) -> list[dict[str, Any]]:
    summaries: dict[str, dict[str, Any]] = {}
    summary_paths: dict[str, Path] = {}
    for path in run_dir.glob("*/summary.json"):
        summaries[path.parent.name] = unwrap_summary(read_json(path))
        summary_paths[path.parent.name] = path
    full_score = score_from_summary(summaries.get("full", {}), metric)

    rows = []
    for method, label, description in iter_method_specs(run_dir):
        if method not in summaries:
            continue
        summary = summaries[method]
        score = score_from_summary(summary, metric)
        drop_from_full = full_score - score if "full" in summaries else None
        if method in summary_paths:
            write_summary_drop_from_full(summary_paths[method], drop_from_full)
        receiver_config = summary.get("receiver_config") or {}
        rows.append(
            {
                "method_key": method,
                "Method": label,
                "Metric": metric.upper() if metric != "f1" else "F1",
                "Score": score,
                "Drop from Full": drop_from_full if drop_from_full is not None else "",
                "Retrain or Eval-only": (
                    "Retrain"
                    if summary.get("is_retrain")
                    else "Eval-only"
                    if summary.get("is_eval_only")
                    else ""
                ),
                "Injection Layers": ",".join(
                    str(layer) for layer in summary.get("receiver_inject_layer_indices", [])
                ),
                "Injection Mode": summary.get("receiver_ablation_mode", ""),
                "Gate Mode": summary.get("receiver_gate_mode", ""),
                "Adapter Sharing": summary.get("receiver_adapter_sharing", ""),
                "Projection Rank": summary.get("receiver_projection_rank", ""),
                "K/V Mapping": summary.get("receiver_kv_mapping", ""),
                "Memory-Bus": receiver_config.get("memory_bus_enabled", ""),
                "Cross-Attn": receiver_config.get("cross_attention_enabled", ""),
                "num_samples": int(summary.get("num_samples") or summary.get("count") or 0),
                "Interpretation": description,
            }
        )
    return rows


def write_tables(run_dir: Path, rows: list[dict[str, Any]]) -> None:
    fields = [
        "Method",
        "Metric",
        "Score",
        "Drop from Full",
        "Retrain or Eval-only",
        "Injection Layers",
        "Injection Mode",
        "Gate Mode",
        "Adapter Sharing",
        "Projection Rank",
        "K/V Mapping",
        "Memory-Bus",
        "Cross-Attn",
        "num_samples",
        "Interpretation",
    ]
    csv_path = run_dir / "receiver_ablation_table.csv"
    md_path = run_dir / "receiver_ablation_table.md"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})
    with md_path.open("w", encoding="utf-8") as handle:
        handle.write("| " + " | ".join(fields) + " |\n")
        handle.write("| " + " | ".join(["---"] * len(fields)) + " |\n")
        for row in rows:
            values = []
            for field in fields:
                value = row.get(field, "")
                if isinstance(value, float):
                    value = f"{value:.4f}"
                values.append(str(value))
            handle.write("| " + " | ".join(values) + " |\n")


def setup_matplotlib() -> Any:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
        }
    )
    return plt


def save_figure(fig: Any, figures_dir: Path, stem: str) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(figures_dir / f"{stem}.{suffix}", bbox_inches="tight")


def plot_bar(plt: Any, figures_dir: Path, rows: list[dict[str, Any]], metric: str) -> None:
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    labels = [row["Method"] for row in rows]
    scores = [float(row["Score"]) for row in rows]
    ax.bar(labels, scores, color="#4C78A8")
    ax.set_title("Receiver Memory-Bus Ablation")
    ax.set_ylabel(metric.upper() if metric != "f1" else "F1")
    ax.set_ylim(0, max(scores + [1.0]) if max(scores + [0.0]) > 1.0 else 1.0)
    ax.tick_params(axis="x", rotation=35)
    save_figure(fig, figures_dir, "receiver_memory_bus_ablation_bar")
    plt.close(fig)


def plot_drop(plt: Any, figures_dir: Path, rows: list[dict[str, Any]], metric: str) -> None:
    filtered = [row for row in rows if row["method_key"] != "full" and row["Drop from Full"] != ""]
    if not filtered:
        return
    fig, ax = plt.subplots(figsize=(10.0, 4.4))
    ax.bar(
        [row["Method"] for row in filtered],
        [float(row["Drop from Full"]) for row in filtered],
        color="#F58518",
    )
    ax.set_title("Drop from Full Receiver")
    ax.set_ylabel(f"Drop in {metric.upper() if metric != 'f1' else 'F1'}")
    ax.tick_params(axis="x", rotation=35)
    save_figure(fig, figures_dir, "receiver_drop_from_full")
    plt.close(fig)


def plot_subset(plt: Any, figures_dir: Path, rows: list[dict[str, Any]], keep: set[str], title: str, stem: str, metric: str) -> None:
    filtered = [row for row in rows if row["method_key"] in keep]
    if len(filtered) < 2:
        return
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    ax.bar([row["Method"] for row in filtered], [float(row["Score"]) for row in filtered], color="#54A24B")
    ax.set_title(title)
    ax.set_ylabel(metric.upper() if metric != "f1" else "F1")
    ax.tick_params(axis="x", rotation=25)
    save_figure(fig, figures_dir, stem)
    plt.close(fig)


def plot_single_layer_sweep(plt: Any, run_dir: Path, figures_dir: Path, metric: str) -> None:
    points = []
    for path in run_dir.glob("only_layer_*/summary.json"):
        name = path.parent.name
        try:
            layer = int(name.rsplit("_", 1)[-1])
        except ValueError:
            continue
        score = score_from_summary(unwrap_summary(read_json(path)), metric)
        points.append((layer, score))
    if len(points) < 2:
        return
    points.sort()
    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    ax.plot([layer for layer, _score in points], [score for _layer, score in points], marker="o")
    ax.set_title("Single Injection Layer Performance")
    ax.set_xlabel("Receiver layer index")
    ax.set_ylabel(metric.upper() if metric != "f1" else "F1")
    save_figure(fig, figures_dir, "single_injection_layer_performance")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot receiver-side ablation results.")
    parser.add_argument("--run_dir", type=Path, required=True)
    parser.add_argument("--metric", type=str, default="cleaned_f1")
    args = parser.parse_args()

    run_dir = args.run_dir.expanduser().resolve()
    rows = load_rows(run_dir, args.metric)
    if not rows:
        raise FileNotFoundError(f"No receiver ablation summaries found under: {run_dir}")

    write_tables(run_dir, rows)
    figures_dir = run_dir / "figures"
    plt = setup_matplotlib()
    plot_bar(plt, figures_dir, rows, args.metric)
    plot_drop(plt, figures_dir, rows, args.metric)
    plot_subset(
        plt,
        figures_dir,
        rows,
        {"layer_group_early", "layer_group_middle", "layer_group_late", "layer_group_midlate", "full"},
        "Injection Layer Group Ablation",
        "injection_layer_group_ablation",
        args.metric,
    )
    plot_subset(
        plt,
        figures_dir,
        rows,
        {"full", "gate_zero", "gate_one", "no_gate", "fixed_gate"},
        "Gate Setting Comparison",
        "gate_setting_comparison",
        args.metric,
    )
    plot_subset(
        plt,
        figures_dir,
        rows,
        {"full", "mean_packet_read", "linear_add", "no_memory_bus"},
        "Packet Read Mechanism Comparison",
        "packet_read_mechanism_comparison",
        args.metric,
    )
    plot_single_layer_sweep(plt, run_dir, figures_dir, args.metric)
    print(f"[plot_receiver_ablation] wrote tables and figures to {run_dir}")


if __name__ == "__main__":
    main()
