#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


METHOD_ORDER = [
    ("full", "CPMB-Full", "完整 sender packet extractor"),
    ("random_token", "Random Token", "随机抽 token，验证选择策略必要性"),
    ("v_norm_only", "V-norm Only", "只看 Value 强度，不看可寻址性"),
    ("k_relevance_only", "K-relevance Only", "只看 Key/query relevance，不看 Value 内容强度"),
    ("no_redundancy_removal", "w/o Redundancy", "关闭去冗余，验证固定预算下多样性必要性"),
    ("single_layer_l16", "Single-layer", "只从单层抽 packet，验证多层信息必要性"),
    ("no_cross_layer_fusion", "w/o Cross-layer Fusion", "只用最后候选层编码，验证跨层融合必要性"),
    ("mean_pooling", "Mean Pooling", "用简单均值池化替代 learnable packet queries"),
]


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def unwrap_summary(payload: dict[str, Any]) -> dict[str, Any]:
    summary = payload.get("summary")
    return summary if isinstance(summary, dict) else payload


def score_from_summary(summary: dict[str, Any], metric: str) -> float:
    aliases = {
        "accuracy": ("accuracy", "exact_match", "em"),
        "em": ("em", "exact_match", "accuracy"),
        "exact_match": ("exact_match", "em", "accuracy"),
        "f1": ("f1",),
    }
    for key in aliases.get(metric, (metric,)):
        value = summary.get(key)
        if value is not None:
            return float(value)
    return 0.0


def load_rows(run_dir: Path, metric: str) -> list[dict[str, Any]]:
    rows = []
    summaries: dict[str, dict[str, Any]] = {}
    for method, _label, _description in METHOD_ORDER:
        path = run_dir / method / "summary.json"
        if path.is_file():
            summaries[method] = unwrap_summary(read_json(path))
    full_score = score_from_summary(summaries.get("full", {}), metric)

    for method, label, description in METHOD_ORDER:
        if method not in summaries:
            continue
        summary = summaries[method]
        score = score_from_summary(summary, metric)
        rows.append(
            {
                "method_key": method,
                "Method": label,
                "Metric": metric.upper() if metric != "f1" else "F1",
                "Score": score,
                "Drop from Full": full_score - score if "full" in summaries else "",
                "Retrain or Eval-only": (
                    "Retrain"
                    if summary.get("is_retrain")
                    else "Eval-only"
                    if summary.get("is_eval_only")
                    else ""
                ),
                "Sender Change": summary.get("sender_ablation_mode", method),
                "Interpretation": description,
                "num_samples": int(summary.get("num_samples") or summary.get("count") or 0),
                "fallback_count": int(summary.get("fallback_count") or 0),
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
        "Sender Change",
        "Interpretation",
        "num_samples",
        "fallback_count",
    ]
    csv_path = run_dir / "sender_ablation_table.csv"
    md_path = run_dir / "sender_ablation_table.md"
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


def plot_main_bar(plt: Any, figures_dir: Path, rows: list[dict[str, Any]], metric: str) -> None:
    fig, ax = plt.subplots(figsize=(8.8, 4.2))
    labels = [row["Method"] for row in rows]
    scores = [float(row["Score"]) for row in rows]
    ax.bar(labels, scores, color="#4C78A8")
    ax.set_title("Sender-side Packet Extraction Ablation")
    ax.set_ylabel(metric.upper() if metric != "f1" else "F1")
    ax.set_ylim(0, max(scores + [1.0]) if max(scores + [0.0]) > 1.0 else 1.0)
    ax.tick_params(axis="x", rotation=30)
    save_figure(fig, figures_dir, "sender_component_ablation_bar")
    plt.close(fig)


def plot_drop(plt: Any, figures_dir: Path, rows: list[dict[str, Any]], metric: str) -> None:
    filtered = [row for row in rows if row["method_key"] != "full"]
    if not filtered:
        return
    fig, ax = plt.subplots(figsize=(8.0, 4.0))
    ax.bar(
        [row["Method"] for row in filtered],
        [float(row["Drop from Full"]) for row in filtered],
        color="#F58518",
    )
    ax.set_title("Performance Drop from Full Sender Extractor")
    ax.set_ylabel(f"Drop in {metric.upper() if metric != 'f1' else 'F1'}")
    ax.tick_params(axis="x", rotation=30)
    save_figure(fig, figures_dir, "sender_drop_from_full")
    plt.close(fig)


def plot_token_strategy(plt: Any, figures_dir: Path, rows: list[dict[str, Any]], metric: str) -> None:
    keep = {"random_token", "v_norm_only", "k_relevance_only", "no_redundancy_removal", "full"}
    filtered = [row for row in rows if row["method_key"] in keep]
    if not filtered:
        return
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.bar(
        [row["Method"] for row in filtered],
        [float(row["Score"]) for row in filtered],
        color="#54A24B",
    )
    ax.set_title("Token Selection Strategy Comparison")
    ax.set_ylabel(metric.upper() if metric != "f1" else "F1")
    ax.tick_params(axis="x", rotation=25)
    save_figure(fig, figures_dir, "token_selection_strategy_comparison")
    plt.close(fig)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def plot_selected_positions(plt: Any, run_dir: Path, figures_dir: Path) -> None:
    methods = ["full", "random_token", "v_norm_only", "k_relevance_only"]
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    plotted = False
    for method in methods:
        rows = read_jsonl(run_dir / method / "selected_tokens.jsonl")
        values = [
            float(row["relative_position"])
            for row in rows
            if row.get("relative_position") is not None
        ]
        if not values:
            continue
        ax.hist(values, bins=20, histtype="step", density=True, label=method)
        plotted = True
    if plotted:
        ax.set_title("Distribution of Selected Token Positions")
        ax.set_xlabel("Relative token position")
        ax.set_ylabel("Selection frequency")
        ax.legend()
        save_figure(fig, figures_dir, "selected_token_position_distribution")
    plt.close(fig)


def plot_redundancy(plt: Any, run_dir: Path, figures_dir: Path) -> None:
    labels = []
    values = []
    for method in ["full", "no_redundancy_removal", "v_norm_only", "random_token"]:
        path = run_dir / method / "packet_stats.json"
        if not path.is_file():
            continue
        stats = read_json(path)
        labels.append(method.replace("_", "\n"))
        values.append(float(stats.get("avg_packet_slot_pairwise_cosine", 0.0)))
    if not values:
        return
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.bar(labels, values, color="#B279A2")
    ax.set_title("Packet Redundancy under Different Selection Strategies")
    ax.set_ylabel("Avg slot pairwise cosine")
    save_figure(fig, figures_dir, "packet_redundancy_analysis")
    plt.close(fig)


def plot_layer_groups(plt: Any, run_dir: Path, figures_dir: Path, metric: str) -> None:
    groups = [
        ("layer_group_early", "Early"),
        ("layer_group_middle", "Middle"),
        ("layer_group_late", "Late"),
        ("layer_group_midlate", "Mid-late"),
        ("full", "Full selected"),
    ]
    labels = []
    values = []
    for method, label in groups:
        path = run_dir / method / "summary.json"
        if not path.is_file():
            continue
        labels.append(label)
        values.append(score_from_summary(unwrap_summary(read_json(path)), metric))
    if len(values) < 2:
        return
    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    ax.bar(labels, values, color="#72B7B2")
    ax.set_title("Effect of Sender Layer Selection")
    ax.set_ylabel(metric.upper() if metric != "f1" else "F1")
    ax.tick_params(axis="x", rotation=20)
    save_figure(fig, figures_dir, "layer_group_ablation")
    plt.close(fig)


def plot_single_layer_sweep(plt: Any, run_dir: Path, figures_dir: Path, metric: str) -> None:
    points = []
    for path in run_dir.glob("single_layer_l*/summary.json"):
        name = path.parent.name
        try:
            layer = int(name.rsplit("l", 1)[-1])
        except ValueError:
            continue
        score = score_from_summary(unwrap_summary(read_json(path)), metric)
        points.append((layer, score))
    if len(points) < 2:
        return
    points.sort()
    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    ax.plot([layer for layer, _score in points], [score for _layer, score in points], marker="o")
    ax.set_title("Single-layer Packet Performance")
    ax.set_xlabel("Sender layer index")
    ax.set_ylabel(metric.upper() if metric != "f1" else "F1")
    save_figure(fig, figures_dir, "single_layer_performance")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot sender-side ablation results.")
    parser.add_argument("--run_dir", type=Path, required=True)
    parser.add_argument("--metric", type=str, default="f1")
    args = parser.parse_args()

    run_dir = args.run_dir.expanduser().resolve()
    rows = load_rows(run_dir, args.metric)
    if not rows:
        raise FileNotFoundError(f"No sender ablation summaries found under: {run_dir}")

    write_tables(run_dir, rows)
    figures_dir = run_dir / "figures"
    plt = setup_matplotlib()
    plot_main_bar(plt, figures_dir, rows, args.metric)
    plot_drop(plt, figures_dir, rows, args.metric)
    plot_token_strategy(plt, figures_dir, rows, args.metric)
    plot_selected_positions(plt, run_dir, figures_dir)
    plot_redundancy(plt, run_dir, figures_dir)
    plot_layer_groups(plt, run_dir, figures_dir, args.metric)
    plot_single_layer_sweep(plt, run_dir, figures_dir, args.metric)
    print(f"[plot_sender_ablation] wrote tables and figures to {run_dir}")


if __name__ == "__main__":
    main()
