#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


METHOD_ORDER = [
    ("no_comm", "No Comm"),
    ("text_comm", "Text Comm"),
    ("full", "CPMB-Full"),
    ("zero", "CPMB-Zero"),
    ("random", "CPMB-Random"),
    ("mismatched", "CPMB-Mismatched"),
    ("same_label_mismatched", "CPMB-SameLabelMismatch"),
    ("hard_negative", "CPMB-HardNegative"),
]
PERTURBED_METHODS = [
    "zero",
    "random",
    "mismatched",
    "same_label_mismatched",
    "hard_negative",
]
SOURCE_METHODS = [
    "full",
    "mismatched",
    "same_label_mismatched",
    "hard_negative",
]
INTERPRETATIONS = {
    "no_comm": "Receiver answers without packet communication.",
    "text_comm": "Receiver sees text communication context.",
    "full": "Uses the current sample's original packet.",
    "zero": "Uses a zero packet with no semantic content.",
    "random": "Uses RMS-matched random nonzero packet noise.",
    "mismatched": "Uses a deterministic non-corresponding sample packet.",
    "same_label_mismatched": "Uses same-answer packet when available; otherwise falls back to mismatched.",
    "hard_negative": "Uses a similar-question packet with a different answer.",
}
PACKET_SOURCE = {
    "no_comm": "None",
    "text_comm": "Text",
    "full": "Current sample",
    "zero": "Zero",
    "random": "Random",
    "mismatched": "Other sample",
    "same_label_mismatched": "Same answer / fallback",
    "hard_negative": "Similar question, different answer",
}


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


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


def unwrap_summary(payload: dict[str, Any]) -> dict[str, Any]:
    summary = payload.get("summary")
    if isinstance(summary, dict):
        return summary
    return payload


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


def load_method_rows(run_dir: Path, metric: str) -> list[dict[str, Any]]:
    rows = []
    full_score = None
    summaries: dict[str, dict[str, Any]] = {}
    for method, _label in METHOD_ORDER:
        summary_path = run_dir / method / "summary.json"
        if not summary_path.is_file():
            continue
        summary = unwrap_summary(read_json(summary_path))
        summaries[method] = summary
        if method == "full":
            full_score = score_from_summary(summary, metric)

    for method, label in METHOD_ORDER:
        if method not in summaries:
            continue
        summary = summaries[method]
        score = score_from_summary(summary, metric)
        drop = "" if full_score is None else full_score - score
        rows.append(
            {
                "method_key": method,
                "Method": label,
                "Metric": metric.upper() if metric != "f1" else "F1",
                "Score": score,
                "Drop from Full": drop,
                "Packet Source": PACKET_SOURCE.get(method, ""),
                "Interpretation": INTERPRETATIONS.get(method, ""),
                "num_samples": int(summary.get("num_samples") or summary.get("count") or 0),
                "fallback_count": int(summary.get("fallback_count") or 0),
            }
        )
    return rows


def write_tables(run_dir: Path, rows: list[dict[str, Any]]) -> None:
    csv_path = run_dir / "packet_semantics_ablation_table.csv"
    md_path = run_dir / "packet_semantics_ablation_table.md"
    fields = [
        "Method",
        "Metric",
        "Score",
        "Drop from Full",
        "Packet Source",
        "Interpretation",
        "num_samples",
        "fallback_count",
    ]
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


def save_figure(fig: Any, figures_dir: Path, stem: str) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(figures_dir / f"{stem}.{suffix}", bbox_inches="tight")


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
            "legend.fontsize": 9,
        }
    )
    return plt


def plot_bar(plt: Any, figures_dir: Path, rows: list[dict[str, Any]], metric: str) -> None:
    labels = [row["Method"] for row in rows]
    scores = [float(row["Score"]) for row in rows]
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    ax.bar(labels, scores, color="#4C78A8")
    ax.set_title("Packet Semantic Validity Ablation")
    ax.set_ylabel(metric.upper() if metric != "f1" else "F1")
    ax.set_ylim(0, max(scores + [1.0]) if max(scores + [0.0]) > 1.0 else 1.0)
    ax.tick_params(axis="x", rotation=30)
    save_figure(fig, figures_dir, "packet_semantic_validity_ablation")
    plt.close(fig)


def plot_drop(plt: Any, figures_dir: Path, rows: list[dict[str, Any]], metric: str) -> None:
    filtered = [row for row in rows if row["method_key"] in PERTURBED_METHODS]
    if not filtered:
        return
    labels = [row["Method"].replace("CPMB-", "") for row in filtered]
    drops = [float(row["Drop from Full"]) for row in filtered]
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.bar(labels, drops, color="#F58518")
    ax.set_title("Performance Drop under Packet Perturbations")
    ax.set_ylabel(f"Drop in {metric.upper() if metric != 'f1' else 'F1'}")
    ax.tick_params(axis="x", rotation=25)
    save_figure(fig, figures_dir, "performance_drop_packet_perturbations")
    plt.close(fig)


def plot_source_replacement(
    plt: Any, figures_dir: Path, rows: list[dict[str, Any]], metric: str
) -> None:
    filtered = [row for row in rows if row["method_key"] in SOURCE_METHODS]
    if not filtered:
        return
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.bar(
        [row["Method"].replace("CPMB-", "") for row in filtered],
        [float(row["Score"]) for row in filtered],
        color="#54A24B",
    )
    ax.set_title("Effect of Replacing Packets with Non-corresponding Samples")
    ax.set_ylabel(metric.upper() if metric != "f1" else "F1")
    ax.tick_params(axis="x", rotation=25)
    save_figure(fig, figures_dir, "packet_source_replacement_analysis")
    plt.close(fig)


def plot_hard_negative_bins(plt: Any, run_dir: Path, figures_dir: Path) -> None:
    rows = read_jsonl(run_dir / "hard_negative" / "predictions.jsonl")
    scored = [
        (
            float(row["hard_negative_similarity"]),
            bool(row.get("is_correct", row.get("exact_match", 0.0))),
        )
        for row in rows
        if row.get("hard_negative_similarity") is not None
    ]
    if len(scored) < 3:
        return
    scored.sort(key=lambda item: item[0])
    bin_count = min(5, max(3, len(scored) // 10))
    labels = []
    values = []
    for bin_index in range(bin_count):
        start = bin_index * len(scored) // bin_count
        end = (bin_index + 1) * len(scored) // bin_count
        chunk = scored[start:end]
        if not chunk:
            continue
        lo, hi = chunk[0][0], chunk[-1][0]
        labels.append(f"{lo:.2f}-{hi:.2f}")
        values.append(sum(1.0 for _sim, correct in chunk if correct) / len(chunk))
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.bar(labels, values, color="#B279A2")
    ax.set_title("Hard Negative Similarity vs Accuracy")
    ax.set_xlabel("Similarity bin")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1.0)
    ax.tick_params(axis="x", rotation=25)
    save_figure(fig, figures_dir, "hard_negative_similarity_vs_accuracy")
    plt.close(fig)


def plot_prediction_flips(plt: Any, run_dir: Path, figures_dir: Path) -> None:
    full_rows = read_jsonl(run_dir / "full" / "predictions.jsonl")
    full_correct = {
        str(row.get("sample_id") or row.get("id"))
        for row in full_rows
        if bool(row.get("is_correct", row.get("exact_match", 0.0)))
    }
    if not full_correct:
        return
    labels = []
    rates = []
    for method in PERTURBED_METHODS:
        rows = read_jsonl(run_dir / method / "predictions.jsonl")
        by_id = {str(row.get("sample_id") or row.get("id")): row for row in rows}
        flipped = 0
        available = 0
        for sample_id in full_correct:
            row = by_id.get(sample_id)
            if row is None:
                continue
            available += 1
            if not bool(row.get("is_correct", row.get("exact_match", 0.0))):
                flipped += 1
        if available:
            labels.append(method.replace("_", "\n"))
            rates.append(flipped / available)
    if not labels:
        return
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.bar(labels, rates, color="#E45756")
    ax.set_title("Prediction Changes after Packet Perturbation")
    ax.set_ylabel("Full-correct samples flipped to incorrect")
    ax.set_ylim(0, 1.0)
    save_figure(fig, figures_dir, "prediction_flip_analysis")
    plt.close(fig)


def plot_norm_distribution(plt: Any, run_dir: Path, figures_dir: Path) -> None:
    labels = []
    values = []
    for method in ["full", "random", "mismatched", "same_label_mismatched", "hard_negative"]:
        rows = read_jsonl(run_dir / method / "predictions.jsonl")
        norms = [
            float(row["replaced_packet_norm"])
            for row in rows
            if row.get("replaced_packet_norm") is not None
        ]
        if norms:
            labels.append(method.replace("_", "\n"))
            values.append(norms)
    if not values:
        return
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.boxplot(values, labels=labels, showfliers=False)
    ax.set_title("Packet Norm Distribution under Perturbations")
    ax.set_ylabel("Packet RMS norm")
    save_figure(fig, figures_dir, "packet_norm_distribution")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot packet semantic validity ablation results."
    )
    parser.add_argument("--run_dir", type=Path, required=True)
    parser.add_argument("--dataset", type=str, default=None)
    parser.add_argument("--run_name", type=str, default=None)
    parser.add_argument("--metric", type=str, default="f1")
    args = parser.parse_args()

    run_dir = args.run_dir.expanduser().resolve()
    rows = load_method_rows(run_dir, args.metric)
    if not rows:
        raise FileNotFoundError(f"No summary.json files found under: {run_dir}")

    write_tables(run_dir, rows)
    plt = setup_matplotlib()
    figures_dir = run_dir / "figures"
    plot_bar(plt, figures_dir, rows, args.metric)
    plot_drop(plt, figures_dir, rows, args.metric)
    plot_source_replacement(plt, figures_dir, rows, args.metric)
    plot_hard_negative_bins(plt, run_dir, figures_dir)
    plot_prediction_flips(plt, run_dir, figures_dir)
    plot_norm_distribution(plt, run_dir, figures_dir)
    print(f"[plot_packet_semantics_ablation] wrote tables and figures to {run_dir}")


if __name__ == "__main__":
    main()
