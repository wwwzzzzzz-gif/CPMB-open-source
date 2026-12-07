#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import string
from collections import Counter
from pathlib import Path
from typing import Any

try:
    import matplotlib.pyplot as plt
except ModuleNotFoundError:  # pragma: no cover
    plt = None


METHODS: dict[str, dict[str, str]] = {
    "full": {
        "label": "CPMB-Full",
        "change": "Full sender extractor",
        "interpretation": "Uses the configured K+V scoring, redundancy removal, layer fusion, and packet pooling.",
    },
    "random_token": {
        "label": "Random Token",
        "change": "Random token selection",
        "interpretation": "Tests whether arbitrary cache tokens are enough.",
    },
    "v_norm_only": {
        "label": "V-norm Only",
        "change": "Select by V norm only",
        "interpretation": "Removes K-guided relevance and keeps only value magnitude.",
    },
    "k_relevance_only": {
        "label": "K-relevance Only",
        "change": "Select by K/query relevance only",
        "interpretation": "Keeps addressability signal without V content strength.",
    },
    "no_k_guided": {
        "label": "w/o K-guided",
        "change": "Select by V norm only",
        "interpretation": "Removes the K-guided addressability signal.",
    },
    "no_redundancy_removal": {
        "label": "w/o Redundancy",
        "change": "Top-k without dedup",
        "interpretation": "Tests whether redundancy removal matters under fixed packet budget.",
    },
    "single_layer_l16": {
        "label": "Single Layer L16",
        "change": "Use only sender layer 16",
        "interpretation": "Tests whether one sender layer is enough.",
    },
    "single_layer_l20": {
        "label": "Single Layer L20",
        "change": "Use only sender layer 20",
        "interpretation": "Tests whether one mid-late sender layer is enough.",
    },
    "layer_group_early": {
        "label": "Early Layers",
        "change": "Use early cached sender layers",
        "interpretation": "Layer group ablation for shallow cache information.",
    },
    "layer_group_middle": {
        "label": "Middle Layers",
        "change": "Use middle cached sender layers",
        "interpretation": "Layer group ablation for middle-layer information.",
    },
    "layer_group_late": {
        "label": "Late Layers",
        "change": "Use late cached sender layers",
        "interpretation": "Layer group ablation for late-layer information.",
    },
    "layer_group_midlate": {
        "label": "Mid-late Layers",
        "change": "Use mid-late cached sender layers",
        "interpretation": "Tests whether mid-late layers are a good sender band.",
    },
    "no_cross_layer_fusion": {
        "label": "w/o Cross-layer Fusion",
        "change": "Last selected layer only",
        "interpretation": "Tests whether learned cross-layer fusion is useful.",
    },
    "mean_pooling": {
        "label": "Mean Pooling",
        "change": "Mean selected tokens, repeat to packet slots",
        "interpretation": "Tests whether query packet pooling is needed.",
    },
    "no_low_rank": {
        "label": "w/o Low-rank Pooling",
        "change": "Use simple packet pooling",
        "interpretation": "Tests low-rank pooling when checkpoints support both modes.",
    },
}


def normalize_answer(text: Any) -> str:
    text = str(text).lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def clean_prediction(text: Any, cleaner: str) -> str:
    value = str(text).strip()
    if cleaner == "raw":
        return value
    if cleaner in {"answer_only", "c2c_like"}:
        markers = [
            "\nQuestion:",
            "\nQ:",
            "\nContext:",
            "\nEvidence:",
            "\nAssistant:",
            "\nUser:",
        ]
        for marker in markers:
            if marker in value:
                value = value.split(marker, 1)[0].strip()
        answer_match = re.search(r"(?:^|\n)\s*answer\s*:\s*(.+)", value, flags=re.IGNORECASE | re.DOTALL)
        if answer_match:
            value = answer_match.group(1).strip()
        return value.split("\n", 1)[0].strip() if cleaner == "c2c_like" else value.strip()
    if cleaner == "first_line":
        return value.split("\n", 1)[0].strip()
    raise ValueError(f"unknown prediction cleaner: {cleaner}")


def score_pair(prediction: Any, gold: Any, cleaner: str) -> tuple[float, float]:
    pred = clean_prediction(prediction, cleaner)
    pred_norm = normalize_answer(pred)
    gold_norm = normalize_answer(gold)
    exact_match = float(pred_norm == gold_norm)
    pred_tokens = pred_norm.split()
    gold_tokens = gold_norm.split()
    if not pred_tokens or not gold_tokens:
        return exact_match, float(pred_tokens == gold_tokens)
    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return exact_match, 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    return exact_match, 2 * precision * recall / (precision + recall)


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def unwrap_summary(payload: dict[str, Any]) -> dict[str, Any]:
    summary = payload.get("summary")
    if isinstance(summary, dict):
        merged = dict(summary)
        config = payload.get("config")
        if isinstance(config, dict):
            merged.setdefault("config", config)
            merged.setdefault("checkpoint_path", config.get("checkpoint_path"))
            merged.setdefault("test_input_path", config.get("test_input_path"))
            merged.setdefault("test_packet_cache_dir", config.get("test_packet_cache_dir"))
        merged.setdefault("run_name", payload.get("run_name"))
        merged.setdefault("runtime_info", payload.get("runtime_info"))
        return merged
    return payload


def iter_jsonl(path: Path):
    if not path.exists():
        return
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def score_from_summary(summary: dict[str, Any], metric: str) -> float:
    aliases = {
        "accuracy": ["accuracy", "exact_match", "em"],
        "em": ["em", "exact_match", "accuracy"],
        "f1": ["token_f1", "f1"],
    }
    for key in aliases.get(metric, [metric]):
        value = summary.get(key)
        if isinstance(value, (int, float)):
            return float(value)
    return 0.0


def collect_variant_artifacts(
    variant_dir: Path,
    prediction_cleaner: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    summary_path = variant_dir / "summary.json"
    predictions_path = variant_dir / "predictions.jsonl"
    raw_summary = unwrap_summary(load_json(summary_path)) if summary_path.exists() else {}

    selected_rows: list[dict[str, Any]] = []
    em_values: list[float] = []
    f1_values: list[float] = []
    selected_token_counts: list[int] = []
    candidate_token_counts: list[int] = []
    packet_norms: list[float] = []
    layer_counts: dict[str, int] = {}
    position_values: list[float] = []
    score_values: list[float] = []
    v_values: list[float] = []
    q_values: list[float] = []
    redundancy_values: list[float] = []

    for row in iter_jsonl(predictions_path) or []:
        gold = row.get("gold_answer", row.get("gold", ""))
        em, f1 = score_pair(row.get("prediction", ""), gold, prediction_cleaner)
        em_values.append(em)
        f1_values.append(f1)

        packet_metadata = row.get("packet_metadata", {})
        if not isinstance(packet_metadata, dict) or not packet_metadata:
            packet_metadata = row
        selection_metadata = packet_metadata.get("selection_metadata", {})
        if not isinstance(selection_metadata, dict):
            selection_metadata = {}

        selected_positions = packet_metadata.get("selected_token_positions") or []
        selected_indices = selection_metadata.get("selected_token_indices_preview") or []
        final_scores = selection_metadata.get("final_score") or []
        v_scores = selection_metadata.get("v_score") or []
        q_scores = selection_metadata.get("q_score") or []
        redundancy = selection_metadata.get("redundancy_penalty") or []
        context_len = (
            packet_metadata.get("context_token_length")
            or packet_metadata.get("sender_prompt_token_length")
            or selection_metadata.get("total_context_tokens")
            or 0
        )

        selected_token_counts.append(int(packet_metadata.get("selected_token_count") or len(selected_positions) or 0))
        candidate_token_counts.append(int(packet_metadata.get("candidate_token_count") or 0))
        if isinstance(row.get("packet_norm"), (int, float)):
            packet_norms.append(float(row["packet_norm"]))

        for layer in packet_metadata.get("candidate_layer_indices") or []:
            layer_counts[str(layer)] = layer_counts.get(str(layer), 0) + 1

        for pos_index, position in enumerate(selected_positions):
            try:
                position_float = float(position)
            except (TypeError, ValueError):
                continue
            relative_position = (
                position_float / float(context_len)
                if isinstance(context_len, (int, float)) and context_len
                else None
            )
            if relative_position is not None:
                position_values.append(relative_position)
            selected_rows.append(
                {
                    "sample_id": row.get("id") or row.get("sample_id"),
                    "token_position": position,
                    "relative_token_position": relative_position,
                    "token_index_preview": selected_indices[pos_index] if pos_index < len(selected_indices) else None,
                    "final_score": final_scores[pos_index] if pos_index < len(final_scores) else None,
                    "v_score": v_scores[pos_index] if pos_index < len(v_scores) else None,
                    "q_score": q_scores[pos_index] if pos_index < len(q_scores) else None,
                    "redundancy_penalty": redundancy[pos_index] if pos_index < len(redundancy) else None,
                }
            )

        score_values.extend(float(value) for value in final_scores if isinstance(value, (int, float)))
        v_values.extend(float(value) for value in v_scores if isinstance(value, (int, float)))
        q_values.extend(float(value) for value in q_scores if isinstance(value, (int, float)))
        redundancy_values.extend(float(value) for value in redundancy if isinstance(value, (int, float)))

    def mean(values: list[float]) -> float | None:
        return sum(values) / len(values) if values else None

    scored_summary = dict(raw_summary)
    if f1_values:
        scored_summary["raw_f1"] = raw_summary.get("f1")
        scored_summary["raw_exact_match"] = raw_summary.get("exact_match")
        scored_summary["prediction_cleaner"] = prediction_cleaner
        scored_summary["exact_match"] = mean(em_values)
        scored_summary["em"] = mean(em_values)
        scored_summary["accuracy"] = mean(em_values)
        scored_summary["f1"] = mean(f1_values)
        scored_summary["token_f1"] = mean(f1_values)
        scored_summary["num_samples"] = len(f1_values)
        scored_summary["count"] = len(f1_values)

    packet_stats = {
        "num_predictions": len(f1_values),
        "avg_selected_token_count": mean([float(v) for v in selected_token_counts]),
        "avg_candidate_token_count": mean([float(v) for v in candidate_token_counts]),
        "avg_packet_norm": mean(packet_norms),
        "selected_layer_counts": layer_counts,
        "avg_relative_token_position": mean(position_values),
        "avg_selected_final_score": mean(score_values),
        "avg_selected_v_score": mean(v_values),
        "avg_selected_q_score": mean(q_values),
        "avg_selected_redundancy_penalty": mean(redundancy_values),
    }

    (variant_dir / "summary_sender_ablation.json").write_text(
        json.dumps(scored_summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (variant_dir / "packet_stats.json").write_text(
        json.dumps(packet_stats, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (variant_dir / "metrics.json").write_text(
        json.dumps(
            {
                "accuracy": scored_summary.get("accuracy", scored_summary.get("exact_match")),
                "em": scored_summary.get("em", scored_summary.get("exact_match")),
                "f1": scored_summary.get("f1"),
                "raw_f1": scored_summary.get("raw_f1"),
                "prediction_cleaner": prediction_cleaner,
                "num_samples": scored_summary.get("num_samples", scored_summary.get("count")),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (variant_dir / "config.json").write_text(
        json.dumps(
            {
                "sender_extractor_config": scored_summary.get("sender_extractor_config", {}),
                "checkpoint_path": scored_summary.get("checkpoint_path"),
                "test_input_path": scored_summary.get("test_input_path"),
                "test_packet_cache_dir": scored_summary.get("test_packet_cache_dir"),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    with (variant_dir / "selected_tokens.jsonl").open("w", encoding="utf-8") as handle:
        for selected_row in selected_rows:
            handle.write(json.dumps(selected_row, ensure_ascii=False) + "\n")

    return scored_summary, packet_stats


def write_tables(run_dir: Path, rows: list[dict[str, Any]]) -> None:
    columns = [
        "Method",
        "Metric",
        "Score",
        "Drop from Full",
        "Retrain or Eval-only",
        "Sender Change",
        "Interpretation",
        "num_samples",
    ]
    with (run_dir / "sender_ablation_table.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    with (run_dir / "sender_ablation_table.md").open("w", encoding="utf-8") as handle:
        handle.write("| " + " | ".join(columns) + " |\n")
        handle.write("| " + " | ".join("---" for _ in columns) + " |\n")
        for row in rows:
            handle.write("| " + " | ".join(str(row.get(column, "")) for column in columns) + " |\n")


def plot_bars(figure_dir: Path, rows: list[dict[str, Any]], metric: str, filename: str, title: str, value_key: str) -> None:
    if plt is None:
        return
    labels = [row["Method"] for row in rows]
    values = [float(row[value_key]) for row in rows]
    fig, ax = plt.subplots(figsize=(max(8.0, 0.8 * len(labels)), 4.8))
    ax.bar(labels, values, color="#4C78A8")
    ax.set_title(title)
    ax.set_ylabel(metric.upper() if value_key == "Score" else "Drop")
    ax.tick_params(axis="x", rotation=35)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(figure_dir / f"{filename}.{suffix}", dpi=200)
    plt.close(fig)


def plot_subset(figure_dir: Path, rows: list[dict[str, Any]], method_names: set[str], metric: str, filename: str, title: str) -> None:
    subset = [row for row in rows if row["Method"] in method_names]
    if len(subset) >= 2:
        plot_bars(figure_dir, subset, metric, filename, title, "Score")


def plot_position_distribution(run_dir: Path, figure_dir: Path, variants: list[str]) -> None:
    if plt is None:
        return
    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    drew = False
    for variant in variants:
        token_file = run_dir / variant / "selected_tokens.jsonl"
        if not token_file.exists():
            continue
        values = [
            float(row["relative_token_position"])
            for row in iter_jsonl(token_file) or []
            if isinstance(row.get("relative_token_position"), (int, float))
        ]
        if values:
            ax.hist(values, bins=20, range=(0.0, 1.0), histtype="step", density=True, label=METHODS.get(variant, {}).get("label", variant))
            drew = True
    if not drew:
        plt.close(fig)
        return
    ax.set_title("Distribution of Selected Token Positions")
    ax.set_xlabel("Relative token position")
    ax.set_ylabel("Density")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(figure_dir / f"selected_token_position_distribution.{suffix}", dpi=200)
    plt.close(fig)


def plot_redundancy_proxy(figure_dir: Path, variant_summaries: dict[str, dict[str, Any]]) -> None:
    if plt is None:
        return
    labels = []
    values = []
    for variant in ["full", "no_redundancy_removal", "v_norm_only", "random_token"]:
        payload = variant_summaries.get(variant)
        if not payload:
            continue
        value = payload["packet_stats"].get("avg_selected_redundancy_penalty")
        if isinstance(value, (int, float)):
            labels.append(METHODS.get(variant, {}).get("label", variant))
            values.append(float(value))
    if len(values) < 2:
        return
    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    ax.bar(labels, values, color="#F58518")
    ax.set_title("Packet Redundancy under Sender Variants")
    ax.set_ylabel("Avg selected redundancy penalty")
    ax.tick_params(axis="x", rotation=30)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(figure_dir / f"packet_redundancy_proxy.{suffix}", dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build sender ablation tables and figures.")
    parser.add_argument("--run_dir", type=Path, required=True)
    parser.add_argument("--dataset", type=str, default=None)
    parser.add_argument("--run_name", type=str, default=None)
    parser.add_argument("--metric", type=str, default="f1", choices=("accuracy", "em", "f1"))
    parser.add_argument("--mode", type=str, default="eval_only")
    parser.add_argument("--prediction_cleaner", type=str, default="c2c_like", choices=("raw", "first_line", "answer_only", "c2c_like"))
    args = parser.parse_args()

    run_dir = args.run_dir.expanduser().resolve()
    figure_dir = run_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)

    variant_summaries: dict[str, dict[str, Any]] = {}
    full_score = None
    for variant_dir in sorted(path for path in run_dir.iterdir() if path.is_dir() and path.name != "figures"):
        if not (variant_dir / "summary.json").exists():
            continue
        summary, packet_stats = collect_variant_artifacts(variant_dir, args.prediction_cleaner)
        score = score_from_summary(summary, args.metric)
        variant_summaries[variant_dir.name] = {"summary": summary, "packet_stats": packet_stats, "score": score}
        if variant_dir.name == "full":
            full_score = score

    if full_score is None and variant_summaries:
        full_score = next(iter(variant_summaries.values()))["score"]

    rows = []
    for variant, payload in variant_summaries.items():
        method = METHODS.get(variant, {"label": variant, "change": "Sender ablation variant", "interpretation": "Custom sender ablation variant."})
        score = float(payload["score"])
        drop = float(full_score - score) if full_score is not None else 0.0
        summary = payload["summary"]
        rows.append(
            {
                "Method": method["label"],
                "Metric": args.metric.upper(),
                "Score": f"{score:.4f}",
                "Drop from Full": f"{drop:.4f}",
                "Retrain or Eval-only": "Retrain" if args.mode == "retrain" else "Eval-only",
                "Sender Change": method["change"],
                "Interpretation": method["interpretation"],
                "num_samples": summary.get("num_samples", summary.get("count", "")),
            }
        )

    write_tables(run_dir, rows)
    if rows:
        plot_bars(figure_dir, rows, args.metric, "sender_component_ablation", "Sender-side Packet Extraction Ablation", "Score")
        plot_bars(figure_dir, rows, args.metric, "sender_drop_from_full", "Performance Drop from Full Sender Extractor", "Drop from Full")
        plot_subset(figure_dir, rows, {"Early Layers", "Middle Layers", "Late Layers", "Mid-late Layers", "CPMB-Full"}, args.metric, "layer_group_ablation", "Effect of Sender Layer Selection")
        plot_subset(figure_dir, rows, {"Single Layer L16", "Single Layer L20", "CPMB-Full"}, args.metric, "single_layer_performance", "Single-layer Packet Performance")
        plot_subset(figure_dir, rows, {"Random Token", "V-norm Only", "K-relevance Only", "w/o Redundancy", "CPMB-Full"}, args.metric, "token_selection_strategy_comparison", "Token Selection Strategy Comparison")
        plot_position_distribution(run_dir, figure_dir, ["full", "random_token", "v_norm_only", "k_relevance_only"])
        plot_redundancy_proxy(figure_dir, variant_summaries)

    print(f"[plot_sender_ablation] wrote tables and figures to {run_dir}")


if __name__ == "__main__":
    main()
