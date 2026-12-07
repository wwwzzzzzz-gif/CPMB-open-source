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
except ImportError:  # pragma: no cover - fallback when torch is unavailable
    torch = None

try:
    from cpmb.utils.config import ensure_project_dirs
except ImportError:
    sys.path.append(str(Path(__file__).resolve().parents[2]))
    from cpmb.utils.config import ensure_project_dirs


DEFAULT_GROUP_BY = [
    "source_kind",
    "split",
    "baseline_kind",
    "sender_path",
    "reader_path",
    "context_length",
    "packet_length",
    "packet_proj_dim",
    "packet_latent_dim",
    "packet_pooling_mode",
    "candidate_pool_mode",
    "kd_schedule_type",
    "budget_mode",
    "experiment_group",
]

NUMERIC_FIELDS = [
    "metric_main",
    "exact_match",
    "f1",
    "count",
    "avg_selected_token_count",
    "avg_candidate_token_count",
    "avg_selected_candidate_ratio",
    "avg_candidate_layer_count",
    "avg_packet_slot_count",
    "avg_gate_value",
    "avg_gate_activation_ratio",
    "avg_packet_norm",
    "budget_proxy_loss",
    "budget_gate_penalty",
    "budget_packet_rms_penalty",
    "loss_total",
    "loss_ce",
    "loss_kd",
    "loss_budget",
    "lambda_kd_current",
    "kd_valid_ratio",
    "kd_valid_token_count",
    "kd_total_token_count",
    "kd_invalid_token_count",
    "kd_skipped_positions",
    "kd_out_of_range_positions",
]

RAW_MARKDOWN_FIELDS = [
    "run_name",
    "source_kind",
    "seed",
    "sender_path",
    "reader_path",
    "context_length",
    "packet_length",
    "packet_proj_dim",
    "packet_latent_dim",
    "t_sel",
    "t_cand",
    "receiver_inject_layer_indices",
    "packet_pooling_mode",
    "candidate_pool_mode",
    "kd_schedule_type",
    "budget_mode",
    "metric_main",
    "f1",
    "exact_match",
    "avg_selected_token_count",
    "avg_packet_slot_count",
    "avg_gate_value",
    "budget_proxy_loss",
]

AGG_MARKDOWN_FIELDS = [
    "experiment_group",
    "source_kind",
    "split",
    "sender_path",
    "reader_path",
    "context_length",
    "packet_length",
    "packet_latent_dim",
    "packet_pooling_mode",
    "candidate_pool_mode",
    "kd_schedule_type",
    "budget_mode",
    "count_runs",
    "metric_main_mean",
    "metric_main_std",
    "f1_mean",
    "f1_std",
    "avg_selected_token_count_mean",
    "avg_packet_slot_count_mean",
    "avg_gate_value_mean",
    "budget_proxy_loss_mean",
]

RAW_FIELD_PRIORITY = [
    "run_name",
    "experiment_name",
    "experiment_group",
    "source_kind",
    "baseline_kind",
    "split",
    "seed",
    "sender_path",
    "reader_path",
    "context_length",
    "packet_length",
    "packet_latent_dim",
    "packet_pooling_mode",
    "candidate_pool_mode",
    "kd_schedule_type",
    "budget_mode",
    "training_objective",
    "metric_main",
    "exact_match",
    "f1",
    "count",
    "avg_selected_token_count",
    "avg_candidate_token_count",
    "avg_selected_candidate_ratio",
    "avg_candidate_layer_count",
    "avg_packet_slot_count",
    "avg_gate_value",
    "avg_gate_activation_ratio",
    "avg_packet_norm",
    "budget_proxy_loss",
    "loss_total",
    "loss_ce",
    "loss_kd",
    "loss_budget",
    "lambda_kd_current",
    "kd_valid_ratio",
    "checkpoint_path",
    "summary_path",
    "output_path",
    "training_objective_config_json",
    "last_train_metrics_json",
]


def resolve_default_output_prefix() -> Path:
    paths = ensure_project_dirs()
    return paths.artifacts_root / "results" / "final" / "summary_bundle"


def resolve_default_input_roots() -> list[Path]:
    paths = ensure_project_dirs()
    return [
        paths.artifacts_root / "results",
        paths.checkpoints.train,
    ]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Collect CPMB train/eval artifacts and export paper-friendly tables."
    )
    parser.add_argument(
        "--input_roots",
        type=Path,
        nargs="*",
        default=resolve_default_input_roots(),
        help="Artifact roots to scan for summaries and train run directories.",
    )
    parser.add_argument(
        "--summary_paths",
        type=Path,
        nargs="*",
        default=None,
        help="Optional explicit summary files. These are merged with scanned summaries.",
    )
    parser.add_argument(
        "--output_prefix",
        type=Path,
        default=resolve_default_output_prefix(),
        help="Prefix for bundle/raw/aggregated exports.",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Recursively scan input roots. Enabled by default unless --no_recursive is set.",
    )
    parser.add_argument(
        "--no_recursive",
        action="store_true",
        help="Disable recursive scanning of input roots.",
    )
    parser.add_argument(
        "--run_name_contains",
        type=str,
        default=None,
        help="Keep only rows whose run_name contains this substring.",
    )
    parser.add_argument(
        "--experiment_prefix",
        type=str,
        default=None,
        help="Keep only rows whose experiment_name starts with this prefix.",
    )
    parser.add_argument(
        "--include_train_runs",
        action="store_true",
        help="Also emit train-only rows from experiment_setup/checkpoint metadata.",
    )
    parser.add_argument(
        "--group_by",
        type=str,
        default=",".join(DEFAULT_GROUP_BY),
        help="Comma-separated grouping fields for multi-seed aggregation.",
    )
    return parser


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}, got {type(data)!r}")
    return data


def maybe_read_json(path: Path | None) -> dict[str, Any]:
    if path is None or not path.is_file():
        return {}
    try:
        return read_json(path)
    except Exception:
        return {}


def maybe_load_checkpoint(path: str | Path | None) -> dict[str, Any]:
    if path is None or torch is None:
        return {}
    checkpoint_path = Path(path).expanduser().resolve()
    if not checkpoint_path.is_file():
        return {}
    try:
        payload = torch.load(str(checkpoint_path), map_location="cpu")
        return payload if isinstance(payload, dict) else {}
    except Exception:
        return {}


def resolve_summary_paths(
    input_roots: list[Path],
    summary_paths: list[Path] | None,
    recursive: bool,
) -> list[Path]:
    candidates: set[Path] = set()
    name_patterns = ("summary.json", "*_summary.json", "predictions_summary.json")
    scan_method = "rglob" if recursive else "glob"
    for root in input_roots:
        resolved_root = root.expanduser().resolve()
        if not resolved_root.exists():
            continue
        for pattern in name_patterns:
            iterator = getattr(resolved_root, scan_method)(pattern)
            for path in iterator:
                if path.is_file():
                    candidates.add(path.resolve())
    for raw_path in summary_paths or []:
        path = raw_path.expanduser().resolve()
        if path.is_file():
            candidates.add(path)
    return sorted(candidates)


def resolve_train_setup_paths(input_roots: list[Path], recursive: bool) -> list[Path]:
    candidates: set[Path] = set()
    scan_method = "rglob" if recursive else "glob"
    for root in input_roots:
        resolved_root = root.expanduser().resolve()
        if not resolved_root.exists():
            continue
        for path in getattr(resolved_root, scan_method)("experiment_setup.json"):
            if path.is_file():
                candidates.add(path.resolve())
    return sorted(candidates)


def infer_split_from_path(path: str | None) -> str:
    if not path:
        return "unknown"
    lowered = str(path).lower()
    for split in ("train", "validation", "test"):
        if split in lowered:
            return split
    return "unknown"


def infer_context_length(*values: Any) -> int | None:
    for value in values:
        if value is None:
            continue
        match = re.search(r"trunc(\d+)", str(value))
        if match:
            return int(match.group(1))
    for value in values:
        if isinstance(value, (int, float)) and value > 0:
            return int(value)
    return None


def infer_seed(*values: Any) -> int | None:
    for value in values:
        if isinstance(value, bool):
            continue
        if isinstance(value, int):
            return int(value)
    for value in values:
        if value is None:
            continue
        match = re.search(r"(?:^|[_/\-])seed[_\-]?(\d+)(?:$|[_/\-])", str(value).lower())
        if match:
            return int(match.group(1))
    return None


def normalize_experiment_group(name: str | None) -> str:
    if not name:
        return "unknown"
    return re.sub(r"([_\-])seed[_\-]?\d+$", "", name)


def stable_json(value: Any) -> str:
    if value in (None, "", {}, []):
        return ""
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def safe_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def resolve_checkpoint_path(
    config: dict[str, Any],
    run_name: str,
) -> Path | None:
    checkpoint_path = config.get("checkpoint_path")
    if checkpoint_path:
        path = Path(str(checkpoint_path)).expanduser().resolve()
        if path.is_file():
            return path
    default_dir = ensure_project_dirs().checkpoints.train / run_name
    for filename in ("checkpoint_best.pt", "checkpoint_last.pt", "checkpoint_final.pt"):
        candidate = default_dir / filename
        if candidate.is_file():
            return candidate
    return None


def resolve_setup_path(run_name: str, checkpoint_path: Path | None) -> Path | None:
    if checkpoint_path is not None:
        candidate = checkpoint_path.parent / "experiment_setup.json"
        if candidate.is_file():
            return candidate
    fallback = ensure_project_dirs().checkpoints.train / run_name / "experiment_setup.json"
    if fallback.is_file():
        return fallback
    return None


def merge_last_train_metrics(
    checkpoint_payload: dict[str, Any],
    setup_payload: dict[str, Any],
) -> dict[str, Any]:
    checkpoint_metrics = checkpoint_payload.get("last_train_metrics", {})
    if isinstance(checkpoint_metrics, dict) and checkpoint_metrics:
        return checkpoint_metrics
    setup_metrics = setup_payload.get("last_train_metrics", {})
    return setup_metrics if isinstance(setup_metrics, dict) else {}


def merge_training_objective_config(
    checkpoint_payload: dict[str, Any],
    setup_payload: dict[str, Any],
) -> dict[str, Any]:
    checkpoint_config = checkpoint_payload.get("training_objective_config", {})
    if isinstance(checkpoint_config, dict) and checkpoint_config:
        return checkpoint_config
    setup_config = setup_payload.get("training_objective_config", {})
    return setup_config if isinstance(setup_config, dict) else {}


def build_common_row(
    *,
    source_kind: str,
    run_name: str,
    experiment_name: str,
    split: str,
    baseline_kind: str | None,
    config: dict[str, Any],
    summary: dict[str, Any],
    runtime_info: dict[str, Any],
    setup_payload: dict[str, Any],
    checkpoint_payload: dict[str, Any],
    checkpoint_path: Path | None,
    summary_path: Path | None,
) -> dict[str, Any]:
    setup_config = setup_payload.get("config", {}) if isinstance(setup_payload, dict) else {}
    training_objective_config = merge_training_objective_config(
        checkpoint_payload,
        setup_payload,
    )
    last_train_metrics = merge_last_train_metrics(checkpoint_payload, setup_payload)
    seed = infer_seed(
        config.get("seed"),
        setup_config.get("seed"),
        checkpoint_payload.get("seed"),
        run_name,
        summary_path,
        checkpoint_path,
    )
    sender_path = (
        config.get("sender_path")
        or runtime_info.get("sender_path")
        or setup_config.get("sender_path")
    )
    reader_path = (
        config.get("reader_path")
        or runtime_info.get("reader_path")
        or setup_config.get("reader_path")
    )
    packet_space = (
        runtime_info.get("packet_space")
        or checkpoint_payload.get("packet_space")
        or "unknown"
    )
    packet_latent_dim = (
        runtime_info.get("packet_input_dim")
        if packet_space == "latent"
        else summary.get("packet_latent_dim")
        or config.get("packet_proj_dim")
        or setup_config.get("packet_proj_dim")
    )
    context_length = infer_context_length(
        config.get("test_input_path")
        or config.get("validation_input_path")
        or config.get("input_path"),
        setup_config.get("test_input_path")
        or setup_config.get("validation_input_path")
        or setup_config.get("train_input_path"),
        config.get("max_sender_input_length"),
        setup_config.get("max_sender_input_length"),
        config.get("baseline_max_input_length"),
    )
    f1_value = safe_float(summary.get("f1"))
    exact_match_value = safe_float(summary.get("exact_match"))
    metric_main = (
        f1_value
        if f1_value is not None
        else exact_match_value
        if exact_match_value is not None
        else safe_float(last_train_metrics.get("validation_f1"))
        or safe_float(checkpoint_payload.get("best_validation_f1"))
    )
    return {
        "run_name": run_name,
        "experiment_name": experiment_name,
        "experiment_group": normalize_experiment_group(run_name or experiment_name),
        "source_kind": source_kind,
        "baseline_kind": baseline_kind or "",
        "split": split,
        "seed": seed,
        "sender_path": sender_path or "",
        "reader_path": reader_path or "",
        "context_length": context_length,
        "packet_length": config.get("packet_length")
        or setup_config.get("packet_length")
        or summary.get("avg_packet_slot_count"),
        "packet_proj_dim": config.get("packet_proj_dim")
        or setup_config.get("packet_proj_dim")
        or packet_latent_dim,
        "packet_latent_dim": packet_latent_dim,
        "t_sel": config.get("t_sel") or setup_config.get("t_sel"),
        "t_cand": config.get("t_cand") or setup_config.get("t_cand"),
        "receiver_inject_layer_indices": stable_json(
            config.get("receiver_inject_layer_indices")
            or runtime_info.get("receiver_inject_layer_indices")
            or checkpoint_payload.get("receiver_inject_layer_indices")
            or setup_config.get("receiver_inject_layer_indices")
        ),
        "packet_pooling_mode": config.get("packet_pooling_mode")
        or checkpoint_payload.get("packet_pooling_mode")
        or setup_config.get("packet_pooling_mode")
        or "",
        "candidate_pool_mode": config.get("candidate_pool_mode")
        or setup_config.get("candidate_pool_mode")
        or "",
        "kd_schedule_type": config.get("kd_schedule_type")
        or training_objective_config.get("kd_schedule_type")
        or "",
        "budget_mode": config.get("budget_mode")
        or training_objective_config.get("budget_mode")
        or "",
        "training_objective": setup_payload.get("training_objective")
        or checkpoint_payload.get("training_objective")
        or "",
        "metric_main": metric_main,
        "exact_match": exact_match_value,
        "f1": f1_value,
        "count": summary.get("count"),
        "avg_selected_token_count": safe_float(summary.get("avg_selected_token_count")),
        "avg_candidate_token_count": safe_float(summary.get("avg_candidate_token_count")),
        "avg_selected_candidate_ratio": safe_float(summary.get("avg_selected_candidate_ratio")),
        "avg_candidate_layer_count": safe_float(summary.get("avg_candidate_layer_count")),
        "avg_packet_slot_count": safe_float(summary.get("avg_packet_slot_count")),
        "avg_gate_value": safe_float(summary.get("avg_gate_value")),
        "avg_gate_activation_ratio": safe_float(summary.get("avg_gate_activation_ratio")),
        "avg_packet_norm": safe_float(summary.get("avg_packet_norm")),
        "budget_proxy_loss": safe_float(summary.get("budget_proxy_loss")),
        "budget_gate_penalty": safe_float(summary.get("budget_gate_penalty")),
        "budget_packet_rms_penalty": safe_float(summary.get("budget_packet_rms_penalty")),
        "loss_total": safe_float(last_train_metrics.get("loss_total")),
        "loss_ce": safe_float(last_train_metrics.get("loss_ce")),
        "loss_kd": safe_float(last_train_metrics.get("loss_kd")),
        "loss_budget": safe_float(last_train_metrics.get("loss_budget")),
        "lambda_kd_current": safe_float(
            last_train_metrics.get("lambda_kd_current")
            or training_objective_config.get("kd_lambda_end")
        ),
        "kd_valid_ratio": safe_float(last_train_metrics.get("kd_valid_ratio")),
        "kd_valid_token_count": safe_float(last_train_metrics.get("kd_valid_token_count")),
        "kd_total_token_count": safe_float(last_train_metrics.get("kd_total_token_count")),
        "kd_invalid_token_count": safe_float(last_train_metrics.get("kd_invalid_token_count")),
        "kd_skipped_positions": safe_float(last_train_metrics.get("kd_skipped_positions")),
        "kd_out_of_range_positions": safe_float(last_train_metrics.get("kd_out_of_range_positions")),
        "checkpoint_path": str(checkpoint_path) if checkpoint_path is not None else "",
        "summary_path": str(summary_path) if summary_path is not None else "",
        "output_path": summary.get("output_path") or config.get("output_path") or "",
        "packet_space": packet_space,
        "receiver_projection_rank": runtime_info.get("receiver_projection_rank")
        or checkpoint_payload.get("receiver_projection_rank")
        or config.get("receiver_projection_rank")
        or setup_config.get("receiver_projection_rank"),
        "token_gate_enabled": runtime_info.get("receiver_use_token_gate")
        if runtime_info
        else checkpoint_payload.get("receiver_use_token_gate")
        or config.get("receiver_use_token_gate")
        or setup_config.get("receiver_use_token_gate"),
        "training_objective_config_json": stable_json(training_objective_config),
        "last_train_metrics_json": stable_json(last_train_metrics),
    }


def extract_eval_row(summary_path: Path) -> dict[str, Any] | None:
    payload = maybe_read_json(summary_path)
    if not payload:
        return None
    config = payload.get("config", {})
    summary = payload.get("summary", payload)
    if not isinstance(config, dict) or not isinstance(summary, dict):
        return None
    experiment_name = str(config.get("experiment_name") or summary_path.parent.name)
    run_name = str(payload.get("run_name") or summary_path.parent.name)
    runtime_info = payload.get("runtime_info", {})
    runtime_info = runtime_info if isinstance(runtime_info, dict) else {}
    source_kind = (
        "baseline_eval" if config.get("baseline_kind") else "cpmb_eval"
    )
    checkpoint_path = (
        None if source_kind == "baseline_eval" else resolve_checkpoint_path(config, run_name)
    )
    setup_path = resolve_setup_path(run_name, checkpoint_path)
    setup_payload = maybe_read_json(setup_path)
    return build_common_row(
        source_kind=source_kind,
        run_name=run_name,
        experiment_name=experiment_name,
        split=infer_split_from_path(
            config.get("test_input_path")
            or config.get("validation_input_path")
            or config.get("input_path")
        ),
        baseline_kind=str(config.get("baseline_kind") or ""),
        config=config,
        summary=summary,
        runtime_info=runtime_info,
        setup_payload=setup_payload,
        checkpoint_payload=maybe_load_checkpoint(checkpoint_path),
        checkpoint_path=checkpoint_path,
        summary_path=summary_path,
    )


def extract_train_row(setup_path: Path) -> dict[str, Any] | None:
    setup_payload = maybe_read_json(setup_path)
    if not setup_payload:
        return None
    config = setup_payload.get("config", {})
    if not isinstance(config, dict):
        return None
    run_name = str(setup_payload.get("run_name") or setup_path.parent.name)
    experiment_name = str(config.get("experiment_name") or run_name)
    checkpoint_path = None
    for filename in ("checkpoint_best.pt", "checkpoint_last.pt", "checkpoint_final.pt"):
        candidate = setup_path.parent / filename
        if candidate.is_file():
            checkpoint_path = candidate
            break
    checkpoint_payload = maybe_load_checkpoint(checkpoint_path)
    summary_like = {
        "count": 0,
        "output_path": "",
    }
    best_f1 = checkpoint_payload.get("best_validation_f1")
    best_exact_match = checkpoint_payload.get("best_validation_exact_match")
    if best_f1 is not None:
        summary_like["f1"] = best_f1
    if best_exact_match is not None:
        summary_like["exact_match"] = best_exact_match
    return build_common_row(
        source_kind="train_run",
        run_name=run_name,
        experiment_name=experiment_name,
        split="validation",
        baseline_kind="",
        config=config,
        summary=summary_like,
        runtime_info=setup_payload.get("runtime_info", {}),
        setup_payload=setup_payload,
        checkpoint_payload=checkpoint_payload,
        checkpoint_path=checkpoint_path,
        summary_path=setup_path,
    )


def row_matches_filters(
    row: dict[str, Any],
    *,
    run_name_contains: str | None,
    experiment_prefix: str | None,
) -> bool:
    run_name = str(row.get("run_name") or "")
    experiment_name = str(row.get("experiment_name") or "")
    if run_name_contains and run_name_contains not in run_name:
        return False
    if experiment_prefix and not experiment_name.startswith(experiment_prefix):
        return False
    return True


def compute_fieldnames(rows: list[dict[str, Any]], priority: list[str]) -> list[str]:
    if not rows:
        return list(priority)
    keys = set()
    for row in rows:
        keys.update(row.keys())
    ordered = [field for field in priority if field in keys]
    remaining = sorted(keys.difference(ordered))
    return ordered + remaining


def normalize_csv_value(value: Any) -> Any:
    if isinstance(value, dict) or isinstance(value, list):
        return stable_json(value)
    return value


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: normalize_csv_value(row.get(key)) for key in fieldnames})


def format_markdown_cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        if math.isfinite(value):
            return f"{value:.4f}"
        return ""
    return str(value)


def write_markdown(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        if not rows:
            handle.write("| status |\n| --- |\n| no rows |\n")
            return
        handle.write("| " + " | ".join(fieldnames) + " |\n")
        handle.write("| " + " | ".join(["---"] * len(fieldnames)) + " |\n")
        for row in rows:
            values = [format_markdown_cell(row.get(field)) for field in fieldnames]
            handle.write("| " + " | ".join(values) + " |\n")


def aggregate_rows(rows: list[dict[str, Any]], group_by: list[str]) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for row in rows:
        key = tuple(row.get(field) for field in group_by)
        grouped.setdefault(key, []).append(row)

    aggregated_rows: list[dict[str, Any]] = []
    for key, items in sorted(grouped.items(), key=lambda item: str(item[0])):
        aggregate: dict[str, Any] = {
            field: value for field, value in zip(group_by, key)
        }
        seeds = sorted(
            {
                int(seed)
                for seed in (row.get("seed") for row in items)
                if isinstance(seed, int)
            }
        )
        aggregate["count_runs"] = len(items)
        aggregate["seed_count"] = len(seeds)
        aggregate["seed_values"] = ",".join(str(seed) for seed in seeds)
        for field in NUMERIC_FIELDS:
            values = [safe_float(row.get(field)) for row in items]
            filtered_values = [value for value in values if value is not None]
            if not filtered_values:
                continue
            aggregate[f"{field}_mean"] = float(statistics.mean(filtered_values))
            aggregate[f"{field}_std"] = (
                float(statistics.stdev(filtered_values))
                if len(filtered_values) > 1
                else 0.0
            )
        aggregated_rows.append(aggregate)
    return aggregated_rows


def main() -> None:
    args = build_arg_parser().parse_args()
    recursive = not args.no_recursive
    if args.recursive:
        recursive = True
    output_prefix = args.output_prefix.expanduser().resolve()
    group_by = [field.strip() for field in args.group_by.split(",") if field.strip()]

    summary_paths = resolve_summary_paths(args.input_roots, args.summary_paths, recursive)
    setup_paths = resolve_train_setup_paths(args.input_roots, recursive)

    rows: list[dict[str, Any]] = []
    covered_run_names: set[str] = set()
    for summary_path in summary_paths:
        row = extract_eval_row(summary_path)
        if row is None:
            continue
        if not row_matches_filters(
            row,
            run_name_contains=args.run_name_contains,
            experiment_prefix=args.experiment_prefix,
        ):
            continue
        rows.append(row)
        covered_run_names.add(str(row.get("run_name") or ""))

    if args.include_train_runs:
        for setup_path in setup_paths:
            row = extract_train_row(setup_path)
            if row is None:
                continue
            run_name = str(row.get("run_name") or "")
            if run_name in covered_run_names:
                continue
            if not row_matches_filters(
                row,
                run_name_contains=args.run_name_contains,
                experiment_prefix=args.experiment_prefix,
            ):
                continue
            rows.append(row)

    rows.sort(
        key=lambda row: (
            str(row.get("source_kind") or ""),
            str(row.get("experiment_group") or ""),
            str(row.get("run_name") or ""),
            str(row.get("split") or ""),
            int(row.get("seed")) if isinstance(row.get("seed"), int) else 10**9,
        )
    )
    aggregated_rows = aggregate_rows(rows, group_by)

    raw_fieldnames = compute_fieldnames(rows, RAW_FIELD_PRIORITY)
    agg_fieldnames = compute_fieldnames(
        aggregated_rows,
        DEFAULT_GROUP_BY
        + ["count_runs", "seed_count", "seed_values"]
        + [f"{field}_mean" for field in NUMERIC_FIELDS]
        + [f"{field}_std" for field in NUMERIC_FIELDS],
    )

    bundle = {
        "rows": rows,
        "aggregated_rows": aggregated_rows,
        "group_by": group_by,
    }
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    with output_prefix.with_suffix(".json").open("w", encoding="utf-8") as handle:
        json.dump(bundle, handle, ensure_ascii=False, indent=2)
    write_csv(output_prefix.with_suffix(".csv"), rows, raw_fieldnames)
    write_markdown(output_prefix.with_suffix(".md"), rows, RAW_MARKDOWN_FIELDS)

    aggregated_prefix = output_prefix.with_name(f"{output_prefix.name}_aggregated")
    with aggregated_prefix.with_suffix(".json").open("w", encoding="utf-8") as handle:
        json.dump({"aggregated_rows": aggregated_rows, "group_by": group_by}, handle, ensure_ascii=False, indent=2)
    write_csv(aggregated_prefix.with_suffix(".csv"), aggregated_rows, agg_fieldnames)
    write_markdown(
        aggregated_prefix.with_suffix(".md"),
        aggregated_rows,
        AGG_MARKDOWN_FIELDS,
    )

    print(f"[summarize_results] summaries_scanned={len(summary_paths)}")
    print(f"[summarize_results] rows={len(rows)} aggregated_rows={len(aggregated_rows)}")
    print(f"[summarize_results] raw_json={output_prefix.with_suffix('.json')}")
    print(f"[summarize_results] raw_csv={output_prefix.with_suffix('.csv')}")
    print(f"[summarize_results] raw_md={output_prefix.with_suffix('.md')}")
    print(f"[summarize_results] aggregated_json={aggregated_prefix.with_suffix('.json')}")
    print(f"[summarize_results] aggregated_csv={aggregated_prefix.with_suffix('.csv')}")
    print(f"[summarize_results] aggregated_md={aggregated_prefix.with_suffix('.md')}")


if __name__ == "__main__":
    main()
