from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

try:
    from cpmb.eval.export_utils import (
        compute_fieldnames,
        load_result_rows,
        normalize_scalar,
        safe_int,
        write_csv,
        write_markdown,
    )
except ImportError:
    sys.path.append(str(Path(__file__).resolve().parents[2]))
    from cpmb.eval.export_utils import (
        compute_fieldnames,
        load_result_rows,
        normalize_scalar,
        safe_int,
        write_csv,
        write_markdown,
    )


RUN_PRIORITY = [
    "experiment_group",
    "run_name",
    "source_kind",
    "objective_variant",
    "path_variant",
    "sender_path",
    "reader_path",
    "packet_length",
    "context_length",
    "seed",
    "summary_exists",
    "checkpoint_exists",
    "export_present",
    "status",
    "results_dir",
    "summary_path",
    "checkpoint_path",
]

GROUP_PRIORITY = [
    "experiment_group",
    "source_kind",
    "objective_variant",
    "path_variant",
    "sender_path",
    "reader_path",
    "packet_length",
    "context_length",
    "expected_runs",
    "finished_runs",
    "finished_not_exported_runs",
    "missing_summary_runs",
    "missing_checkpoint_runs",
    "pending_runs",
    "exported_runs",
    "export_status",
    "expected_seeds",
    "finished_seeds",
    "missing_seeds",
    "group_status",
]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Check CPMB experiment manifest coverage and artifact status."
    )
    parser.add_argument("--manifest_path", type=Path, required=True)
    parser.add_argument("--output_prefix", type=Path, required=True)
    parser.add_argument(
        "--export_path",
        type=Path,
        default=None,
        help="Optional raw or aggregated export bundle for export-coverage checks.",
    )
    return parser


def load_manifest_rows(manifest_path: Path) -> list[dict[str, Any]]:
    with manifest_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = [{key: normalize_scalar(value) for key, value in row.items()} for row in reader]
    if not rows:
        raise ValueError(f"Manifest has no rows: {manifest_path}")
    return rows


def derive_export_presence(
    export_path: Path | None,
) -> tuple[set[str], set[str], str]:
    if export_path is None:
        return set(), set(), "none"
    rows, is_aggregated = load_result_rows(export_path)
    run_names: set[str] = set()
    experiment_groups: set[str] = set()
    for row in rows:
        run_name = str(row.get("run_name") or "")
        experiment_group = str(row.get("experiment_group") or "")
        if run_name:
            run_names.add(run_name)
        if experiment_group:
            experiment_groups.add(experiment_group)
    return run_names, experiment_groups, "aggregated" if is_aggregated else "raw"


def path_exists(path_value: Any) -> bool:
    if not path_value:
        return False
    return Path(str(path_value)).expanduser().resolve().is_file()


def compute_run_status(
    row: dict[str, Any],
    *,
    export_run_names: set[str],
    export_groups: set[str],
) -> dict[str, Any]:
    source_kind = str(row.get("source_kind") or "")
    run_name = str(row.get("run_name") or "")
    experiment_group = str(row.get("experiment_group") or "")
    summary_exists = path_exists(row.get("summary_path"))
    checkpoint_required = source_kind != "baseline_eval"
    checkpoint_exists = path_exists(row.get("checkpoint_path")) if checkpoint_required else False
    export_present = run_name in export_run_names or experiment_group in export_groups

    if summary_exists and (not checkpoint_required or checkpoint_exists):
        status = "finished" if export_present else "finished_not_exported"
    elif checkpoint_required and checkpoint_exists and not summary_exists:
        status = "missing_summary"
    elif summary_exists and checkpoint_required and not checkpoint_exists:
        status = "missing_checkpoint"
    else:
        status = "pending"

    status_row = dict(row)
    status_row.update(
        {
            "summary_exists": summary_exists,
            "checkpoint_exists": checkpoint_exists if checkpoint_required else None,
            "export_present": export_present,
            "status": status,
        }
    )
    return status_row


def stable_seed_list(rows: list[dict[str, Any]], *, only_finished: bool = False) -> list[int]:
    seeds: list[int] = []
    for row in rows:
        if only_finished and str(row.get("status") or "") not in {
            "finished",
            "finished_not_exported",
        }:
            continue
        seed = safe_int(row.get("seed"))
        if seed is not None:
            seeds.append(seed)
    return sorted(set(seeds))


def summarize_groups(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get("experiment_group") or "")].append(row)

    summaries: list[dict[str, Any]] = []
    for experiment_group, group_rows in sorted(grouped.items()):
        first = group_rows[0]
        counts = defaultdict(int)
        for row in group_rows:
            counts[str(row.get("status") or "pending")] += 1

        expected_seeds = stable_seed_list(group_rows)
        finished_seeds = stable_seed_list(group_rows, only_finished=True)
        missing_seeds = sorted(set(expected_seeds).difference(finished_seeds))
        finished_like_runs = counts["finished"] + counts["finished_not_exported"]
        group_status = "finished" if finished_like_runs == len(group_rows) else "incomplete"
        export_status = "exported" if counts["finished"] == len(group_rows) else "missing_export"

        summaries.append(
            {
                "experiment_group": experiment_group,
                "source_kind": first.get("source_kind"),
                "objective_variant": first.get("objective_variant"),
                "path_variant": first.get("path_variant"),
                "sender_path": first.get("sender_path"),
                "reader_path": first.get("reader_path"),
                "packet_length": first.get("packet_length"),
                "context_length": first.get("context_length"),
                "expected_runs": len(group_rows),
                "finished_runs": counts["finished"],
                "finished_not_exported_runs": counts["finished_not_exported"],
                "missing_summary_runs": counts["missing_summary"],
                "missing_checkpoint_runs": counts["missing_checkpoint"],
                "pending_runs": counts["pending"],
                "exported_runs": sum(1 for row in group_rows if row.get("export_present")),
                "export_status": export_status,
                "expected_seeds": ",".join(str(seed) for seed in expected_seeds),
                "finished_seeds": ",".join(str(seed) for seed in finished_seeds),
                "missing_seeds": ",".join(str(seed) for seed in missing_seeds),
                "group_status": group_status,
            }
        )
    return summaries


def main() -> None:
    args = build_arg_parser().parse_args()
    manifest_path = args.manifest_path.expanduser().resolve()
    output_prefix = args.output_prefix.expanduser().resolve()
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    export_path = args.export_path.expanduser().resolve() if args.export_path else None

    manifest_rows = load_manifest_rows(manifest_path)
    export_run_names, export_groups, export_mode = derive_export_presence(export_path)
    run_rows = [
        compute_run_status(
            row,
            export_run_names=export_run_names,
            export_groups=export_groups,
        )
        for row in manifest_rows
    ]
    group_rows = summarize_groups(run_rows)

    run_fieldnames = compute_fieldnames(run_rows, RUN_PRIORITY)
    group_fieldnames = compute_fieldnames(group_rows, GROUP_PRIORITY)

    run_csv = output_prefix.with_name(f"{output_prefix.name}_runs.csv")
    run_md = output_prefix.with_name(f"{output_prefix.name}_runs.md")
    run_json = output_prefix.with_name(f"{output_prefix.name}_runs.json")
    group_csv = output_prefix.with_name(f"{output_prefix.name}_groups.csv")
    group_md = output_prefix.with_name(f"{output_prefix.name}_groups.md")
    group_json = output_prefix.with_name(f"{output_prefix.name}_groups.json")
    summary_json = output_prefix.with_name(f"{output_prefix.name}_summary.json")

    write_csv(run_csv, run_rows, run_fieldnames)
    write_markdown(run_md, run_rows, run_fieldnames)
    write_csv(group_csv, group_rows, group_fieldnames)
    write_markdown(group_md, group_rows, group_fieldnames)

    with run_json.open("w", encoding="utf-8") as handle:
        json.dump({"rows": run_rows}, handle, ensure_ascii=False, indent=2)
    with group_json.open("w", encoding="utf-8") as handle:
        json.dump({"rows": group_rows}, handle, ensure_ascii=False, indent=2)

    summary_payload = {
        "manifest_path": str(manifest_path),
        "export_path": str(export_path) if export_path else None,
        "export_mode": export_mode,
        "total_runs": len(run_rows),
        "finished_runs": sum(1 for row in run_rows if row.get("status") == "finished"),
        "finished_not_exported_runs": sum(
            1 for row in run_rows if row.get("status") == "finished_not_exported"
        ),
        "missing_summary_runs": sum(
            1 for row in run_rows if row.get("status") == "missing_summary"
        ),
        "missing_checkpoint_runs": sum(
            1 for row in run_rows if row.get("status") == "missing_checkpoint"
        ),
        "pending_runs": sum(1 for row in run_rows if row.get("status") == "pending"),
        "group_count": len(group_rows),
        "incomplete_groups": sum(
            1 for row in group_rows if str(row.get("group_status") or "") != "finished"
        ),
        "outputs": {
            "run_csv": str(run_csv),
            "run_md": str(run_md),
            "run_json": str(run_json),
            "group_csv": str(group_csv),
            "group_md": str(group_md),
            "group_json": str(group_json),
        },
    }
    with summary_json.open("w", encoding="utf-8") as handle:
        json.dump(summary_payload, handle, ensure_ascii=False, indent=2)

    print(f"[check_experiment_status] manifest={manifest_path}")
    print(f"[check_experiment_status] runs={len(run_rows)} groups={len(group_rows)}")
    print(f"[check_experiment_status] summary={summary_json}")


if __name__ == "__main__":
    main()
