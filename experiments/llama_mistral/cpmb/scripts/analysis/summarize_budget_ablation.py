#!/usr/bin/env python
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any


def load_summary(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict) and "summary" in payload and isinstance(payload["summary"], dict):
        return payload["summary"]
    return payload


def fmt(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("usage: summarize_budget_ablation.py RUN_DIR")
    run_dir = Path(sys.argv[1]).expanduser().resolve()
    summaries = []
    for path in sorted(run_dir.glob("*/summary.json")):
        try:
            summary = load_summary(path)
        except json.JSONDecodeError:
            continue
        summary["variant_dir"] = path.parent.name
        summaries.append(summary)

    if not summaries:
        raise SystemExit(f"No variant summaries found under {run_dir}")

    full_budget_score = None
    for summary in summaries:
        if "full_budget" in str(summary.get("ablation_name") or summary.get("variant_dir")):
            full_budget_score = float(summary.get("cleaned_f1", summary.get("f1", 0.0)))
            break
    if full_budget_score is None:
        full_budget_score = max(float(s.get("cleaned_f1", s.get("f1", 0.0))) for s in summaries)

    rows = []
    for summary in summaries:
        f1 = float(summary.get("cleaned_f1", summary.get("f1", 0.0)))
        em = float(summary.get("cleaned_exact_match", summary.get("em", 0.0)))
        row = {
            "Method": summary.get("ablation_name") or summary.get("variant_dir"),
            "EM": em,
            "F1": f1,
            "requested_M": summary.get("requested_packet_slots_M"),
            "requested_dz": summary.get("requested_packet_dim_dz"),
            "effective_M": summary.get("packet_slots_M"),
            "effective_dz": summary.get("packet_dim_dz"),
            "packet_elements": summary.get("total_packet_elements"),
            "packet_bytes": summary.get("packet_bytes"),
            "text_bytes_avg": summary.get("text_message_bytes_avg"),
            "kv_bytes_est": summary.get("full_kv_bytes_estimated"),
            "compression_ratio_text": summary.get("compression_ratio_text"),
            "compression_ratio_kv": summary.get("compression_ratio_kv"),
            "relative_cost_vs_text": summary.get("relative_cost_vs_text"),
            "relative_cost_vs_full_kv": summary.get("relative_cost_vs_full_kv"),
            "drop_from_full_budget": full_budget_score - f1,
            "num_samples": summary.get("num_samples"),
        }
        rows.append(row)

    rows.sort(key=lambda r: (str(r["Method"])))
    out_csv = run_dir / "budget_ablation_table.csv"
    fieldnames = list(rows[0].keys())
    with out_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    out_md = run_dir / "budget_ablation_table.md"
    md_cols = ["Method", "EM", "F1", "effective_M", "effective_dz", "packet_bytes", "compression_ratio_kv", "drop_from_full_budget"]
    lines = ["|" + "|".join(md_cols) + "|", "|" + "|".join(["-" for _ in md_cols]) + "|"]
    for row in rows:
        lines.append("|" + "|".join(fmt(row.get(col)) for col in md_cols) + "|")
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"[summarize_budget_ablation] wrote {out_csv}")
    print(f"[summarize_budget_ablation] wrote {out_md}")


if __name__ == "__main__":
    main()
