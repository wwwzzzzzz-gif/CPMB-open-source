from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def resolve(root: Path, value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else root / path


def model_type(path: Path) -> tuple[str, list[str]]:
    config_path = path / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"missing model config: {config_path}")
    payload = read_json(config_path)
    return str(payload.get("model_type", "")).lower(), [
        str(item) for item in payload.get("architectures", [])
    ]


def audit_model(path: Path, role: str) -> list[str]:
    issues: list[str] = []
    if not path.is_dir():
        return [f"{role} model directory is missing: {path}"]
    kind, architectures = model_type(path)
    names = " ".join(architectures).lower()
    expected = "qwen2" if role == "sender" else "llama"
    if expected not in kind and expected not in names:
        issues.append(
            f"{role} must be {expected}; found model_type={kind!r}, architectures={architectures}"
        )
    if not list(path.glob("*.safetensors")) and not (path / "pytorch_model.bin").is_file():
        issues.append(f"{role} has no model weight file: {path}")
    return issues


def load_records(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"non-object JSON at {path}:{line_number}")
            rows.append(row)
    return rows


def record_id(row: dict[str, Any], index: int) -> str:
    return str(row.get("id") or row.get("sample_id") or f"row_{index}")


def audit_dataset(root: Path, name: str, spec: dict[str, Any]) -> tuple[list[str], dict[str, Any]]:
    issues: list[str] = []
    report: dict[str, Any] = {"task": spec["task"], "metric": spec["metric"], "splits": {}}
    ids_by_split: dict[str, set[str]] = {}
    for split in ("train", "validation", "eval"):
        path = resolve(root, spec[split])
        if not path.is_file():
            issues.append(f"{name}.{split} is missing: {path}")
            continue
        rows = load_records(path)
        ids = {record_id(row, index) for index, row in enumerate(rows)}
        ids_by_split[split] = ids
        missing_question = sum(not str(row.get("question", "")).strip() for row in rows)
        missing_context = sum(not str(row.get("context") or row.get("fact") or row.get("sender_input") or "").strip() for row in rows)
        missing_answer = sum(not (row.get("answer") or row.get("answers") or row.get("gold")) for row in rows)
        bad_choices = 0
        if spec["task"] == "mcqa":
            bad_choices = sum(not isinstance(row.get("choices"), list) or len(row.get("choices", [])) < 2 for row in rows)
        duplicates = len(rows) - len(ids)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        report["splits"][split] = {
            "path": str(path), "samples": len(rows), "sha256": digest,
            "duplicate_ids": duplicates, "missing_question": missing_question,
            "missing_context": missing_context, "missing_answer": missing_answer,
            "bad_choices": bad_choices,
        }
        if not rows or missing_question or missing_context or missing_answer or bad_choices or duplicates:
            issues.append(f"{name}.{split} failed schema audit: {report['splits'][split]}")
    for left, right in (("train", "validation"), ("train", "eval"), ("validation", "eval")):
        if left in ids_by_split and right in ids_by_split:
            overlap = ids_by_split[left] & ids_by_split[right]
            report[f"{left}_{right}_id_overlap"] = len(overlap)
            if overlap:
                issues.append(f"{name} has {len(overlap)} overlapping IDs between {left} and {right}")
    return issues, report


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit Qwen sender -> Llama receiver main-table inputs.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    config_path = args.config.expanduser().resolve()
    project_root = config_path.parents[3]
    config = read_json(config_path)
    issues: list[str] = []
    models = {key: resolve(project_root, value) for key, value in config["models"].items()}
    issues.extend(audit_model(models["sender"], "sender"))
    issues.extend(audit_model(models["receiver"], "receiver"))
    report: dict[str, Any] = {
        "experiment": config["experiment"],
        "model_direction": {"sender": str(models["sender"]), "receiver": str(models["receiver"])},
        "datasets": {},
    }
    for name, spec in config["datasets"].items():
        dataset_issues, dataset_report = audit_dataset(project_root, name, spec)
        issues.extend(dataset_issues)
        report["datasets"][name] = dataset_report
    report["ok"] = not issues
    report["issues"] = issues
    output = args.output or project_root / "outputs/main_table/qwen_llama_v01/setup_audit.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if issues:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
