import json
from pathlib import Path

import torch

root = Path(__file__).resolve().parent
checkpoints = root / "checkpoints"
rows = [json.loads(line) for line in (checkpoints / "validation_log.jsonl").read_text().splitlines()]
assert {4957, 9914, 14871}.issubset({row["step"] for row in rows})
assert all(row["validation_count"] == 500 for row in rows)
best = max(rows, key=lambda row: row["validation_accuracy"])
for name, step, epoch in [
    ("checkpoint_final.pt", 14871, 3),
    ("checkpoint_best.pt", best["step"], best["epoch"]),
]:
    checkpoint = torch.load(checkpoints / name, map_location="cpu", weights_only=True)
    assert (checkpoint["step"], checkpoint["epoch"]) == (step, epoch)
report = {
    "selection_metric": "A-D parsed validation accuracy",
    "tie_break": "earliest checkpoint",
    "validation_examples": 500,
    "validation_checkpoint_count": len(rows),
    "best_step": best["step"],
    "best_epoch": best["epoch"],
    "best_validation_accuracy": best["validation_accuracy"],
    "final_step": 14871,
    "final_epoch": 3,
}
(root / "checkpoint_selection.json").write_text(json.dumps(report, indent=2) + "\n")
print(report)
