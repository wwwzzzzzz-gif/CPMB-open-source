import json
import math
import statistics
import sys
from pathlib import Path

import numpy as np

directory, data_path = map(Path, sys.argv[1:3])
limit = int(sys.argv[3])
def rows(path):
    with path.open() as handle:
        return [json.loads(line) for line in handle]
gold = rows(data_path)[:limit]
ids = [r["id"] for r in gold]
assert len(ids) == len(set(ids)) == limit
scores = {}
report = {"n": limit, "methods": {}}
for method in ("cpmb", "no_comm", "text_comm"):
    items = rows(directory / f"{method}.jsonl")
    assert [r["id"] for r in items] == ids, method
    assert [r["gold_answer"] for r in items] == [r["answer"] for r in gold], method
    f1 = np.array([r["f1"] for r in items])
    assert np.isfinite(f1).all() and ((0 <= f1) & (f1 <= 1)).all()
    scores[method] = f1
    summary = json.loads((directory / f"{method}.summary.json").read_text())
    reported = summary.get("summary", summary)
    assert math.isclose(reported["f1"], float(f1.mean()), abs_tol=1e-12), method
    report["methods"][method] = {
        "f1": float(f1.mean()), "exact_match": reported["exact_match"],
        "truncated_count": sum(bool(r.get("prompt_was_truncated", False)) for r in items),
    }
if limit == 1451:
    rng = np.random.default_rng(42)
    ix = rng.integers(0, limit, size=(10000, limit))
    report["paired_question_bootstrap"] = {}
    for method in ("no_comm", "text_comm"):
        delta = scores["cpmb"] - scores[method]
        report["paired_question_bootstrap"][f"cpmb_minus_{method}"] = {
            "delta": float(delta.mean()),
            "ci95": np.quantile(delta[ix].mean(1), [0.025, 0.975]).tolist(),
        }
(directory / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
