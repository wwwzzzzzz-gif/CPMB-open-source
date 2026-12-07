"""Validate source syntax and configuration files without loading models."""
import ast
import json
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
errors = []
counts = {"python": 0, "json": 0, "yaml": 0}
try:
    import yaml
except ImportError:
    yaml = None
for path in root.rglob("*"):
    if not path.is_file() or ".git" in path.parts:
        continue
    try:
        if path.suffix == ".py":
            ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
            counts["python"] += 1
        elif path.suffix == ".json":
            json.loads(path.read_text(encoding="utf-8-sig"))
            counts["json"] += 1
        elif path.suffix in {".yaml", ".yml"} and yaml is not None:
            yaml.safe_load(path.read_text(encoding="utf-8-sig"))
            counts["yaml"] += 1
    except (SyntaxError, ValueError, UnicodeError) as exc:
        errors.append((str(path.relative_to(root)), str(exc)))
    except Exception as exc:
        errors.append((str(path.relative_to(root)), str(exc)))
print(json.dumps({"validated": counts, "errors": errors}, indent=2))
if yaml is None:
    print("PyYAML not installed: YAML validation skipped.")
sys.exit(bool(errors))
