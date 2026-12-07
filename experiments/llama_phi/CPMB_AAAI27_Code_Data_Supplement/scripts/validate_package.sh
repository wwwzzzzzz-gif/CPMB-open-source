#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
python - <<'PY2'
import hashlib, json
from pathlib import Path
try:
    import yaml
except ImportError as exc:
    raise SystemExit(f"PyYAML is required for validation: {exc}")
for p in Path('.').rglob('*.json'):
    json.loads(p.read_text(encoding='utf-8'))
for p in Path('.').rglob('*.jsonl'):
    for n,line in enumerate(p.read_text(encoding='utf-8').splitlines(), 1):
        if line.strip(): json.loads(line)
for p in Path('.').rglob('*.yaml'):
    yaml.safe_load(p.read_text(encoding='utf-8'))
for p in Path('.').rglob('*.yml'):
    yaml.safe_load(p.read_text(encoding='utf-8'))
manifest=Path('MANIFEST.sha256')
for line in manifest.read_text(encoding='utf-8').splitlines():
    digest, rel=line.split('  ',1); actual=hashlib.sha256(Path(rel).read_bytes()).hexdigest()
    if actual != digest: raise SystemExit(f"manifest mismatch: {rel}")
for bad in ('/'+'root'+'/', '/'+'home'+'/', 'github'+'_pat'+'_', 'hf'+'_', 'WANDB'+'_API'+'_KEY'):
    hits=[]
    for p in Path('.').rglob('*'):
        if p.is_file() and p.suffix in {'.py','.sh','.md','.json','.yaml','.yml','.txt'}:
            content=p.read_text(encoding='utf-8',errors='ignore')
            if bad in content and not (bad == 'hf'+'_' and content.replace('hf_hub_download','').find(bad) < 0): hits.append(str(p))
    if hits: raise SystemExit(f"forbidden token {bad}: {hits[:5]}")
print('package validation passed')
PY2
python -m compileall -q src tests scripts
find scripts -type f -name '*.sh' -print0 | xargs -0 -r -n1 bash -n
