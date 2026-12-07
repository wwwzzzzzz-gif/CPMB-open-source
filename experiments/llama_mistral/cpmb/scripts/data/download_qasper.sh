#!/usr/bin/env bash

set -euo pipefail

log() {
  printf '[download_qasper] %s\n' "$*"
}

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/../../.." && pwd)"
RAW_ROOT="${PROJECT_ROOT}/artifacts/data/raw/qasper"
PYTHON_BIN="${PYTHON_BIN:-python3}"
DATASET_REPO="${QASPER_HF_REPO:-allenai/qasper}"
DATASET_REVISION="${QASPER_HF_REVISION:-refs/convert/parquet}"

mkdir -p "${RAW_ROOT}"

if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
  log "Python interpreter not found: ${PYTHON_BIN}"
  exit 1
fi

# Assumption:
# The official `allenai/qasper` repository keeps the canonical dataset metadata,
# while the raw payload is most maintainable to fetch from Hugging Face's
# auto-converted parquet revision. This avoids relying on remote dataset-script
# execution and produces stable local files under artifacts/data/raw/.
download_split() {
  local split="$1"
  local repo_filename="qasper/${split}/0000.parquet"
  local output_path="${RAW_ROOT}/qasper_${split}.parquet"

  if [[ -f "${output_path}" ]]; then
    log "Found existing ${output_path}; skipping ${split}."
    return 0
  fi

  log "Downloading ${split} split from ${DATASET_REPO}@${DATASET_REVISION} ..."
  "${PYTHON_BIN}" - "${DATASET_REPO}" "${DATASET_REVISION}" "${repo_filename}" "${output_path}" <<'PY'
import shutil
import sys
from pathlib import Path

try:
    from huggingface_hub import hf_hub_download
except ImportError as exc:
    raise SystemExit(
        "Missing dependency `huggingface_hub`. Install the environment first."
    ) from exc

repo_id, revision, filename, output_path = sys.argv[1:]
output = Path(output_path)
output.parent.mkdir(parents=True, exist_ok=True)

cached_path = hf_hub_download(
    repo_id=repo_id,
    filename=filename,
    repo_type="dataset",
    revision=revision,
)
shutil.copy2(cached_path, output)
print(output)
PY

  log "Saved ${split} split to ${output_path}."
}

log "Project root: ${PROJECT_ROOT}"
log "Raw data directory: ${RAW_ROOT}"

download_split "train"
download_split "validation"
download_split "test"

log "Qasper download complete."
log "Next step: preprocess with cpmb/src/cpmb/data/preprocess_qasper.py"
