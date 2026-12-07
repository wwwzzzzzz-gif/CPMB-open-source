#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/../../../.." && pwd)"

export PYTHONPATH="${PROJECT_ROOT}/cpmb/src${PYTHONPATH:+:${PYTHONPATH}}"

if [[ -n "${PYTHON_BIN:-}" ]]; then
  PYTHON_EXEC="${PYTHON_BIN}"
elif [[ -n "${CONDA_PREFIX:-}" && -x "${CONDA_PREFIX}/bin/python" ]]; then
  PYTHON_EXEC="${CONDA_PREFIX}/bin/python"
elif command -v python >/dev/null 2>&1; then
  PYTHON_EXEC="python"
else
  PYTHON_EXEC="python3"
fi

DATA_FILE=""
DATA_FILE_EXPLICIT=0
SENDER_CACHE_DIR="${PROJECT_ROOT}/artifacts/cache/sender_states/hotpotqa_longqa_v01/hotpotqa_validation"
OUTPUT_DIR="${PROJECT_ROOT}/outputs/analysis/cache_compressibility_v01/hotpotqa"
LAYERS="${LAYERS:-12,16,20,24}"
CACHE_TYPES="${CACHE_TYPES:-value,key}"
TOKEN_MODES="${TOKEN_MODES:-all,first,random,last}"
MAX_SAMPLES="${MAX_SAMPLES:-64}"
MAX_TOKENS_PER_SAMPLE="${MAX_TOKENS_PER_SAMPLE:-128}"
CENTER="${CENTER:-true}"
SEED="${SEED:-42}"
INSPECT_FIRST=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --data-file)
      DATA_FILE="$2"
      DATA_FILE_EXPLICIT=1
      shift 2
      ;;
    --sender-cache-dir)
      SENDER_CACHE_DIR="$2"
      shift 2
      ;;
    --output-dir)
      OUTPUT_DIR="$2"
      shift 2
      ;;
    --max-samples)
      MAX_SAMPLES="$2"
      shift 2
      ;;
    --max-tokens-per-sample)
      MAX_TOKENS_PER_SAMPLE="$2"
      shift 2
      ;;
    --inspect-first)
      INSPECT_FIRST=1
      shift
      ;;
    *)
      printf 'Unknown argument: %s\n' "$1" >&2
      exit 1
      ;;
  esac
done

if [[ "${DATA_FILE_EXPLICIT}" == "0" ]]; then
  CANDIDATES=()
  if [[ -d "${PROJECT_ROOT}/artifacts/data" ]]; then
    while IFS= read -r path; do
      lower_path="${path,,}"
      if [[ "${lower_path}" == *hotpotqa* && ( "${lower_path}" == *validation* || "${lower_path}" == *test* ) ]]; then
        CANDIDATES+=("${path}")
      fi
    done < <(find "${PROJECT_ROOT}/artifacts/data" -type f \( -name '*.json' -o -name '*.jsonl' \) 2>/dev/null | sort)
  fi

  if [[ "${#CANDIDATES[@]}" -ne 1 ]]; then
    printf '[cache_compressibility_v01] Could not uniquely determine HotpotQA validation/test data file under artifacts/data.\n' >&2
    if [[ "${#CANDIDATES[@]}" -gt 0 ]]; then
      printf '[cache_compressibility_v01] Candidates:\n' >&2
      printf '  %s\n' "${CANDIDATES[@]}" >&2
    fi
    printf '[cache_compressibility_v01] Please rerun with --data-file /path/to/hotpotqa_validation.jsonl\n' >&2
    exit 2
  fi
  DATA_FILE="${CANDIDATES[0]}"
fi

SPLIT="validation"
lower_data_file="${DATA_FILE,,}"
if [[ "${lower_data_file}" == *test* ]]; then
  SPLIT="test"
fi

printf '[cache_compressibility_v01] git_branch=%s\n' "$(git -C "${PROJECT_ROOT}" branch --show-current 2>/dev/null || printf unknown)"
printf '[cache_compressibility_v01] python=%s\n' "$("${PYTHON_EXEC}" -c 'import sys; print(sys.executable)')"
printf '[cache_compressibility_v01] data_file=%s exists=%s\n' "${DATA_FILE}" "$([[ -f "${DATA_FILE}" ]] && printf yes || printf no)"
printf '[cache_compressibility_v01] sender_cache_dir=%s exists=%s\n' "${SENDER_CACHE_DIR}" "$([[ -e "${SENDER_CACHE_DIR}" ]] && printf yes || printf no)"
printf '[cache_compressibility_v01] output_dir=%s\n' "${OUTPUT_DIR}"

COMMON_ARGS=(
  -m cpmb.analysis.cache_compressibility
  --dataset hotpotqa
  --split "${SPLIT}"
  --data-file "${DATA_FILE}"
  --sender-cache-dir "${SENDER_CACHE_DIR}"
  --layers "${LAYERS}"
  --cache-types "${CACHE_TYPES}"
  --token-modes "${TOKEN_MODES}"
  --max-samples "${MAX_SAMPLES}"
  --max-tokens-per-sample "${MAX_TOKENS_PER_SAMPLE}"
  --center "${CENTER}"
  --seed "${SEED}"
  --output-dir "${OUTPUT_DIR}"
)

if [[ "${INSPECT_FIRST}" == "1" ]]; then
  "${PYTHON_EXEC}" "${COMMON_ARGS[@]}" --inspect-only
fi

"${PYTHON_EXEC}" "${COMMON_ARGS[@]}"
