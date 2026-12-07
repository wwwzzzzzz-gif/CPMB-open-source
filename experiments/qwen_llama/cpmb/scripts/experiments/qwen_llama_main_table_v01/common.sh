#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/../../../.." && pwd)"
CONFIG_PATH="${CONFIG_PATH:-${PROJECT_ROOT}/cpmb/configs/main_table/qwen_llama_v01.json}"
export PYTHONPATH="${PROJECT_ROOT}/cpmb/src${PYTHONPATH:+:${PYTHONPATH}}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"

PYTHON_EXEC="${PYTHON_BIN:-${CONDA_PREFIX:-}/bin/python}"
if [[ ! -x "${PYTHON_EXEC}" ]]; then PYTHON_EXEC="python"; fi

SENDER_MODEL="${SENDER_MODEL_PATH:-/root/autodl-tmp/models/Qwen2.5-7B-Instruct}"
RECEIVER_MODEL="${RECEIVER_MODEL_PATH:-/root/autodl-tmp/models/Llama-3.1-8B-Instruct}"
[[ "$(basename "${SENDER_MODEL}")" == "Qwen2.5-7B-Instruct" ]] || { printf "Sender must be Qwen2.5-7B-Instruct: %s\n" "${SENDER_MODEL}" >&2; exit 2; }
[[ "$(basename "${RECEIVER_MODEL}")" == "Llama-3.1-8B-Instruct" ]] || { printf "Receiver must be Llama-3.1-8B-Instruct: %s\n" "${RECEIVER_MODEL}" >&2; exit 2; }
SENDER_LAYERS="${SENDER_LAYER_INDICES:-12,16,20,24}"
RECEIVER_LAYERS="${RECEIVER_INJECT_LAYER_INDICES:-10,18,26}"
PACKET_DIM="${PACKET_PROJ_DIM:-256}"
SEED="${SEED:-42}"

json_value() {
  "${PYTHON_EXEC}" -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d["datasets"][sys.argv[2]][sys.argv[3]])' "${CONFIG_PATH}" "$1" "$2"
}

dataset_path() { local value; value="$(json_value "$1" "$2")"; if [[ "${value}" = /* ]]; then printf "%s\n" "${value}"; else printf "%s\n" "${PROJECT_ROOT}/${value}"; fi; }
dataset_task() { json_value "$1" task; }
dataset_config() { json_value "$1" config; }

require_file() { [[ "${DRY_RUN:-0}" == "1" || -f "$1" ]] || { printf "missing file: %s\n" "$1" >&2; exit 2; }; }
require_dir() { [[ "${DRY_RUN:-0}" == "1" || -d "$1" ]] || { printf "missing directory: %s\n" "$1" >&2; exit 2; }; }

run() {
  if [[ "${DRY_RUN:-0}" == "1" ]]; then
    printf '[dry-run]'; printf ' %q' "$@"; printf '\n'
  else
    "$@"
  fi
}

audit_setup() {
  run "${PYTHON_EXEC}" "${SCRIPT_DIR}/audit_setup.py" --config "${CONFIG_PATH}"
}
