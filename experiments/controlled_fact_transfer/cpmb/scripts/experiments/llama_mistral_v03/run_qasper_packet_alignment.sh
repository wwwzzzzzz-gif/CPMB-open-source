#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common.sh"

DEFAULT_VALIDATION_16K="${PROJECT_ROOT}/artifacts/data/truncated/qasper/qasper_validation_trunc16384.jsonl"
DEFAULT_VALIDATION_4K="${PROJECT_ROOT}/artifacts/data/truncated/qasper/qasper_validation_trunc4096.jsonl"
if [[ -f "${DEFAULT_VALIDATION_16K}" ]]; then
  DEFAULT_DATA_PATH="${DEFAULT_VALIDATION_16K}"
else
  DEFAULT_DATA_PATH="${DEFAULT_VALIDATION_4K}"
fi

DATA_PATH="${DATA_PATH:-${DEFAULT_DATA_PATH}}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-}"
SENDER_MODEL="${SENDER_MODEL:-${DEFAULT_SENDER_MODEL:-meta-llama/Llama-3.1-8B-Instruct}}"
RECEIVER_MODEL="${RECEIVER_MODEL:-${DEFAULT_RECEIVER_MODEL:-mistralai/Mistral-7B-Instruct-v0.3}}"
MAX_SAMPLES="${MAX_SAMPLES:-64}"
SAMPLE_MODE="${SAMPLE_MODE:-first}"
SHUFFLE_SAMPLES="${SHUFFLE_SAMPLES:-0}"
SAMPLE_SEED="${SAMPLE_SEED:-42}"
POOLING_MODE="${POOLING_MODE:-mean}"
INCLUDE_RECEIVER_CPMB_HIDDEN="${INCLUDE_RECEIVER_CPMB_HIDDEN:-1}"
SAVE_DEBUG_PROMPTS="${SAVE_DEBUG_PROMPTS:-0}"
DEBUG_SAMPLES="${DEBUG_SAMPLES:-2}"
OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT_ROOT}/artifacts/analysis/packet_alignment/qasper_llama_mistral_v03}"
PACKET_CACHE_DIR="${PACKET_CACHE_DIR:-}"
USE_SENDER_CACHE_ONLY="${USE_SENDER_CACHE_ONLY:-0}"
DTYPE="${DTYPE:-bf16}"
DEVICE="${DEVICE:-auto}"
SEED="${SEED:-${LLAMA_MISTRAL_V03_SEED}}"
SENDER_LAYERS="${SENDER_LAYERS:-${LLAMA_MISTRAL_V03_SENDER_LAYERS}}"
RECEIVER_LAYERS="${RECEIVER_LAYERS:-12,16,20,24}"
RECEIVER_INJECT_LAYER_INDICES="${RECEIVER_INJECT_LAYER_INDICES:-${LLAMA_MISTRAL_V03_RECEIVER_LAYERS}}"
MAX_CONTEXT_TOKENS="${MAX_CONTEXT_TOKENS:-${LLAMA_MISTRAL_V03_STUDENT_BUDGET}}"
MAX_TEXT_COMM_TOKENS="${MAX_TEXT_COMM_TOKENS:-${LLAMA_MISTRAL_V03_TEXT_BASELINE_BUDGET}}"
MAX_RECEIVER_INPUT_LENGTH="${MAX_RECEIVER_INPUT_LENGTH:-${LLAMA_MISTRAL_V03_RECEIVER_MAX_INPUT_LENGTH}}"

if [[ -z "${CHECKPOINT_PATH}" && "${DRY_RUN:-0}" != "1" ]]; then
  printf 'CHECKPOINT_PATH is required.\n' >&2
  exit 1
fi

export PYTHONPATH="${PROJECT_ROOT}/cpmb/src:${PYTHONPATH:-}"

cmd=(
  python -m cpmb.analysis.analyze_packet_alignment
  --data_path "${DATA_PATH}"
  --checkpoint_path "${CHECKPOINT_PATH:-/tmp/cpmb_checkpoint_required.pt}"
  --sender_model_path "${SENDER_MODEL}"
  --receiver_model_path "${RECEIVER_MODEL}"
  --output_dir "${OUTPUT_DIR}"
  --max_samples "${MAX_SAMPLES}"
  --sample_mode "${SAMPLE_MODE}"
  --sample_seed "${SAMPLE_SEED}"
  --pooling_mode "${POOLING_MODE}"
  --batch_size "${BATCH_SIZE:-1}"
  --max_context_tokens "${MAX_CONTEXT_TOKENS}"
  --max_text_comm_tokens "${MAX_TEXT_COMM_TOKENS}"
  --max_receiver_input_length "${MAX_RECEIVER_INPUT_LENGTH}"
  --sender_layers "${SENDER_LAYERS}"
  --receiver_layers "${RECEIVER_LAYERS}"
  --receiver_inject_layer_indices "${RECEIVER_INJECT_LAYER_INDICES}"
  --sender_path "${LLAMA_MISTRAL_V03_SENDER_PATH}"
  --reader_path "${LLAMA_MISTRAL_V03_READER_PATH}"
  --packet_length "${LLAMA_MISTRAL_V03_PACKET_LENGTH}"
  --packet_proj_dim "${LLAMA_MISTRAL_V03_PACKET_PROJ_DIM}"
  --t_sel "${LLAMA_MISTRAL_V03_T_SEL}"
  --t_cand "${LLAMA_MISTRAL_V03_T_CAND}"
  --candidate_pool_mode "${LLAMA_MISTRAL_V03_CANDIDATE_POOL_MODE}"
  --candidate_pool_start_ratio "${LLAMA_MISTRAL_V03_CANDIDATE_POOL_START_RATIO}"
  --candidate_pool_end_ratio "${LLAMA_MISTRAL_V03_CANDIDATE_POOL_END_RATIO}"
  --selection_window_size "${LLAMA_MISTRAL_V03_WINDOW_SIZE}"
  --selection_per_window_quota "${LLAMA_MISTRAL_V03_PER_WINDOW_QUOTA}"
  --redundancy_radius "${LLAMA_MISTRAL_V03_REDUNDANCY_RADIUS}"
  --tau_red "${LLAMA_MISTRAL_V03_TAU_RED}"
  --lambda_v "${LLAMA_MISTRAL_V03_LAMBDA_V}"
  --lambda_q "${LLAMA_MISTRAL_V03_LAMBDA_Q}"
  --lambda_r "${LLAMA_MISTRAL_V03_LAMBDA_R}"
  --eta_v "${LLAMA_MISTRAL_V03_ETA_V}"
  --eta_k "${LLAMA_MISTRAL_V03_ETA_K}"
  --eta_d "${LLAMA_MISTRAL_V03_ETA_D}"
  --sender_projection_rank "${LLAMA_MISTRAL_V03_SENDER_PROJECTION_RANK}"
  --packet_pooling_mode "${LLAMA_MISTRAL_V03_PACKET_POOLING_MODE}"
  --receiver_projection_rank "${LLAMA_MISTRAL_V03_RECEIVER_PROJECTION_RANK}"
  --receiver_use_token_gate "${LLAMA_MISTRAL_V03_RECEIVER_USE_TOKEN_GATE}"
  --dtype "${DTYPE}"
  --device "${DEVICE}"
  --seed "${SEED}"
  --save_representations
  --plot
)

if [[ -n "${PACKET_CACHE_DIR}" ]]; then
  cmd+=(--packet_cache_dir "${PACKET_CACHE_DIR}")
fi
if [[ "${USE_SENDER_CACHE_ONLY}" == "1" ]]; then
  cmd+=(--use_sender_cache_only)
fi
if [[ "${SHUFFLE_SAMPLES}" == "1" ]]; then
  cmd+=(--shuffle_samples)
fi
if [[ "${INCLUDE_RECEIVER_CPMB_HIDDEN}" == "1" ]]; then
  cmd+=(--include_receiver_cpmb_hidden)
else
  cmd+=(--no_receiver_cpmb_hidden)
fi
if [[ "${SAVE_DEBUG_PROMPTS}" == "1" ]]; then
  cmd+=(--save_debug_prompts --debug_samples "${DEBUG_SAMPLES}")
fi

log_lm_v03 "run_qasper_packet_alignment output=${OUTPUT_DIR} max_samples=${MAX_SAMPLES} sample_mode=${SAMPLE_MODE} shuffle_samples=${SHUFFLE_SAMPLES} sample_seed=${SAMPLE_SEED} pooling_mode=${POOLING_MODE} include_receiver_cpmb_hidden=${INCLUDE_RECEIVER_CPMB_HIDDEN}"
run_or_echo "${cmd[@]}"
