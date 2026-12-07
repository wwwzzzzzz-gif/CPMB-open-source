#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/../../.." && pwd)"

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-0}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-0}"

if [[ -n "${PYTHON_BIN:-}" ]]; then
  PYTHON_EXEC="${PYTHON_BIN}"
elif [[ -n "${CONDA_PREFIX:-}" && -x "${CONDA_PREFIX}/bin/python" ]]; then
  PYTHON_EXEC="${CONDA_PREFIX}/bin/python"
elif command -v python >/dev/null 2>&1; then
  PYTHON_EXEC="python"
else
  PYTHON_EXEC="python3"
fi

TEST_INPUT_PATH="${1:-${PROJECT_ROOT}/artifacts/data/truncated/qasper/qasper_test_trunc4096.jsonl}"
SENDER_MODEL_NAME_OR_PATH="${2:-meta-llama/Llama-3.1-8B-Instruct}"
RECEIVER_MODEL_NAME_OR_PATH="${3:-}"
CHECKPOINT_PATH="${4:-}"
TEST_PACKET_CACHE_DIR="${5:-${PROJECT_ROOT}/artifacts/cache/sender_states/qasper_test}"
OUTPUT_PATH="${6:-${PROJECT_ROOT}/artifacts/results/test/cpmb/predictions.jsonl}"
SUMMARY_OUTPUT_PATH="${7:-${PROJECT_ROOT}/artifacts/results/test/cpmb/predictions_summary.json}"

if [[ -z "${RECEIVER_MODEL_NAME_OR_PATH}" ]]; then
  printf 'receiver_model_name_or_path is required.\n' >&2
  exit 1
fi

if [[ ("${HF_HUB_OFFLINE}" == "1" || "${TRANSFORMERS_OFFLINE}" == "1") && ! -e "${SENDER_MODEL_NAME_OR_PATH}" ]]; then
  printf '[run_cpmb_eval.sh] offline mode is enabled; sender model is not a local path: %s\n' "${SENDER_MODEL_NAME_OR_PATH}" >&2
fi
if [[ ("${HF_HUB_OFFLINE}" == "1" || "${TRANSFORMERS_OFFLINE}" == "1") && ! -e "${RECEIVER_MODEL_NAME_OR_PATH}" ]]; then
  printf '[run_cpmb_eval.sh] offline mode is enabled; receiver model is not a local path: %s\n' "${RECEIVER_MODEL_NAME_OR_PATH}" >&2
fi

ARGS=(
  --experiment_name "${EXPERIMENT_NAME:-cpmb}"
  --seed "${SEED:-42}"
  --test_input_path "${TEST_INPUT_PATH}"
  --sender_model_name_or_path "${SENDER_MODEL_NAME_OR_PATH}"
  --receiver_model_name_or_path "${RECEIVER_MODEL_NAME_OR_PATH}"
  --test_packet_cache_dir "${TEST_PACKET_CACHE_DIR}"
  --test_teacher_cache_dir "${TEST_TEACHER_CACHE_DIR:-${PROJECT_ROOT}/artifacts/cache/teacher_logits/qasper_test}"
  --output_path "${OUTPUT_PATH}"
  --summary_output_path "${SUMMARY_OUTPUT_PATH}"
  --device "${DEVICE:-auto}"
  --sender_path "${SENDER_PATH:-simplified}"
  --reader_path "${READER_PATH:-legacy}"
  --sender_layer_indices "${SENDER_LAYER_INDICES:-18,22,26,30}"
  --receiver_inject_layer_indices "${RECEIVER_INJECT_LAYER_INDICES:-8,12,16,20}"
  --packet_length "${PACKET_LENGTH:-32}"
  --packet_proj_dim "${PACKET_PROJ_DIM:-1024}"
  --t_sel "${T_SEL:-192}"
  --t_cand "${T_CAND:-288}"
  --candidate_pool_mode "${CANDIDATE_POOL_MODE:-manual}"
  --candidate_pool_start_ratio "${CANDIDATE_POOL_START_RATIO:-0.35}"
  --candidate_pool_end_ratio "${CANDIDATE_POOL_END_RATIO:-0.80}"
  --selection_window_size "${SELECTION_WINDOW_SIZE:-${W:-256}}"
  --selection_per_window_quota "${SELECTION_PER_WINDOW_QUOTA:-${K_B:-1}}"
  --redundancy_radius "${REDUNDANCY_RADIUS:-${R:-6}}"
  --tau_red "${TAU_RED:-0.90}"
  --lambda_v "${LAMBDA_V:-0.55}"
  --lambda_q "${LAMBDA_Q:-0.30}"
  --lambda_r "${LAMBDA_R:-0.15}"
  --eta_v "${ETA_V:-0.45}"
  --eta_k "${ETA_K:-0.20}"
  --eta_d "${ETA_D:-0.35}"
  --sender_projection_rank "${SENDER_PROJECTION_RANK:-${R_F:-64}}"
  --packet_pooling_mode "${PACKET_POOLING_MODE:-simple}"
  --sender_ablation_mode "${SENDER_ABLATION_MODE:-full}"
  --sender_ablation_seed "${SENDER_ABLATION_SEED:-${SEED:-42}}"
  --receiver_projection_rank "${RECEIVER_PROJECTION_RANK:-64}"
  --receiver_use_token_gate "${RECEIVER_USE_TOKEN_GATE:-1}"
  --receiver_ablation_mode "${RECEIVER_ABLATION_MODE:-full}"
  --receiver_gate_mode "${RECEIVER_GATE_MODE:-learned}"
  --receiver_kv_mapping "${RECEIVER_KV_MAPPING:-separate}"
  --receiver_adapter_sharing "${RECEIVER_ADAPTER_SHARING:-per_layer}"
  --max_sender_input_length "${MAX_SENDER_INPUT_LENGTH:-4096}"
  --max_receiver_input_length "${MAX_RECEIVER_INPUT_LENGTH:-4096}"
  --max_new_tokens "${MAX_NEW_TOKENS:-64}"
  --kd_weight "${KD_WEIGHT:-0.0}"
  --kd_schedule_type "${KD_SCHEDULE_TYPE:-static}"
  --kd_warmup_steps "${KD_WARMUP_STEPS:-0}"
  --kd_invalid_index_policy "${KD_INVALID_INDEX_POLICY:-skip}"
  --budget_weight "${BUDGET_WEIGHT:-0.0}"
  --budget_mode "${BUDGET_MODE:-off}"
  --budget_gate_target "${BUDGET_GATE_TARGET:-0.30}"
  --budget_packet_rms_target "${BUDGET_PACKET_RMS_TARGET:-1.0}"
  --packet_perturbation_mode "${PACKET_PERTURBATION_MODE:-normal}"
  --shuffle_seed "${SHUFFLE_SEED:-42}"
  --random_packet_std "${RANDOM_PACKET_STD:-1.0}"
  --random_packet_mode "${RANDOM_PACKET_MODE:-match_rms}"
  --mismatch_offset "${MISMATCH_OFFSET:-1}"
  --communication_budget_mode "${COMMUNICATION_BUDGET_MODE:-none}"
  --budget_mask_mode "${BUDGET_MASK_MODE:-none}"
  --budget_bytes_per_element "${BUDGET_BYTES_PER_ELEMENT:-2}"
  --full_kv_num_layers "${FULL_KV_NUM_LAYERS:-32}"
  --full_kv_num_kv_heads "${FULL_KV_NUM_KV_HEADS:-8}"
  --full_kv_head_dim "${FULL_KV_HEAD_DIM:-128}"
  --is_eval_only "${IS_EVAL_ONLY:-1}"
  --is_retrain "${IS_RETRAIN:-0}"
)

if [[ -n "${ABLATION_NAME:-}" ]]; then
  ARGS+=(--ablation_name "${ABLATION_NAME}")
fi

if [[ -n "${DATASET:-}" ]]; then
  ARGS+=(--dataset_name "${DATASET}")
fi

if [[ -n "${SPLIT:-}" ]]; then
  ARGS+=(--split "${SPLIT}")
fi

if [[ -n "${CHECKPOINT_PATH}" ]]; then
  ARGS+=(--checkpoint_path "${CHECKPOINT_PATH}")
fi

if [[ -n "${MAX_SAMPLES:-}" && "${MAX_SAMPLES}" != "all" ]]; then
  ARGS+=(--max_samples "${MAX_SAMPLES}")
fi

if [[ -n "${EVAL_PACKET_SLOTS:-}" ]]; then
  ARGS+=(--eval_packet_slots "${EVAL_PACKET_SLOTS}")
fi

if [[ -n "${EVAL_PACKET_DIM:-}" ]]; then
  ARGS+=(--eval_packet_dim "${EVAL_PACKET_DIM}")
fi

if [[ -n "${TEXT_BASELINE_SCORE:-}" ]]; then
  ARGS+=(--text_baseline_score "${TEXT_BASELINE_SCORE}")
fi

if [[ -n "${FULL_BUDGET_SCORE:-}" ]]; then
  ARGS+=(--full_budget_score "${FULL_BUDGET_SCORE}")
fi

if [[ -n "${NO_COMM_SCORE:-}" ]]; then
  ARGS+=(--no_comm_score "${NO_COMM_SCORE}")
fi

if [[ -n "${KD_LAMBDA_START:-}" ]]; then
  ARGS+=(--kd_lambda_start "${KD_LAMBDA_START}")
fi

if [[ -n "${KD_LAMBDA_END:-}" ]]; then
  ARGS+=(--kd_lambda_end "${KD_LAMBDA_END}")
fi

if [[ "${USE_SENDER_CACHE_ONLY:-0}" == "1" ]]; then
  ARGS+=(--use_sender_cache_only)
fi

"${PYTHON_EXEC}" "${PROJECT_ROOT}/cpmb/src/cpmb/eval/eval_cpmb.py" "${ARGS[@]}"
