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

TRAIN_INPUT_PATH="${1:-${PROJECT_ROOT}/artifacts/data/truncated/qasper/qasper_train_trunc4096.jsonl}"
VALIDATION_INPUT_PATH="${2:-${PROJECT_ROOT}/artifacts/data/truncated/qasper/qasper_validation_trunc4096.jsonl}"
SENDER_MODEL_NAME_OR_PATH="${3:-meta-llama/Llama-3.1-8B-Instruct}"
RECEIVER_MODEL_NAME_OR_PATH="${4:-}"
TRAIN_PACKET_CACHE_DIR="${5:-${PROJECT_ROOT}/artifacts/cache/sender_states/qasper_train}"
if [[ $# -ge 7 ]]; then
  VALIDATION_PACKET_CACHE_DIR="${6}"
  OUTPUT_DIR="${7:-${PROJECT_ROOT}/artifacts/checkpoints/train/cpmb}"
else
  VALIDATION_PACKET_CACHE_DIR="${VALIDATION_PACKET_CACHE_DIR:-${PROJECT_ROOT}/artifacts/cache/sender_states/qasper_validation}"
  OUTPUT_DIR="${6:-${PROJECT_ROOT}/artifacts/checkpoints/train/cpmb}"
fi

if [[ -z "${RECEIVER_MODEL_NAME_OR_PATH}" ]]; then
  printf 'receiver_model_name_or_path is required.\n' >&2
  exit 1
fi

if [[ ("${HF_HUB_OFFLINE}" == "1" || "${TRANSFORMERS_OFFLINE}" == "1") && ! -e "${SENDER_MODEL_NAME_OR_PATH}" ]]; then
  printf '[run_cpmb_train.sh] offline mode is enabled; sender model is not a local path: %s\n' "${SENDER_MODEL_NAME_OR_PATH}" >&2
fi
if [[ ("${HF_HUB_OFFLINE}" == "1" || "${TRANSFORMERS_OFFLINE}" == "1") && ! -e "${RECEIVER_MODEL_NAME_OR_PATH}" ]]; then
  printf '[run_cpmb_train.sh] offline mode is enabled; receiver model is not a local path: %s\n' "${RECEIVER_MODEL_NAME_OR_PATH}" >&2
fi

ARGS=(
  --experiment_name "${EXPERIMENT_NAME:-$(basename "${OUTPUT_DIR}")}"
  --seed "${SEED:-42}"
  --train_input_path "${TRAIN_INPUT_PATH}"
  --validation_input_path "${VALIDATION_INPUT_PATH}"
  --sender_model_name_or_path "${SENDER_MODEL_NAME_OR_PATH}"
  --receiver_model_name_or_path "${RECEIVER_MODEL_NAME_OR_PATH}"
  --train_packet_cache_dir "${TRAIN_PACKET_CACHE_DIR}"
  --validation_packet_cache_dir "${VALIDATION_PACKET_CACHE_DIR}"
  --train_teacher_cache_dir "${TRAIN_TEACHER_CACHE_DIR:-${PROJECT_ROOT}/artifacts/cache/teacher_logits/qasper_train}"
  --validation_teacher_cache_dir "${VALIDATION_TEACHER_CACHE_DIR:-${PROJECT_ROOT}/artifacts/cache/teacher_logits/qasper_validation}"
  --output_dir "${OUTPUT_DIR}"
  --validation_results_dir "${VALIDATION_RESULTS_DIR:-${PROJECT_ROOT}/artifacts/results/validation/$(basename "${OUTPUT_DIR}")}"
  --device "${DEVICE:-auto}"
  --epochs "${EPOCHS:-3}"
  --batch_size "${BATCH_SIZE:-1}"
  --gradient_accumulation_steps "${GRAD_ACCUM_STEPS:-8}"
  --learning_rate "${LEARNING_RATE:-1e-4}"
  --weight_decay "${WEIGHT_DECAY:-0.01}"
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
  --max_eval_new_tokens "${MAX_EVAL_NEW_TOKENS:-64}"
  --checkpoint_every_steps "${CHECKPOINT_EVERY_STEPS:-100}"
  --log_every_steps "${LOG_EVERY_STEPS:-10}"
  --validate_every_steps "${VALIDATE_EVERY_STEPS:-0}"
  --keep_last_n_checkpoints "${KEEP_LAST_N_CHECKPOINTS:-2}"
  --ce_weight "${CE_WEIGHT:-1.0}"
  --kd_weight "${KD_WEIGHT:-0.0}"
  --kd_temperature "${KD_TEMPERATURE:-2.0}"
  --kd_schedule_type "${KD_SCHEDULE_TYPE:-static}"
  --kd_warmup_steps "${KD_WARMUP_STEPS:-0}"
  --kd_invalid_index_policy "${KD_INVALID_INDEX_POLICY:-skip}"
  --budget_weight "${BUDGET_WEIGHT:-0.0}"
  --budget_mode "${BUDGET_MODE:-off}"
  --budget_gate_target "${BUDGET_GATE_TARGET:-0.30}"
  --budget_packet_rms_target "${BUDGET_PACKET_RMS_TARGET:-1.0}"
  --budget_mask_min_slots "${BUDGET_MASK_MIN_SLOTS:-1}"
  --budget_slot_dropout_prob "${BUDGET_SLOT_DROPOUT_PROB:-0.0}"
)

if [[ "${BUDGET_AWARE_TRAINING:-0}" == "1" ]]; then
  ARGS+=(--budget_aware_training)
fi

if [[ -n "${MAX_TRAIN_SAMPLES:-}" ]]; then
  ARGS+=(--max_train_samples "${MAX_TRAIN_SAMPLES}")
fi

if [[ -n "${MAX_VALIDATION_SAMPLES:-}" ]]; then
  ARGS+=(--max_validation_samples "${MAX_VALIDATION_SAMPLES}")
fi

if [[ "${USE_SENDER_CACHE_ONLY:-0}" == "1" ]]; then
  ARGS+=(--use_sender_cache_only)
fi

if [[ -n "${MAX_STEPS:-}" ]]; then
  ARGS+=(--max_steps "${MAX_STEPS}")
fi

if [[ -n "${RESUME_FROM_CHECKPOINT:-}" ]]; then
  ARGS+=(--resume_from_checkpoint "${RESUME_FROM_CHECKPOINT}")
fi

if [[ -n "${KD_LAMBDA_START:-}" ]]; then
  ARGS+=(--kd_lambda_start "${KD_LAMBDA_START}")
fi

if [[ -n "${KD_LAMBDA_END:-}" ]]; then
  ARGS+=(--kd_lambda_end "${KD_LAMBDA_END}")
fi

if [[ "${SAVE_OPTIMIZER_STATE:-0}" == "1" ]]; then
  ARGS+=(--save_optimizer_state)
fi

"${PYTHON_EXEC}" "${PROJECT_ROOT}/cpmb/src/cpmb/train/train_cpmb.py" "${ARGS[@]}"
