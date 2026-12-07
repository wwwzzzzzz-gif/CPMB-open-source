#!/usr/bin/env bash

set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/common.sh"

DATASET="${1:-}"
METHOD="${2:-}"
STAGE="${3:-eval}"
if [[ -z "${DATASET}" || -z "${METHOD}" ]]; then
  printf 'usage: %s DATASET METHOD [audit|cache|train|eval]\n' "$0" >&2
  exit 2
fi
if [[ "${STAGE}" == "audit" ]]; then audit_setup; exit 0; fi

TASK="$(dataset_task "${DATASET}")"
DATA_CONFIG="$(dataset_config "${DATASET}")"
TRAIN_PATH="$(dataset_path "${DATASET}" train)"
VALID_PATH="$(dataset_path "${DATASET}" validation)"
EVAL_PATH="$(dataset_path "${DATASET}" eval)"
RUN_ROOT="${PROJECT_ROOT}/outputs/main_table/qwen_llama_v01/${DATASET}"
CKPT_ROOT="${PROJECT_ROOT}/artifacts/checkpoints/main_table/qwen_llama_v01/${DATASET}"
CACHE_ROOT="${PROJECT_ROOT}/artifacts/cache/main_table/qwen_llama_v01/${DATASET}"
MAX_SAMPLES_ARGS=()
if [[ -n "${MAX_SAMPLES:-}" ]]; then MAX_SAMPLES_ARGS=(--max_samples "${MAX_SAMPLES}"); fi
MAX_TRAIN_SAMPLES_ARGS=()
if [[ -n "${MAX_TRAIN_SAMPLES:-}" ]]; then
  MAX_TRAIN_SAMPLES_ARGS=(--max_train_samples "${MAX_TRAIN_SAMPLES}")
fi
CACHE_MAX_SAMPLES_ARGS=()
if [[ -n "${MAX_TRAIN_SAMPLES:-}" ]]; then
  CACHE_MAX_SAMPLES_ARGS=(--max_samples "${MAX_TRAIN_SAMPLES}")
fi
CACHE_OVERWRITE_ARGS=()
if [[ "${CACHE_OVERWRITE:-0}" == "1" ]]; then CACHE_OVERWRITE_ARGS=(--overwrite); fi
RESUME_ARGS=()
if [[ -n "${RESUME_FROM_CHECKPOINT:-}" ]]; then
  RESUME_ARGS=(--resume_from_checkpoint "${RESUME_FROM_CHECKPOINT}")
fi

if [[ "${DRY_RUN:-0}" != "1" ]]; then
  require_dir "${SENDER_MODEL}"; require_dir "${RECEIVER_MODEL}"
fi

if [[ "${TASK}" == "mcqa" ]]; then
  case "${DATASET}" in
    openbookqa) DEFAULT_C2C_KD_WEIGHT="0.2" ;;
    arc_c) DEFAULT_C2C_KD_WEIGHT="0.5" ;;
    mmlu_redux) DEFAULT_C2C_KD_WEIGHT="0.2" ;;
    *) printf 'unsupported MCQA dataset: %s\n' "${DATASET}" >&2; exit 2 ;;
  esac
  C2C_KD_WEIGHT="${KD_WEIGHT:-${DEFAULT_C2C_KD_WEIGHT}}"
  if [[ "${METHOD}" != "c2c" ]]; then
    printf '%s %s is already completed; unified runner only fills its C2C cell.\n' "${DATASET}" "${METHOD}" >&2
    exit 2
  fi
  PACKET_LENGTH="${PACKET_LENGTH:-64}"
  C2C_DIR="${CKPT_ROOT}/c2c"
  if [[ "${STAGE}" == "train" ]]; then
    require_file "${TRAIN_PATH}"; require_file "${VALID_PATH}"
    run "${PYTHON_EXEC}" -m cpmb.train.train_c2c_openbookqa \
      --train_input_path "${TRAIN_PATH}" --validation_input_path "${VALID_PATH}" \
      --dataset "${DATASET}" --config "${DATA_CONFIG}" --scoring_mode option_logprob \
      --sender_model_name_or_path "${SENDER_MODEL}" --receiver_model_name_or_path "${RECEIVER_MODEL}" \
      --output_dir "${C2C_DIR}" --sender_layer_indices "${SENDER_LAYERS}" \
      --receiver_layer_indices "${RECEIVER_LAYERS}" --sender_sees_receiver_text 1 \
      --seed "${SEED}" \
      --fuser project_fuse_gate --fuser_rank "${C2C_FUSER_RANK:-64}" \
      --c2c_comm_ratio_to_cpmb 1.0 --cpmb_slots "${PACKET_LENGTH}" --cpmb_latent_dim "${PACKET_DIM}" \
      --c2c_token_selection_strategy "${C2C_TOKEN_SELECTION_STRATEGY:-uniform_stride}" \
      --max_seq_len "${MAX_INPUT_LENGTH:-1024}" --epochs "${EPOCHS:-1}" \
      --batch_size "${BATCH_SIZE:-1}" --gradient_accumulation_steps "${GRAD_ACCUM_STEPS:-4}" \
      --learning_rate "${LEARNING_RATE:-1e-4}" \
      --teacher_mode "${TEACHER_MODE:-receiver_text_option_kd}" \
      --teacher_temperature "${TEACHER_TEMPERATURE:-1.0}" \
      --ce_weight "${CE_WEIGHT:-1.0}" --kd_weight "${C2C_KD_WEIGHT}" --bf16 1
  elif [[ "${STAGE}" == "eval" ]]; then
    require_file "${EVAL_PATH}"; require_file "${C2C_DIR}/checkpoint_final.pt"
    run "${PYTHON_EXEC}" -m cpmb.eval.eval_c2c_openbookqa \
      --input_path "${EVAL_PATH}" --split test --dataset "${DATASET}" --config "${DATA_CONFIG}" \
      --sender_model_name_or_path "${SENDER_MODEL}" --receiver_model_name_or_path "${RECEIVER_MODEL}" \
      --checkpoint_path "${C2C_DIR}/checkpoint_final.pt" \
      --output_path "${RUN_ROOT}/c2c/predictions.jsonl" \
      --summary_output_path "${RUN_ROOT}/c2c/summary.json" \
      --sender_layer_indices "${SENDER_LAYERS}" --receiver_layer_indices "${RECEIVER_LAYERS}" \
      --sender_sees_receiver_text 1 --cpmb_slots "${PACKET_LENGTH}" --cpmb_latent_dim "${PACKET_DIM}" \
      --max_seq_len "${MAX_INPUT_LENGTH:-1024}" --scoring_mode option_logprob "${MAX_SAMPLES_ARGS[@]}"
  else
    printf 'MCQA C2C supports cache, train, or eval, got %s\n' "${STAGE}" >&2; exit 2
  fi
  exit 0
fi

PACKET_LENGTH="${PACKET_LENGTH:-32}"
MAX_CONTEXT_LENGTH="${MAX_CONTEXT_LENGTH:-8192}"
MAX_RECEIVER_LENGTH="${MAX_RECEIVER_LENGTH:-4096}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-32}"

if [[ "${METHOD}" == "no_comm" || "${METHOD}" == "text_comm" ]]; then
  [[ "${STAGE}" == "eval" ]] || { printf '%s has no training stage\n' "${METHOD}" >&2; exit 2; }
  require_file "${EVAL_PATH}"
  run "${PYTHON_EXEC}" -m cpmb.eval.eval_longqa_transfer \
    --mode "${METHOD}" --input_path "${EVAL_PATH}" --output_dir "${RUN_ROOT}/${METHOD}" \
    --sender_model_name_or_path "${SENDER_MODEL}" --receiver_model_name_or_path "${RECEIVER_MODEL}" \
    --max_input_length "${MAX_CONTEXT_LENGTH}" --max_sender_input_length "${MAX_CONTEXT_LENGTH}" \
    --max_receiver_input_length "${MAX_RECEIVER_LENGTH}" --max_new_tokens "${MAX_NEW_TOKENS}" \
    "${MAX_SAMPLES_ARGS[@]}"
elif [[ "${METHOD}" == "cpmb" ]]; then
  CPMB_DIR="${CKPT_ROOT}/cpmb"
  if [[ "${STAGE}" == "cache" ]]; then
    require_file "${TRAIN_PATH}"
    run "${PYTHON_EXEC}" -m cpmb.data.packet_cache --input_path "${TRAIN_PATH}" \
      --sender_model_name_or_path "${SENDER_MODEL}" --output_dir "${CACHE_ROOT}/cpmb_train" \
      --sender_layer_indices "${SENDER_LAYERS}" --max_sender_input_length "${MAX_CONTEXT_LENGTH}" \
      "${CACHE_MAX_SAMPLES_ARGS[@]}" "${CACHE_OVERWRITE_ARGS[@]}"
  elif [[ "${STAGE}" == "train" ]]; then
    require_file "${TRAIN_PATH}"; require_file "${VALID_PATH}"; require_dir "${CACHE_ROOT}/cpmb_train"
    run "${PYTHON_EXEC}" -m cpmb.train.train_cpmb \
      --experiment_name "${DATASET}_cpmb" --train_input_path "${TRAIN_PATH}" --validation_input_path "${VALID_PATH}" \
      --sender_model_name_or_path "${SENDER_MODEL}" --receiver_model_name_or_path "${RECEIVER_MODEL}" \
      --train_packet_cache_dir "${CACHE_ROOT}/cpmb_train" --use_sender_cache_only \
      --output_dir "${CPMB_DIR}" --sender_path final_v2 --reader_path final_v2 \
      --seed "${SEED}" \
      --sender_layer_indices "${SENDER_LAYERS}" --receiver_inject_layer_indices "${RECEIVER_LAYERS}" \
      --packet_length "${PACKET_LENGTH}" --packet_proj_dim "${PACKET_DIM}" \
      --sender_projection_rank "${SENDER_PROJECTION_RANK:-64}" --packet_pooling_mode low_rank_v1 \
      --receiver_projection_rank "${RECEIVER_PROJECTION_RANK:-64}" \
      --receiver_use_token_gate 1 --max_sender_input_length "${MAX_CONTEXT_LENGTH}" \
      --max_receiver_input_length "${MAX_RECEIVER_LENGTH}" --epochs "${EPOCHS:-1}" \
      --batch_size "${BATCH_SIZE:-1}" --gradient_accumulation_steps "${GRAD_ACCUM_STEPS:-8}" \
      --learning_rate "${LEARNING_RATE:-1e-4}" --ce_weight "${CE_WEIGHT:-1.0}" \
      --kd_weight "${KD_WEIGHT:-0.0}" --validate_every_steps "${VALIDATE_EVERY_STEPS:-0}" \
      --checkpoint_every_steps "${CHECKPOINT_EVERY_STEPS:-500}" \
      "${MAX_TRAIN_SAMPLES_ARGS[@]}" "${RESUME_ARGS[@]}"
  elif [[ "${STAGE}" == "eval" ]]; then
    require_file "${EVAL_PATH}"; require_file "${CPMB_DIR}/checkpoint_final.pt"
    run "${PYTHON_EXEC}" -m cpmb.eval.eval_longqa_transfer \
      --mode cpmb --input_path "${EVAL_PATH}" --output_dir "${RUN_ROOT}/cpmb" \
      --sender_model_name_or_path "${SENDER_MODEL}" --receiver_model_name_or_path "${RECEIVER_MODEL}" \
      --checkpoint_path "${CPMB_DIR}/checkpoint_final.pt" --sender_path final_v2 --reader_path final_v2 \
      --seed "${SEED}" \
      --sender_layer_indices "${SENDER_LAYERS}" --receiver_inject_layer_indices "${RECEIVER_LAYERS}" \
      --packet_length "${PACKET_LENGTH}" --packet_proj_dim "${PACKET_DIM}" \
      --sender_projection_rank "${SENDER_PROJECTION_RANK:-64}" --packet_pooling_mode low_rank_v1 \
      --receiver_projection_rank "${RECEIVER_PROJECTION_RANK:-64}" \
      --receiver_use_token_gate 1 --max_sender_input_length "${MAX_CONTEXT_LENGTH}" \
      --max_receiver_input_length "${MAX_RECEIVER_LENGTH}" --max_new_tokens "${MAX_NEW_TOKENS}" \
      "${MAX_SAMPLES_ARGS[@]}"
  else printf 'CPMB supports cache, train, eval\n' >&2; exit 2; fi
elif [[ "${METHOD}" == "c2c" ]]; then
  C2C_DIR="${CKPT_ROOT}/c2c"
  export C2C_SENDER_KV_CACHE_DIR="${CACHE_ROOT}/c2c_train"
  C2C_VALIDATION_CACHE_DIR="${CACHE_ROOT}/c2c_validation_200"
  if [[ "${STAGE}" == "cache" ]]; then
    require_file "${TRAIN_PATH}"
    run "${PYTHON_EXEC}" -m cpmb.train.build_c2c_question_kv_cache \
      --input_path "${TRAIN_PATH}" --split train --sender_model_name_or_path "${SENDER_MODEL}" \
      --output_cache_dir "${C2C_SENDER_KV_CACHE_DIR}" --sender_layer_indices "${SENDER_LAYERS}" \
      --max_context_tokens "${MAX_CONTEXT_LENGTH}" --max_sender_input_length "${MAX_CONTEXT_LENGTH}" --dtype bf16
    require_file "${VALID_PATH}"
    run "${PYTHON_EXEC}" -m cpmb.train.build_c2c_question_kv_cache \
      --input_path "${VALID_PATH}" --split validation --sender_model_name_or_path "${SENDER_MODEL}" \
      --output_cache_dir "${C2C_VALIDATION_CACHE_DIR}" --sender_layer_indices "${SENDER_LAYERS}" \
      --max_context_tokens "${MAX_CONTEXT_LENGTH}" --max_sender_input_length "${MAX_CONTEXT_LENGTH}" \
      --max_samples "${MAX_VALIDATION_SAMPLES:-200}" --dtype bf16
  elif [[ "${STAGE}" == "train" ]]; then
    require_file "${TRAIN_PATH}"; require_file "${VALID_PATH}"; require_dir "${C2C_SENDER_KV_CACHE_DIR}"; require_dir "${C2C_VALIDATION_CACHE_DIR}"
    run "${PYTHON_EXEC}" -m cpmb.train.train_c2c_qasper \
      --train_input_path "${TRAIN_PATH}" --validation_input_path "${VALID_PATH}" \
      --sender_model_name_or_path "${SENDER_MODEL}" --receiver_model_name_or_path "${RECEIVER_MODEL}" \
      --sender_kv_cache_dir "${C2C_SENDER_KV_CACHE_DIR}" --sender_kv_cache_split train \
      --validation_sender_kv_cache_dir "${C2C_VALIDATION_CACHE_DIR}" \
      --output_dir "${C2C_DIR}" --sender_layer_indices "${SENDER_LAYERS}" \
      --receiver_layer_indices "${RECEIVER_LAYERS}" --receiver_context_mode question_only \
      --fuser_rank 64 --c2c_comm_ratio_to_cpmb 1.0 --cpmb_slots "${PACKET_LENGTH}" \
      --cpmb_latent_dim "${PACKET_DIM}" --max_sender_input_length "${MAX_CONTEXT_LENGTH}" \
      --max_receiver_input_length "${MAX_RECEIVER_LENGTH}" --epochs "${EPOCHS:-1}" \
      --batch_size 1 --gradient_accumulation_steps "${GRAD_ACCUM_STEPS:-8}" \
      --learning_rate "${LEARNING_RATE:-1e-4}" --normalize_kv "${C2C_NORMALIZE_KV:-1}" \
      --max_validation_samples "${MAX_VALIDATION_SAMPLES:-200}" --bf16 1
  elif [[ "${STAGE}" == "eval" ]]; then
    require_file "${EVAL_PATH}"; require_file "${C2C_DIR}/checkpoint_final.pt"
    run "${PYTHON_EXEC}" -m cpmb.eval.eval_c2c_qasper \
      --input_path "${EVAL_PATH}" --split test --dataset "${DATASET}" \
      --sender_model_name_or_path "${SENDER_MODEL}" --receiver_model_name_or_path "${RECEIVER_MODEL}" \
      --checkpoint_path "${C2C_DIR}/checkpoint_final.pt" \
      --output_path "${RUN_ROOT}/c2c/predictions.jsonl" \
      --summary_output_path "${RUN_ROOT}/c2c/summary.json" \
      --sender_layer_indices "${SENDER_LAYERS}" --receiver_layer_indices "${RECEIVER_LAYERS}" \
      --receiver_context_mode question_only --cpmb_slots "${PACKET_LENGTH}" --cpmb_latent_dim "${PACKET_DIM}" \
      --max_context_tokens "${MAX_CONTEXT_LENGTH}" --max_sender_input_length "${MAX_CONTEXT_LENGTH}" \
      --max_receiver_input_length "${MAX_RECEIVER_LENGTH}" --max_new_tokens "${MAX_NEW_TOKENS}" \
      "${MAX_SAMPLES_ARGS[@]}"
    run "${PYTHON_EXEC}" "${SCRIPT_DIR}/rescore_with_dataset.py" \
      --dataset_path "${EVAL_PATH}" --predictions_path "${RUN_ROOT}/c2c/predictions.jsonl" \
      --output_path "${RUN_ROOT}/c2c/predictions.scored.jsonl" \
      --summary_path "${RUN_ROOT}/c2c/summary.json" --dataset "${DATASET}" --method c2c
  else printf 'C2C supports cache, train, or eval\n' >&2; exit 2; fi
else
  printf 'unknown method: %s\n' "${METHOD}" >&2; exit 2
fi
