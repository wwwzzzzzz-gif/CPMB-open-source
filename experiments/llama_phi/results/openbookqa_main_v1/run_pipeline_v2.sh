#!/usr/bin/env bash
set -Eeuo pipefail
cd /root/autodl-tmp/CPMB_phi
root="$PWD"
export PYTHONPATH="$root/cpmb/src" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
py="$root/venv/bin/python"
llama=/root/autodl-tmp/models/Llama-3.1-8B-Instruct
phi=/root/autodl-tmp/models/Phi-3.5-mini-instruct
dat="$root/main_table_data.DrRMFGnG"
out="$root/results/openbookqa_main_v1"
trap 'echo "failed:$?" > "$out/status"' ERR
base=(--device cuda --seed 42 --sender_model_name_or_path "$llama" --receiver_model_name_or_path "$phi"
 --sender_path final_v2 --reader_path final_v2 --sender_layer_indices 12,16,20,24
 --receiver_inject_layer_indices 10,18,26 --packet_length 32 --packet_proj_dim 256 --t_sel 64 --t_cand 96
 --candidate_pool_mode auto_band --selection_window_size 128 --selection_per_window_quota 1
 --sender_projection_rank 64 --receiver_projection_rank 64 --receiver_use_token_gate 1 --packet_pooling_mode low_rank_v1
 --max_sender_input_length 1024)
run_mode() {
 local stage="$1" nt="$2" nv="$3" ne="$4" steps="$5" interval="$6" d="$out/$1"
 mkdir "$d"
 if [[ "$stage" == smoke_retry ]]; then
  ln -s "$out/smoke/checkpoints" "$d/checkpoints"
 else
 for split in train validation; do
  local count="$nt"
  if [[ "$split" == validation ]]; then count="$nv"; fi
  echo "${stage}_cache_$split" > "$out/status"
  "$py" -Bu -m cpmb.data.packet_cache --input_path "$dat/openbookqa_$split.jsonl" --output_dir "$d/cache/$split" --max_samples "$count" --sender_model_name_or_path "$llama" --device cuda --sender_layer_indices 12,16,20,24 --max_sender_input_length 1024
 done
 echo "${stage}_training" > "$out/status"
 "$py" -Bu "$out/bf16_wrapper_v2.py" cpmb.train.train_cpmb "${base[@]}" --max_receiver_input_length 1024 \
  --experiment_name "llama_phi_openbookqa_$stage" --train_input_path "$dat/openbookqa_train.jsonl" --validation_input_path "$dat/openbookqa_validation.jsonl" \
  --max_train_samples "$nt" --max_validation_samples "$nv" --train_packet_cache_dir "$d/cache/train" --validation_packet_cache_dir "$d/cache/validation" \
  --use_sender_cache_only --output_dir "$d/checkpoints" --validation_results_dir "$d/validation" --epochs 3 --max_steps "$steps" --batch_size 1 --gradient_accumulation_steps 4 --learning_rate 0.0001 --weight_decay 0.01 --ce_weight 1.0 --kd_weight 0.0 --budget_weight 0.0 \
  --max_eval_new_tokens 8 --validate_every_steps "$interval" --checkpoint_every_steps "$interval" --keep_last_n_checkpoints 2
 fi
 for condition in cpmb no_comm text_comm; do
  echo "${stage}_eval_$condition" > "$out/status"
  extra=()
  if [[ "$condition" == cpmb ]]; then extra=(--checkpoint_path "$d/checkpoints/checkpoint_best.pt"); fi
  "$py" -Bu "$out/bf16_wrapper_v2.py" cpmb.eval.eval_openbookqa_mcqa "${base[@]}" "${extra[@]}" --mode "$condition" --split test --scoring_mode generate --model_name_or_path "$phi" \
   --max_input_length 1024 --max_new_tokens 8 --max_samples "$ne" --input_path "$dat/openbookqa_test.jsonl" --output_path "$d/$condition.jsonl" --summary_output_path "$d/$condition.summary.json"
 done
}
run_mode smoke_retry 16 4 4 16 16
run_mode formal 4957 500 500 4000 400
echo completed > "$out/status"
