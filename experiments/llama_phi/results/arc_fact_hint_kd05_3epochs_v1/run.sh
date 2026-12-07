#!/usr/bin/env bash
set -Eeuo pipefail
cd /root/autodl-tmp/CPMB_phi
root="$PWD"
export PYTHONPATH="$root/cpmb/src" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
py="$root/venv/bin/python"
llama=/root/autodl-tmp/models/Llama-3.1-8B-Instruct
phi=/root/autodl-tmp/models/Phi-3.5-mini-instruct
out="$root/results/arc_fact_hint_kd05_3epochs_v1"
trap 'echo "failed:$?:${BASH_LINENO[0]}" > "$out/status"' ERR
base=(--device cuda --seed 42 --sender_model_name_or_path "$llama" --receiver_model_name_or_path "$phi"
 --sender_path final_v2 --reader_path final_v2 --sender_layer_indices 12,16,20,24
 --receiver_inject_layer_indices 10,18,26 --packet_length 64 --packet_proj_dim 256 --t_sel 64 --t_cand 96
 --candidate_pool_mode auto_band --selection_window_size 128 --selection_per_window_quota 1
 --sender_projection_rank 64 --receiver_projection_rank 64 --receiver_use_token_gate 1 --packet_pooling_mode low_rank_v1
 --max_sender_input_length 1024)
wait_for_memory() {
 local min="$1" free_mib
 while true; do
  free_mib=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  if (( free_mib >= min )); then return; fi
  sleep 15
 done
}
build_cache() {
 local split="$1" count="$2"
 echo "waiting_cache_$split" > "$out/status"
 wait_for_memory 36000
 echo "cache_$split" > "$out/status"
 "$py" -Bu -m cpmb.data.packet_cache --input_path "$out/data/$split.jsonl" --output_dir "$out/cache/$split" --max_samples "$count" \
 --sender_model_name_or_path "$llama" --device cuda --sender_layer_indices 12,16,20,24 --max_sender_input_length 1024
}
run() {
 local stage="$1" ntrain="$2" nval="$3" epochs="$4" interval="$5" val="$6" evalset="$7" neval="$8" d="$out/$1"
 mkdir "$d"
 echo "${stage}_waiting_for_training_memory" > "$out/status"
 wait_for_memory 18000
 echo "${stage}_training" > "$out/status"
 "$py" -Bu "$out/wrapper.py" train "${base[@]}" --max_receiver_input_length 1024 \
 --experiment_name "llama_phi_arc_fact_hint_kd05_$stage" --train_input_path "$out/data/train.jsonl" --validation_input_path "$out/data/$val.jsonl" \
 --max_train_samples "$ntrain" --max_validation_samples "$nval" --train_packet_cache_dir "$out/cache/train" --validation_packet_cache_dir "$out/cache/$val" \
 --use_sender_cache_only --output_dir "$d/checkpoints" --validation_results_dir "$d/validation" --epochs "$epochs" --batch_size 1 --gradient_accumulation_steps 4 \
 --learning_rate 0.0001 --weight_decay 0.01 --ce_weight 1.0 --kd_weight 0.5 --kd_lambda_start 0.5 --kd_lambda_end 0.5 --kd_temperature 2.0 --train_teacher_cache_dir "$out/teacher_cache" --budget_weight 0.0 \
 --max_eval_new_tokens 8 --validate_every_steps "$interval" --checkpoint_every_steps "$interval" --keep_last_n_checkpoints 2
}
evaluate() {
 local stage="$1" data="$2" split="$3" count="$4" d="$out/$1"
 local -a modes=(cpmb no_comm text_comm)
 if [[ "$stage" == formal ]]; then
  modes=(cpmb text_comm)
  for method in no_comm; do
   ln -s "$root/results/arc_challenge_3epochs_v1/formal/$method.jsonl" "$d/$method.jsonl"
   ln -s "$root/results/arc_challenge_3epochs_v1/formal/$method.summary.json" "$d/$method.summary.json"
  done
 fi
 for m in "${modes[@]}"; do
  echo "${stage}_eval_$m" > "$out/status"
  local -a extra=()
  if [[ "$m" == cpmb ]]; then extra=(--checkpoint_path "$d/checkpoints/checkpoint_best.pt" --use_sender_cache_only --packet_cache_dir "$out/cache/$data"); fi
  "$py" -Bu "$out/wrapper.py" eval "${base[@]}" "${extra[@]}" --mode "$m" --scoring_mode generate --split "$split" \
   --model_name_or_path "$phi" --max_input_length 1024 --max_new_tokens 8 --max_samples "$count" \
   --input_path "$out/data/$data.jsonl" --output_path "$d/$m.jsonl" --summary_output_path "$d/$m.summary.json"
 done
 "$py" -B "$out/verify.py" "$stage"
}
set -x
echo validation_fact_utility_diagnostic > "$out/status"
"$py" -Bu "$out/validation_diagnostic.py"
build_cache train 1119
build_cache validation 299
build_cache test 1172
ln -s "$out/cache/validation" "$out/cache/smoke_validation"
echo building_full_text_teacher_cache > "$out/status"
"$py" -Bu -m cpmb.train.build_teacher_cache --input_path "$out/data/train.jsonl" --teacher_model_name_or_path "$phi" --output_dir "$out/teacher_cache" --device cuda --teacher_max_input_length 1024 --top_k 64 --teacher_temperature 2 --max_samples 1119
run smoke 16 8 1 16 smoke_validation smoke_validation 8
evaluate smoke smoke_validation validation 8
run formal 1119 299 3 400 validation test 1172
evaluate formal test test 1172
echo completed > "$out/status"
