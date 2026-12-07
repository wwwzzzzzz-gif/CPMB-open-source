#!/usr/bin/env bash
set -Eeuo pipefail
cd /root/autodl-tmp/CPMB_phi
root="$PWD"
export PYTHONPATH="$root/cpmb/src" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
py="$root/venv/bin/python"
llama=/root/autodl-tmp/models/Llama-3.1-8B-Instruct
phi=/root/autodl-tmp/models/Phi-3.5-mini-instruct
dat="$root/main_table_data.DrRMFGnG"
out="$root/results/mmlu_redux_aux_kd_3epochs_v1"
cache="$root/results/mmlu_redux_aux_main_v1/cache"
trap 'echo "failed:$?:${BASH_LINENO[0]}" > "$out/status"' ERR
test "$(find "$cache/train" -type f -name "*.pt" | wc -l)" -eq 3193
test "$(find "$cache/validation" -type f -name "*.pt" | wc -l)" -eq 1058
base=(--device cuda --seed 42 --sender_model_name_or_path "$llama" --receiver_model_name_or_path "$phi"
 --sender_path final_v2 --reader_path final_v2 --sender_layer_indices 12,16,20,24
 --receiver_inject_layer_indices 10,18,26 --packet_length 64 --packet_proj_dim 256 --t_sel 64 --t_cand 96
 --candidate_pool_mode auto_band --selection_window_size 128 --selection_per_window_quota 1
 --sender_projection_rank 64 --receiver_projection_rank 64 --receiver_use_token_gate 1 --packet_pooling_mode low_rank_v1
 --max_sender_input_length 2048)
wait_for_memory() {
 local min="$1" free_mib
 while true; do
  free_mib=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  if (( free_mib >= min )); then return; fi
  sleep 15
 done
}
train() {
 local stage="$1" nt="$2" nv="$3" epochs="$4" interval="$5" d="$out/$1"
 mkdir "$d"
 echo "${stage}_training" > "$out/status"
 "$py" -Bu "$out/wrapper.py" train "${base[@]}" --max_receiver_input_length 2048 \
  --experiment_name "llama_phi_mmlu_redux_aux_kd_$stage" --train_input_path "$dat/mmlu_redux_train.jsonl" --validation_input_path "$dat/mmlu_redux_validation.jsonl" \
  --max_train_samples "$nt" --max_validation_samples "$nv" --train_packet_cache_dir "$cache/train" --validation_packet_cache_dir "$cache/validation" \
  --use_sender_cache_only --output_dir "$d/checkpoints" --validation_results_dir "$d/validation" --epochs "$epochs" --batch_size 1 --gradient_accumulation_steps 4 \
  --learning_rate 0.0001 --weight_decay 0.01 --ce_weight 1.0 --kd_weight 0.1 --kd_lambda_start 0.1 --kd_lambda_end 0.1 --kd_temperature 2.0 --train_teacher_cache_dir "$out/teacher_cache" --budget_weight 0.0 --max_eval_new_tokens 8 \
  --validate_every_steps "$interval" --checkpoint_every_steps "$interval" --keep_last_n_checkpoints 3
}
eval_one() {
 local condition="$1" split="$2" count="$3" d="$4"
 local -a extra=()
 if [[ "$condition" == cpmb ]]; then
    local eval_cache="$cache/validation"
    if [[ "$split" == test ]]; then eval_cache="$d/test_cache"; fi
    extra=(--checkpoint_path "$d/checkpoints/checkpoint_best.pt" --use_sender_cache_only --packet_cache_dir "$eval_cache")
 fi
 "$py" -Bu "$out/wrapper.py" eval "${base[@]}" "${extra[@]}" --mode "$condition" --scoring_mode option_logprob --split "$split" \
  --model_name_or_path "$phi" --max_input_length 2048 --max_new_tokens 8 --max_samples "$count" \
  --input_path "$dat/mmlu_redux_$split.jsonl" --output_path "$d/$condition.jsonl" --summary_output_path "$d/$condition.summary.json"
}
set -x
echo building_full_text_teacher_cache > "$out/status"
"$py" -Bu -m cpmb.train.build_teacher_cache --input_path "$root/main_table_data.DrRMFGnG/mmlu_redux_train.jsonl" --teacher_model_name_or_path "$phi" --output_dir "$out/teacher_cache" --device cuda --teacher_max_input_length 2048 --top_k 64 --teacher_temperature 2 --max_samples 3193
echo waiting_for_smoke_memory > "$out/status"
wait_for_memory 18000
train smoke 16 4 1 16
echo smoke_scoring > "$out/status"
eval_one cpmb validation 4 "$out/smoke"
eval_one no_comm validation 4 "$out/smoke"
eval_one text_comm validation 4 "$out/smoke"
"$py" -B "$out/verify.py" "$out/smoke" 4 16
echo waiting_for_formal_memory > "$out/status"
wait_for_memory 18000
train formal 3193 1058 3 3193
echo verifying_checkpoint > "$out/status"
"$py" -B "$out/verify.py" "$out/formal" 0 9579
ln -s "$root/results/mmlu_redux_aux_3epochs_v1/formal/test_cache" "$out/formal/test_cache"
for method in no_comm text_comm; do
 ln -s "$root/results/mmlu_redux_aux_3epochs_v1/formal/$method.jsonl" "$out/formal/$method.jsonl"
 ln -s "$root/results/mmlu_redux_aux_3epochs_v1/formal/$method.summary.json" "$out/formal/$method.summary.json"
done
for m in cpmb; do
 echo "eval_$m" > "$out/status"
 eval_one "$m" test 1079 "$out/formal"
done
"$py" -B "$out/verify.py" "$out/formal" 1079 9579
echo completed > "$out/status"
