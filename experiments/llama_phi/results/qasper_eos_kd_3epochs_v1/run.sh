#!/usr/bin/env bash
set -Eeuo pipefail
cd /root/autodl-tmp/CPMB_phi
root="$PWD"
out="$root/results/qasper_eos_kd_3epochs_v1"
py="$root/venv/bin/python"
export PYTHONPATH="$root/incoming/src" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
llama=/root/autodl-tmp/models/Llama-3.1-8B-Instruct
phi=/root/autodl-tmp/models/Phi-3.5-mini-instruct
train="$root/qasper/truncated/qasper_train_trunc16384.jsonl"
valid="$root/qasper/truncated/qasper_validation_trunc16384.jsonl"
test="$root/qasper/truncated/qasper_test_trunc16384.jsonl"
cache="$root/results/formal_main_v2/cache"
trap 'echo "failed:$?:${BASH_LINENO[0]}" > "$out/status"' ERR
base=(--device cuda --seed 42 --sender_model_name_or_path "$llama" --receiver_model_name_or_path "$phi"
 --sender_path final_v2 --reader_path final_v2 --sender_layer_indices 12,16,20,24 --receiver_inject_layer_indices 10,18,26
 --packet_length 32 --packet_proj_dim 256 --t_sel 192 --t_cand 288 --candidate_pool_mode auto_band
 --candidate_pool_start_ratio 0.35 --candidate_pool_end_ratio 0.8 --selection_window_size 256 --selection_per_window_quota 1
 --redundancy_radius 6 --tau_red 0.9 --lambda_v 0.55 --lambda_q 0.3 --lambda_r 0.15 --eta_v 0.45 --eta_k 0.2 --eta_d 0.35
 --sender_projection_rank 64 --packet_pooling_mode low_rank_v1 --receiver_projection_rank 64 --receiver_use_token_gate 1
 --max_sender_input_length 16384 --max_receiver_input_length 4096 --budget_weight 0.0)
teacher() {
 "$py" -Bu "$out/runtime.py" teacher --input_path "$train" --teacher_model_name_or_path "$phi" --output_dir "$out/teacher_cache" --device cuda \
  --teacher_max_input_length 32768 --top_k 64 --teacher_temperature 2 --max_samples "$1"
}
train_stage() {
 local name="$1" nt="$2" nv="$3" epochs="$4" interval="$5" d="$out/$1"
 mkdir "$d"
 "$py" -Bu "$out/runtime.py" train "${base[@]}" --experiment_name "llama_phi_qasper_eos_kd_$name" --train_input_path "$train" --validation_input_path "$valid" \
 --max_train_samples "$nt" --max_validation_samples "$nv" --train_packet_cache_dir "$cache/train" --validation_packet_cache_dir "$cache/validation" \
 --train_teacher_cache_dir "$out/teacher_cache" --use_sender_cache_only --output_dir "$d/checkpoints" --validation_results_dir "$d/validation" \
 --epochs "$epochs" --batch_size 1 --gradient_accumulation_steps 8 --ce_weight 1 --learning_rate 0.00005 --weight_decay 0.01 \
 --kd_weight 0.1 --kd_lambda_start 0.1 --kd_lambda_end 0.1 --kd_temperature 2 \
 --max_eval_new_tokens 64 --validate_every_steps "$interval" --checkpoint_every_steps "$interval" --keep_last_n_checkpoints 3
}
set -x
echo smoke_teacher_cache > "$out/status"
teacher 16
echo smoke_training > "$out/status"
train_stage smoke 16 4 1 16
echo smoke_evaluation > "$out/status"
"$py" -Bu "$out/runtime.py" eval "${base[@]}" --test_input_path "$valid" --max_samples 4 --use_sender_cache_only --test_packet_cache_dir "$cache/validation" \
 --checkpoint_path "$out/smoke/checkpoints/checkpoint_best.pt" --max_new_tokens 64 --output_path "$out/smoke/cpmb.jsonl" --summary_output_path "$out/smoke/cpmb.summary.json"
"$py" -B "$out/verify.py" smoke
echo building_teacher_cache > "$out/status"
teacher 2590
echo training > "$out/status"
train_stage formal 2590 200 3 2590
"$py" -B "$out/verify.py" formal
echo eval_cpmb > "$out/status"
"$py" -Bu "$out/runtime.py" eval "${base[@]}" --test_input_path "$test" --max_samples 1451 --checkpoint_path "$out/formal/checkpoints/checkpoint_best.pt" \
 --max_new_tokens 64 --output_path "$out/formal/cpmb.jsonl" --summary_output_path "$out/formal/cpmb.summary.json"
"$py" -B "$out/verify.py" formal
for m in no_comm text_comm; do
 echo "eval_$m" > "$out/status"
 "$py" -Bu "$out/runtime.py" baseline --baseline_kind "$m" --device cuda --seed 42 --model_name_or_path "$phi" \
 --input_path "$test" --max_samples 1451 --max_new_tokens 64 --baseline_max_input_length 32768 \
 --output_path "$out/formal/$m.jsonl" --summary_output_path "$out/formal/$m.summary.json"
done
echo completed > "$out/status"
