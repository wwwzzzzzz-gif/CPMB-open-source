#!/usr/bin/env bash
set -Eeuo pipefail
cd /root/autodl-tmp/CPMB_phi
root="$PWD"
out="$root/results/hotpotqa_task_adaptation_v1"
py="$root/venv/bin/python"
export PYTHONPATH="$root/incoming/src" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
trap 'echo "paused_error:$?:${BASH_LINENO[0]}" > "$out/status"' ERR
waitmem() {
 while true; do
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  if ((free >= $1));then return;fi
  sleep 15
 done
}
echo waiting_for_parquet_reader >"$out/status"
for i in $(seq 1 60); do
 if "$py" -c 'import pyarrow' >/dev/null 2>&1; then break;fi
 sleep 10
done
"$py" -c 'import pyarrow'
echo preparing_data >"$out/status"
"$py" -Bu "$out/prepare_data.py"
for split in train validation;do
 echo "building_sender_cache_$split" >"$out/status"
 waitmem 38000
 "$py" -Bu "$out/build_cache.py" --split "$split"
done
echo building_teacher_cache >"$out/status"
waitmem 24000
"$py" -Bu "$out/runtime.py" teacher --input_path "$out/data/train.jsonl" --teacher_model_name_or_path /root/autodl-tmp/models/Phi-3.5-mini-instruct --output_dir "$out/teacher_cache" --device cuda --teacher_max_input_length 32768 --top_k 64 --teacher_temperature 2 --max_samples 2000
base=(--device cuda --seed 42 --sender_model_name_or_path /root/autodl-tmp/models/Llama-3.1-8B-Instruct --receiver_model_name_or_path /root/autodl-tmp/models/Phi-3.5-mini-instruct
 --sender_path final_v2 --reader_path final_v2 --sender_layer_indices 12,16,20,24 --receiver_inject_layer_indices 10,18,26
 --packet_length 32 --packet_proj_dim 256 --t_sel 192 --t_cand 288 --candidate_pool_mode auto_band
 --candidate_pool_start_ratio 0.35 --candidate_pool_end_ratio 0.8 --selection_window_size 256 --selection_per_window_quota 1
 --redundancy_radius 6 --tau_red 0.9 --lambda_v 0.55 --lambda_q 0.3 --lambda_r 0.15 --eta_v 0.45 --eta_k 0.2 --eta_d 0.35
 --sender_projection_rank 64 --packet_pooling_mode low_rank_v1 --receiver_projection_rank 64 --receiver_use_token_gate 1
 --max_sender_input_length 16384 --max_receiver_input_length 4096 --budget_weight 0.0)
trainstage() {
 local stage="$1" nt="$2" nv="$3" ep="$4" interval="$5"
 mkdir "$out/$stage"
 echo "training_$stage" >"$out/status"
 waitmem 22000
 "$py" -Bu "$out/runtime.py" train "${base[@]}" --experiment_name "llama_phi_hotpot_adaptation_$stage" --train_input_path "$out/data/train.jsonl" --validation_input_path "$out/data/validation.jsonl" --max_train_samples "$nt" --max_validation_samples "$nv" --train_packet_cache_dir "$out/cache/train" --validation_packet_cache_dir "$out/cache/validation" --train_teacher_cache_dir "$out/teacher_cache" --use_sender_cache_only --output_dir "$out/$stage/checkpoints" --validation_results_dir "$out/$stage/validation" --epochs "$ep" --batch_size 1 --gradient_accumulation_steps 8 --ce_weight 1 --learning_rate 0.00002 --weight_decay 0.01 --kd_weight 0.1 --kd_lambda_start 0.1 --kd_lambda_end 0.1 --kd_temperature 2 --max_eval_new_tokens 64 --validate_every_steps "$interval" --checkpoint_every_steps "$interval" --keep_last_n_checkpoints 2
}
trainstage smoke 16 4 1 16
echo evaluating_smoke >"$out/status"
"$py" -Bu "$out/runtime.py" eval "${base[@]}" --test_input_path "$out/data/validation.jsonl" --max_samples 4 --use_sender_cache_only --test_packet_cache_dir "$out/cache/validation" --checkpoint_path "$out/smoke/checkpoints/checkpoint_best.pt" --max_new_tokens 64 --output_path "$out/smoke/cpmb.jsonl" --summary_output_path "$out/smoke/cpmb.summary.json"
"$py" -B "$out/verify.py" smoke
trainstage formal 2000 300 3 2000
"$py" -B "$out/verify.py" formal
echo evaluating_formal >"$out/status"
waitmem 56000
"$py" -Bu "$out/runtime.py" eval "${base[@]}" --test_input_path "$out/data/test.jsonl" --max_samples 200 --checkpoint_path "$out/formal/checkpoints/checkpoint_best.pt" --max_new_tokens 64 --output_path "$out/formal/cpmb.jsonl" --summary_output_path "$out/formal/cpmb.summary.json"
"$py" -B "$out/verify.py" formal
for m in no_comm text_comm; do
 ln -s "$root/results/hotpotqa_qasper_eos_kd_transfer_chat_v1/formal/$m.jsonl" "$out/formal/$m.jsonl"
 ln -s "$root/results/hotpotqa_qasper_eos_kd_transfer_chat_v1/formal/$m.summary.json" "$out/formal/$m.summary.json"
done
echo completed >"$out/status"
