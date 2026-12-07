#!/usr/bin/env bash
set -Eeuo pipefail
cd /root/autodl-tmp/CPMB_phi
root="$PWD"
out="$root/results/hotpotqa_qasper_eos_kd_transfer_chat_v1"
py="$root/venv/bin/python"
export PYTHONPATH="$root/incoming/src" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
trap 'echo "paused_error:$?:${BASH_LINENO[0]}" > "$out/status"' ERR
llama=/root/autodl-tmp/models/Llama-3.1-8B-Instruct
phi=/root/autodl-tmp/models/Phi-3.5-mini-instruct
base=(--device cuda --seed 42 --sender_model_name_or_path "$llama" --receiver_model_name_or_path "$phi"
 --sender_path final_v2 --reader_path final_v2 --sender_layer_indices 12,16,20,24 --receiver_inject_layer_indices 10,18,26
 --packet_length 32 --packet_proj_dim 256 --t_sel 192 --t_cand 288 --candidate_pool_mode auto_band
 --candidate_pool_start_ratio 0.35 --candidate_pool_end_ratio 0.8 --selection_window_size 256 --selection_per_window_quota 1
 --redundancy_radius 6 --tau_red 0.9 --lambda_v 0.55 --lambda_q 0.3 --lambda_r 0.15 --eta_v 0.45 --eta_k 0.2 --eta_d 0.35
 --sender_projection_rank 64 --packet_pooling_mode low_rank_v1 --receiver_projection_rank 64 --receiver_use_token_gate 1
 --max_sender_input_length 16384 --max_receiver_input_length 4096 --budget_weight 0.0)
wait_mem() {
 while true; do
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  if ((free >= $1)); then return; fi
  sleep 15
 done
}
runstage() {
 local stage="$1" n="$2"
 mkdir "$out/$stage"
 echo "${stage}_waiting_memory" > "$out/status"
 wait_mem 56000
 echo "${stage}_cpmb" > "$out/status"
 "$py" -Bu "$out/runtime.py" eval "${base[@]}" --test_input_path "$out/data.jsonl" --max_samples "$n" --checkpoint_path "$out/checkpoint.pt" --max_new_tokens 64 --output_path "$out/$stage/cpmb.jsonl" --summary_output_path "$out/$stage/cpmb.summary.json"
 for m in no_comm text_comm; do
  wait_mem 24000
  echo "${stage}_$m" > "$out/status"
  "$py" -Bu "$out/runtime.py" baseline --baseline_kind "$m" --device cuda --seed 42 --model_name_or_path "$phi" --input_path "$out/data.jsonl" --max_samples "$n" --max_new_tokens 64 --baseline_max_input_length 32768 --output_path "$out/$stage/$m.jsonl" --summary_output_path "$out/$stage/$m.summary.json"
 done
 "$py" -B "$out/verify.py" "$stage"
}
set -x
runstage smoke 2
runstage formal 200
echo completed > "$out/status"
