#!/usr/bin/env bash
set -Eeuo pipefail
cd /root/autodl-tmp/CPMB_phi
root="$PWD"
export PYTHONPATH="$root/cpmb/src" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
py="$root/venv/bin/python"
llama=/root/autodl-tmp/models/Llama-3.1-8B-Instruct
phi=/root/autodl-tmp/models/Phi-3.5-mini-instruct
dat="$root/main_table_data.DrRMFGnG"
out="$root/results/openbookqa_3epochs_v1"
trap 'echo "failed:$?" > "$out/status"' ERR
base=(--device cuda --seed 42 --sender_model_name_or_path "$llama" --receiver_model_name_or_path "$phi"
 --sender_path final_v2 --reader_path final_v2 --sender_layer_indices 12,16,20,24
 --receiver_inject_layer_indices 10,18,26 --packet_length 32 --packet_proj_dim 256 --t_sel 64 --t_cand 96
 --candidate_pool_mode auto_band --selection_window_size 128 --selection_per_window_quota 1
 --sender_projection_rank 64 --receiver_projection_rank 64 --receiver_use_token_gate 1 --packet_pooling_mode low_rank_v1
 --max_sender_input_length 1024)
cache="$root/results/openbookqa_main_v1/formal/cache"
test "$(find "$cache/train" -type f -name "*.pt" | wc -l)" -eq 4957
test "$(find "$cache/validation" -type f -name "*.pt" | wc -l)" -eq 500
echo training > "$out/status"
set -x
"$py" -Bu "$out/bf16_wrapper.py" cpmb.train.train_cpmb "${base[@]}" --max_receiver_input_length 1024 \
 --experiment_name llama_phi_openbookqa_3epochs --train_input_path "$dat/openbookqa_train.jsonl" --validation_input_path "$dat/openbookqa_validation.jsonl" \
 --max_train_samples 4957 --max_validation_samples 500 --train_packet_cache_dir "$cache/train" --validation_packet_cache_dir "$cache/validation" \
 --use_sender_cache_only --output_dir "$out/checkpoints" --validation_results_dir "$out/validation" --epochs 3 --batch_size 1 --gradient_accumulation_steps 4 \
 --learning_rate 0.0001 --weight_decay 0.01 --ce_weight 1.0 --kd_weight 0.0 --budget_weight 0.0 --max_eval_new_tokens 8 \
 --validate_every_steps 400 --checkpoint_every_steps 400 --keep_last_n_checkpoints 2
echo verifying_checkpoint > "$out/status"
"$py" -B "$out/verify_checkpoint.py"
echo eval_best_checkpoint > "$out/status"
"$py" -Bu "$out/bf16_wrapper.py" cpmb.eval.eval_openbookqa_mcqa "${base[@]}" --checkpoint_path "$out/checkpoints/checkpoint_best.pt" \
 --mode cpmb --split test --scoring_mode generate --model_name_or_path "$phi" --max_input_length 1024 --max_new_tokens 8 --max_samples 500 \
 --input_path "$dat/openbookqa_test.jsonl" --output_path "$out/cpmb.jsonl" --summary_output_path "$out/cpmb.summary.json"
"$py" -B -c 'import json,sys; d=json.load(open(sys.argv[1])); assert d["total"] == 500, d' "$out/cpmb.summary.json"
echo completed > "$out/status"
