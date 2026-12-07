#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp/CPMB_phi
root="$PWD"
export PYTHONPATH="$root/incoming/src" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
py="$root/venv/bin/python"
llama=/root/autodl-tmp/models/Llama-3.1-8B-Instruct
phi=/root/autodl-tmp/models/Phi-3.5-mini-instruct
train="$root/qasper/truncated/qasper_train_trunc16384.jsonl"
valid="$root/qasper/truncated/qasper_validation_trunc16384.jsonl"
test="$root/qasper/truncated/qasper_test_trunc16384.jsonl"
mode="${1:-}"
case "$mode" in
    smoke) ntrain=16; nval=4; ntest=4; interval=16; epochs=1 ;;
    formal) ntrain=2590; nval=200; ntest=1451; interval=2590; epochs=3
            grep -qx completed "$root/results/smoke_main_v2/status" ;;
    *) echo "Pass smoke or formal explicitly." >&2; exit 2 ;;
esac
"$py" -B verify_assets.py
mkdir -p "$root/results"
out="$root/results/${mode}_main_v2"
mkdir "$out"
exec > >(tee -a "$out/run.log") 2>&1
trap 'printf "failed:%s\n" "$?" > "$out/status"' ERR
set -x
base=(--device cuda --seed 42 --sender_model_name_or_path "$llama" --receiver_model_name_or_path "$phi"
 --sender_path final_v2 --reader_path final_v2 --sender_layer_indices 12,16,20,24
 --receiver_inject_layer_indices 10,18,26 --packet_length 32 --packet_proj_dim 256
 --t_sel 192 --t_cand 288 --candidate_pool_mode auto_band --candidate_pool_start_ratio 0.35
 --candidate_pool_end_ratio 0.8 --selection_window_size 256 --selection_per_window_quota 1
 --redundancy_radius 6 --tau_red 0.9 --lambda_v 0.55 --lambda_q 0.3 --lambda_r 0.15
 --eta_v 0.45 --eta_k 0.2 --eta_d 0.35 --sender_projection_rank 64 --packet_pooling_mode low_rank_v1
 --receiver_projection_rank 64 --receiver_use_token_gate 1 --max_sender_input_length 16384
 --max_receiver_input_length 4096 --kd_weight 0.0 --budget_weight 0.0)
cache() {
 "$py" -Bu -m cpmb.data.packet_cache --input_path "$1" --output_dir "$2" --max_samples "$3" \
   --sender_model_name_or_path "$llama" --device cuda --sender_layer_indices 12,16,20,24 \
   --max_sender_input_length 16384
}
if [[ "$mode" == smoke ]]; then
 ln -s "$root/results/smoke/cache" "$out/cache"
else
printf 'cache_train\n' > "$out/status"
cache "$train" "$out/cache/train" "$ntrain"
printf 'cache_validation\n' > "$out/status"
cache "$valid" "$out/cache/validation" "$nval"
fi
printf 'training\n' > "$out/status"
"$py" -Bu bf16_entry_main_v2.py cpmb.train.train_cpmb "${base[@]}" --experiment_name "llama_phi_qasper_$mode" \
 --train_input_path "$train" --validation_input_path "$valid" --max_train_samples "$ntrain" \
 --max_validation_samples "$nval" --train_packet_cache_dir "$out/cache/train" \
 --validation_packet_cache_dir "$out/cache/validation" --use_sender_cache_only --output_dir "$out/checkpoints" \
 --validation_results_dir "$out/validation" --epochs "$epochs" --batch_size 1 --gradient_accumulation_steps 8 \
 --ce_weight 1.0 --learning_rate 0.00005 --weight_decay 0.01 --max_eval_new_tokens 64 --validate_every_steps "$interval" \
 --checkpoint_every_steps "$interval" --keep_last_n_checkpoints 3
printf 'eval_cpmb\n' > "$out/status"
"$py" -Bu bf16_entry_main_v2.py cpmb.eval.eval_cpmb "${base[@]}" --test_input_path "$test" --max_samples "$ntest" \
 --checkpoint_path "$out/checkpoints/checkpoint_best.pt" --max_new_tokens 64 \
 --output_path "$out/cpmb.jsonl" --summary_output_path "$out/cpmb.summary.json"
for method in no_comm text_comm; do
 printf 'eval_%s\n' "$method" > "$out/status"
 "$py" -Bu -m cpmb.eval.eval_baseline --baseline_kind "$method" --device cuda --seed 42 \
 --model_name_or_path "$phi" --input_path "$test" --max_samples "$ntest" --max_new_tokens 64 \
 --baseline_max_input_length 32768 --output_path "$out/$method.jsonl" \
 --summary_output_path "$out/$method.summary.json"
done
"$py" -B summarize.py "$out" "$test" "$ntest"
printf 'completed\n' > "$out/status"
