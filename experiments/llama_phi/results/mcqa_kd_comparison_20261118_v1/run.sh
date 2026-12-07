#!/usr/bin/env bash
set -Eeuo pipefail
cd /root/autodl-tmp/CPMB_phi
out="$PWD/results/mcqa_kd_comparison_20261118_v1"
trap 'echo "failed:$?:${BASH_LINENO[0]}" > "$out/status"' ERR
for task in mmlu_redux_aux_kd_3epochs_v1 arc_challenge_kd_3epochs_v1; do
 echo "$task" > "$out/status"
 bash "results/$task/run.sh" >"results/$task/run.log" 2>&1
done
echo completed > "$out/status"
