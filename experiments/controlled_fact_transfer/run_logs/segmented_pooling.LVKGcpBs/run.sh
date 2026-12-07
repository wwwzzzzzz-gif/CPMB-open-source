set -Eeuo pipefail
cd /root/autodl-tmp/CPMB
w=$1
trap 'echo "failed:$?" > "$w/status"' ERR
export PYTHONPATH="$PWD/cpmb/src" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
mkdir "$w/smoke" "$w/formal"
for s in smoke formal; do
 echo "$s" > "$w/status"
 nice -n 10 /root/autodl-tmp/cpmb_packet_venv/bin/python -u "$w/segment_eval.py" "$w/$s" "$s"
done
echo completed > "$w/status"
