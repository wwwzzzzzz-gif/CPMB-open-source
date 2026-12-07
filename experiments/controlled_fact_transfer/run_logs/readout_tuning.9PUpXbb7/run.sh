set -Eeuo pipefail
cd /root/autodl-tmp/CPMB
w=$1
trap 'echo "failed:$?" > "$w/status"' ERR
export PYTHONPATH="$PWD/cpmb/src:$PWD/run_logs/question_pooling.ClMjP0E2" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
py=/root/autodl-tmp/cpmb_packet_venv/bin/python
echo selection > "$w/status"
nice -n 10 "$py" -u "$w/tune.py" "$w" select
nice -n 10 "$py" -u "$w/tune.py" "$w" old
echo confirmation > "$w/status"
nice -n 10 "$py" -u "$w/extract.py" "$w" formal
nice -n 10 "$py" -u "$w/tune.py" "$w" fresh
echo completed > "$w/status"
