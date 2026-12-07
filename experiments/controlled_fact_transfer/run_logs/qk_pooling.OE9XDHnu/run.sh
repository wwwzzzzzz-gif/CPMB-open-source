set -Eeuo pipefail
cd /root/autodl-tmp/CPMB
work=$1
trap 'echo "failed:$?" > "$work/status"' ERR
export PYTHONPATH="$PWD/cpmb/src" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
py=/root/autodl-tmp/cpmb_packet_venv/bin/python
echo validation > "$work/status"
nice -n 10 "$py" -u "$work/eval.py" "$work" validation
echo test > "$work/status"
nice -n 10 "$py" -u "$work/eval.py" "$work" test
echo completed > "$work/status"
