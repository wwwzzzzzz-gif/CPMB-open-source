set -Eeuo pipefail
cd /root/autodl-tmp/CPMB
work=$1
trap 'echo "failed:$?" > "$work/status"' ERR
export PYTHONPATH="$PWD/cpmb/src" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
py=/root/autodl-tmp/cpmb_packet_venv/bin/python
mkdir "$work/smoke" "$work/formal"
echo smoke > "$work/status"
nice -n 10 "$py" -u "$work/probe.py" "$work/smoke" smoke
echo formal > "$work/status"
nice -n 10 "$py" -u "$work/probe.py" "$work/formal"
echo completed > "$work/status"
