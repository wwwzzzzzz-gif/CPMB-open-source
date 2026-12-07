#!/usr/bin/env bash
set -Eeuo pipefail
cd /root/autodl-tmp/CPMB_phi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
out="$PWD/results/other_datasets_slot_audit_20261118_v1"
trap 'echo "failed:$?" > "$out/status"' ERR
echo openbookqa > "$out/status"
PYTHONPATH="$PWD/cpmb/src" venv/bin/python -Bu "$out/audit.py" --task openbookqa
echo qasper > "$out/status"
PYTHONPATH="$PWD/incoming/src" venv/bin/python -Bu "$out/audit.py" --task qasper
echo completed > "$out/status"
