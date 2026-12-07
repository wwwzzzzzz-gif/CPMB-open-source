#!/usr/bin/env bash
set -Eeuo pipefail
out=/root/autodl-tmp/CPMB_phi/results/arc_reader_mechanism_kd05_v1
trap 'echo "failed:$?:${BASH_LINENO[0]}" > "$out/status"' ERR
echo loading_model > "$out/status"
/root/autodl-tmp/CPMB_phi/venv/bin/python -Bu "$out/diagnose.py"
