#!/usr/bin/env bash
set -Eeuo pipefail
root=/root/autodl-tmp/CPMB_phi/results/arc_pool_contrast_factorial_v1
trap 'echo "failed:$?:${BASH_LINENO[0]}" > "$root/status"' ERR
/root/autodl-tmp/CPMB_phi/venv/bin/python -Bu "$root/controller.py"
