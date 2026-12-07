#!/usr/bin/env bash
set -Eeuo pipefail
out=/root/autodl-tmp/CPMB_phi/results/arc_evidence_branch_receiver_v1
trap 'echo "failed:$?:${BASH_LINENO[0]}" > "$out/status"' ERR
/root/autodl-tmp/CPMB_phi/venv/bin/python -Bu "$out/controller.py"
