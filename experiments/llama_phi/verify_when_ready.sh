#!/usr/bin/env bash
set -euo pipefail
cd /root/autodl-tmp/CPMB_phi
printf 'waiting_for_model_transfers\n' > assets.status
for i in $(seq 1 120); do
  d=/root/autodl-tmp/models/Llama-3.1-8B-Instruct
  p=/root/autodl-tmp/models/Phi-3.5-mini-instruct
  if test -s "$d/tokenizer.json" && test -f "$d/model.safetensors.index.json" &&
     test -f "$d/model-00004-of-00004.safetensors" &&
     test "$(stat -c %s "$d/model-00004-of-00004.safetensors")" -eq 1168138808 &&
     test -f "$p/model-00001-of-00002.safetensors" && test -f "$p/model-00002-of-00002.safetensors"; then
    if venv/bin/python -B verify_assets.py; then
      printf 'validated_models_and_qasper\n' > assets.status
      exit 0
    fi
  fi
  sleep 60
done
printf 'model_transfer_or_verification_incomplete\n' > assets.status
exit 1
