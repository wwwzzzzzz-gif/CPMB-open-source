set -eux
p=/root/autodl-tmp
py=/root/miniconda3/bin/python
"$py" -m venv --system-site-packages "$p/CPMB_phi/venv"
py="$p/CPMB_phi/venv/bin/python"
"$py" -m pip --disable-pip-version-check --no-cache-dir install transformers==4.44.2 huggingface-hub==0.25.2 accelerate==0.34.2 sentencepiece
HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=60 "$py" -c 'from huggingface_hub import snapshot_download; snapshot_download("microsoft/Phi-3.5-mini-instruct", local_dir="/root/autodl-tmp/models/Phi-3.5-mini-instruct", allow_patterns=["*.json","*.safetensors","*.model","*.py","LICENSE*","README.md"], max_workers=3)'
