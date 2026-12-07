# CPMB: Cache-Packet Memory Bus

Research code for **Cache-Packet Memory Bus for Fixed-Budget Communication in Heterogeneous Multi-Agent LLMs**.

CPMB selects sender-cache positions, combines intermediate value states into a fixed-slot packet, and lets a receiver-specific gated memory bus read the packet. The model backbones remain frozen while the communication interface is trained.

## Repository layout

| Directory | Experiment family | Source branch |
|---|---|---|
| `experiments/llama_mistral/` | Llama-to-Mistral implementation and experiments | `954` |
| `experiments/qwen_llama/` | Qwen-to-Llama main-table implementation | `969` |
| `experiments/llama_phi/` | Llama-to-Phi task runners, baselines, and variants | `phi实验` |
| `experiments/controlled_fact_transfer/` | Packet diagnostics and controlled fact-transfer experiments | `补实验` |

`SOURCE_MANIFEST.json` records the exact upstream commit for each experiment family. Paths within each snapshot are preserved to keep experiment-specific code and configurations together. These are separate research implementations, not one interchangeable checkpoint.

## Setup

Use Linux with an NVIDIA GPU for model training and evaluation. Install the dependencies recorded with the chosen implementation, for example:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r experiments/qwen_llama/environment/requirements.txt
```

Obtain the required Llama, Mistral, Qwen, or Phi backbones from their official distributors and follow their model access and license terms. Set local model and dataset paths in the selected configuration. Original `/root/autodl-tmp/` paths describe the training machines and should be replaced with your own paths.

## Qwen-to-Llama main-table runner

The task suite is in `experiments/qwen_llama/cpmb/scripts/experiments/qwen_llama_main_table_v01/`. Read its `README.md` and the JSON configuration before running a task.

```bash
cd experiments/qwen_llama
export SENDER_MODEL_PATH=/path/to/Qwen2.5-7B-Instruct
export RECEIVER_MODEL_PATH=/path/to/Llama-3.1-8B-Instruct
export CONFIG_PATH="$PWD/cpmb/configs/main_table/qwen_llama_v01.json"
export PYTHONPATH="$PWD/cpmb/src${PYTHONPATH:+:$PYTHONPATH}"
bash cpmb/scripts/experiments/qwen_llama_main_table_v01/run.sh DATASET METHOD audit
```

Replace `DATASET` and `METHOD` with values supported by that runner. It provides audit, cache, train, and evaluation stages. The JSON file specifies data paths and task settings.

## Llama-to-Phi experiments

- Shared model code: `experiments/llama_phi/incoming/src/cpmb/`.
- Task-specific training and evaluation: `experiments/llama_phi/results/<experiment>/`.
- Recorded configuration and protocol files remain alongside their corresponding runners.

Experiment directories distinguish Qasper transfer, target-task adaptation, normalization changes, and auxiliary-supervision variants. Use the exact directory and checkpoint specified for a reported result.

## Controlled fact transfer

Core CPMB code is under `experiments/controlled_fact_transfer/cpmb/`. Dataset-generation and experiment scripts are retained under `artifacts/data/` and `run_logs/`. The `run_logs/` directory in this release contains selected source/configuration files, not the original runtime logs. The evidence-residual experiment is under `run_logs/native_fact_transfer_diagnostic_20261114/evidence_branch/`.

## Data and checkpoints

This release contains source code, configurations, and selected protocol/verification records. It excludes backbone weights, adapter checkpoints, KV/teacher caches, raw dataset records, per-example predictions, private configuration files, and runtime logs. Public benchmark datasets should be obtained from their original providers. Supply frozen auxiliary-fact records separately where required by an experiment. Synthetic data generators are included where available.

## Verification

Run the dependency-free source check:

```bash
python tools/check_source.py
```

This validates Python syntax and JSON/YAML configuration readability; model execution requires the corresponding data, backbones, dependencies, and GPU environment.

## License

Original CPMB code in this release is licensed under **Apache License 2.0**; see `LICENSE`. Third-party model weights, datasets, and dependencies retain their respective licenses. Any applicable third-party notices remain in the source files.
