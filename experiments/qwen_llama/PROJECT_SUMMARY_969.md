# CPMB Project Snapshot 969

Generated: 2026-08-04

This document records the code and experiment state of `/root/autodl-tmp/CPMB-main-table` before publication to branch `969`. It intentionally excludes model weights, datasets, packet/KV caches, checkpoints, raw predictions, and logs.

## 1. Project objective

CPMB studies communication from a heterogeneous sender LLM to a receiver LLM. The main-table experiments compare:

1. **No-Comm**: the receiver sees only the question and choices when applicable.
2. **Text-Comm / Teacher**: the receiver sees question/choices plus source context.
3. **CPMB**: the sender compresses intermediate K/V information into a fixed-size latent packet; the receiver reads it through intermediate-layer adapters.
4. **C2C / KV baseline**: selected sender K/V pairs are mapped into the receiver architecture and injected at receiver layers.

The fixed main-table model direction is:

- Sender: `Qwen2.5-7B-Instruct`
- Receiver: `Llama-3.1-8B-Instruct`
- Sender layers: `12,16,20,24`
- Receiver layers: `10,18,26`
- Sender and receiver backbones are frozen during CPMB/C2C adapter training.

## 2. Key code map

### Unified main-table experiment suite

- `cpmb/configs/main_table/qwen_llama_v01.json`: dataset paths, task types, fixed model direction, packet dimensions, and retained table values.
- `cpmb/scripts/experiments/qwen_llama_main_table_v01/run.sh`: unified MCQA/Long-QA runner for audit, cache, train, and eval stages.
- `cpmb/scripts/experiments/qwen_llama_main_table_v01/common.sh`: model/path validation and shared environment settings.
- `cpmb/scripts/experiments/qwen_llama_main_table_v01/audit_setup.py`: verifies required model and processed dataset layout.
- `cpmb/scripts/experiments/qwen_llama_main_table_v01/rescore_with_dataset.py`: applies unified Long-QA scoring to saved predictions.
- `cpmb/scripts/experiments/qwen_llama_main_table_v01/collect_results.py`: collects main-table cells.

### CPMB implementation

- `cpmb/src/cpmb/modules/sender_packet_builder.py`: sender layer extraction, candidate scoring, redundancy handling, cross-layer fusion, and packet construction.
- `cpmb/src/cpmb/modules/packet_reader.py`: receiver packet read and injection path.
- `cpmb/src/cpmb/modules/low_rank_packet_adapter.py`: low-rank packet-to-receiver adaptation.
- `cpmb/src/cpmb/models/cpmb_model.py`: end-to-end CPMB sender/receiver composition.
- `cpmb/src/cpmb/train/train_cpmb.py`: CPMB training, CE/KD and checkpoint handling.
- `cpmb/src/cpmb/eval/eval_cpmb.py`: CPMB evaluation and packet perturbation modes.

### C2C implementation

- `cpmb/src/cpmb/models/c2c_factprefix_model.py`: MCQA C2C baseline.
- `cpmb/src/cpmb/train/train_c2c_openbookqa.py`: MCQA option-logprob C2C training.
- `cpmb/src/cpmb/eval/eval_c2c_openbookqa.py`: MCQA option-logprob evaluation.
- `cpmb/src/cpmb/models/c2c_qasper_model.py`: Long-QA C2C model, layer mapping, K/V normalization, answer targets, and communication budgeting.
- `cpmb/src/cpmb/modules/c2c_fuser.py`: legacy low-rank and projector-based K/V fusion modules.
- `cpmb/src/cpmb/train/train_c2c_qasper.py`: Long-QA C2C training with corrected accumulation, scheduler, validation, best checkpoint, gradient clipping, and fusion controls.
- `cpmb/src/cpmb/eval/eval_c2c_qasper.py`: Long-QA C2C generation and metadata export.
- `cpmb/src/cpmb/train/build_c2c_question_kv_cache.py`: sender K/V cache construction.

### Data visibility and scoring

- `cpmb/src/cpmb/data/context_selection.py`: deterministic prefix/relevance context selection without requiring BM25.
- `cpmb/src/cpmb/data/c2c_qasper_prompts.py`: sender context+question and receiver question-only prompt definitions.
- `cpmb/src/cpmb/data/input_builders.py`: No-Comm, Text-Comm, CPMB, and teacher prompt builders.
- `cpmb/src/cpmb/eval/longqa_cleaning.py`: raw, first-line, `c2c_like`, answer-only, and normalized cleaners.
- `cpmb/src/cpmb/eval/metrics.py`: Exact Match and token F1.
- `cpmb/src/cpmb/eval/mcqa_scoring.py`: option-logprob Accuracy.

## 3. Main experiment protocol

### Multiple-choice QA

- Datasets: OpenBookQA, ARC-Challenge, MMLU-Redux.
- Metric: option-logprob **Accuracy**, not F1.
- Shared standard C2C budget: 16 Qwen K/V pairs = 32,768 bf16 bytes.
- CPMB reference budget: 64 slots x 256 dimensions x bf16 = 32,768 bytes.
- Standard fuser rank: 64; batch/accumulation: 1/4; learning rate: `1e-4`; epoch: 1; seed: 42.
- KD weights: OpenBookQA 0.2, ARC-C 0.5, MMLU-Redux 0.2.

### Long QA

- Datasets: HotpotQA-LB (200), MuSiQue-LB (200), Qasper (1,451), and 2Wiki dev random-1000 seed 42.
- Metric: Exact Match and token F1. The current comparable summaries use `c2c_like` as the default cleaner.
- Long-QA CPMB/C2C is trained on Qasper and evaluated cross-dataset.
- Sender sees context and question; receiver sees question only for latent/KV communication.
- The no-BM25 runs truncate/select the first relevant prefix up to 4,096 tokens.

## 4. Verified result files

### 4.1 MCQA retained table and reruns

| Dataset | No-Comm | Text-Comm | CPMB | Initial/light C2C | Standard/current C2C |
|---|---:|---:|---:|---:|---:|
| OpenBookQA | 0.8060 | 0.8520 | 0.8660 | 0.8120 | 0.9140 |
| ARC-C | 0.8283 | 0.8489 | 0.8390 | 0.8189 | 0.8189 |
| MMLU-Redux | 0.6682 | 0.6987 | 0.6987 | 0.6645 | 0.7488 |

The initial OpenBookQA and MMLU C2C cells are lightweight runs: 1,000 training examples, rank 32, eight K/V pairs, 16 KiB payload, gold CE only. ARC-C uses the standard 16-pair/32-KiB setup.

Current controlled follow-ups:

| Dataset/configuration | Accuracy |
|---|---:|
| MMLU C2C-light, 1,100 train samples, rank 32 | 0.6719 |
| ARC-C rank 96, 2 epochs | 0.8644 |
| ARC-C rank 80, 2 epochs | 0.8541 |
| ARC-C rank 64, 2 epochs | 0.8609 |
| ARC-C rank 48, 2 epochs | 0.8704 |
| ARC-C rank 32, 2 epochs | 0.8472 |
| ARC-C rank 24, 2 epochs | 0.8575 |
| ARC-C rank 20, 2 epochs | 0.8506 |
| ARC-C rank 18, 2 epochs | 0.8378 |
| ARC-C rank 16, 2 epochs | 0.8155 |

These rank runs are test-set observations, not a valid test-set selection procedure. A final paper configuration must be selected by validation accuracy under a predeclared protocol.

### 4.2 Long-QA c2c-like EM/F1

The following table reads the top-level `exact_match` and `token_f1` fields from the corresponding `summary.json` files.

| Dataset | No-Comm EM/F1 | Text-Comm EM/F1 | CPMB no-BM25 EM/F1 | C2C p128/12-KV EM/F1 |
|---|---:|---:|---:|---:|
| HotpotQA-LB | 0.0200 / 0.1045 | 0.0050 / 0.1089 | 0.2450 / 0.2978 | 0.2150 / 0.2674 |
| MuSiQue-LB | 0.0050 / 0.0480 | 0.0000 / 0.0815 | 0.0550 / 0.1012 | 0.0700 / 0.1141 |
| Qasper | 0.0007 / 0.0699 | 0.0000 / 0.1510 | 0.1337 / 0.1713 | 0.0786 / 0.1311 |
| 2Wiki | 0.0250 / 0.1313 | 0.0150 / 0.1538 | 0.2240 / 0.2714 | 0.2410 / 0.2752 |

An additional 2Wiki-only C2C run (`245 steps`, projector 76, five K/V pairs) produced `0.1280 / 0.2218` EM/F1.

The C2C p128/12-KV run was trained for one epoch on Qasper, used projector hidden/intermediate dimension 128, 12 K/V pairs, K/V normalization, question-only receiver prompts, EOS-terminated supervised answers, validation-best checkpointing, and prefix-4096 evaluation.

## 5. Ablation experiments

Five ablation families have been used in the project:

1. **Communication budget**: packet slot count and latent dimension.
2. **Loss**: CE, KD, negative sampling, and budget regularization.
3. **Packet semantics**: zero, random, mismatched, same-label mismatched, and hard-negative packets.
4. **Receiver**: injection, gate, memory bus/cross-attention, and injection layers.
5. **Sender extractor**: K relevance, V norm, random selection, redundancy removal, cross-layer fusion, and pooling.

The manuscript-designated key results supplied by the project owner are:

- Budget Full M32/dz256: cleaned F1 `0.2574`; M32/dz128 `0.2404`; M32/dz64 `0.2199`; M16/dz256 `0.2321`; M8/dz256 `0.2175`; M4/dz256 `0.1814`.
- Loss Full: F1 `0.1607`; CE-only `0.1472`; CE+KD `0.1621`; CE+KD+Shuffle-Neg `0.1603`.
- Packet semantics Full: `0.2574`; Zero `0.1270`; Random `0.1269`; Mismatched `0.2548`; Same-label mismatch `0.2518`; Hard negative `0.2564`.
- Receiver Full: `0.2574`; no injection `0.1270`; gate=1 `0.2027`; fixed gate `0.2494`; mean read/no memory bus `0.1120`; only layers 10/18/26: `0.1551/0.1661/0.1262`.
- Sender Full: `0.2570`; K-relevance only `0.2164`; V-norm only `0.2535`; random token `0.2419`; mean pooling `0.0840`; no cross-layer fusion `0.2307`; no redundancy removal `0.2211`; single L16 `0.2543`.

### Provenance warning

The checked-in/raw receiver and sender result tables do not fully match the manuscript-designated values above. For example, the raw receiver table records Only Layer 10 as `0.2720`, while the manuscript-designated value is `0.1551`; the raw sender table also uses an older scoring output. Therefore:

- raw `summary.json` and generated tables are preserved as experimental artifacts;
- manuscript-designated values are documented as owner-approved reporting values;
- they must not be described as direct outputs of the raw files until provenance or rescoring files are added.

## 6. Current stability and fairness fixes

The uncommitted code snapshot includes these material changes:

- EOS is included in Long-QA supervised answer targets.
- CPMB and C2C receiver prompts use compatible answer-only formatting.
- gradient accumulation flushes pending micro-batches correctly;
- linear warmup/decay, gradient clipping, validation and best checkpoints were added;
- optional positive fusion-delta validation prevents publishing a C2C run that does not beat its matched no-fusion control;
- K/V normalization and a projector-style C2C fuser were added;
- sender cache compatibility and prompt metadata are validated;
- context prefix/relevance selection is explicit and tested;
- 2Wiki is correctly labeled as an official-dev random-1000 seed-42 evaluation subset.

## 7. Tests

Relevant tests cover context selection, Long-QA rescoring, C2C stability/projector behavior, EOS answer targets, sender/receiver shapes, and training loss forward paths. Test results should be recorded in the Git commit message or pull request after running the environment test suite.

## 8. Files intentionally excluded from branch 969

- `/root/autodl-tmp/models/**`
- `artifacts/data/**`
- `artifacts/cache/**`
- `*.pt`, `*.pth`, `*.bin`, `*.safetensors`
- raw prediction JSONL files
- training/evaluation logs
- Python bytecode and pytest caches

Only source code, scripts, tests, configuration, concise training metadata, result summaries, result tables, and this document are intended for publication.
