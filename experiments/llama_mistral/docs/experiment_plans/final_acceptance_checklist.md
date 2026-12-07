# CPMB Final Acceptance Checklist

## 1. 环境前置检查

在 A100/H800 机器上先确认：

- `torch` 和 `transformers` 已安装
- sender / receiver / teacher 模型路径都存在于本地磁盘
- 如果希望强制离线：
  - `HF_HUB_OFFLINE=1`
  - `TRANSFORMERS_OFFLINE=1`

建议先导出：

```bash
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
```

## 2. 必备输入数据

需要这些数据文件已经存在：

- `artifacts/data/truncated/qasper/qasper_train_trunc4096.jsonl`
- `artifacts/data/truncated/qasper/qasper_validation_trunc4096.jsonl`
- `artifacts/data/truncated/qasper/qasper_test_trunc4096.jsonl`

## 3. 必备 cache 目录

sender cache：

- `artifacts/cache/sender_states/qasper_train`
- `artifacts/cache/sender_states/qasper_validation`
- `artifacts/cache/sender_states/qasper_test`

teacher cache：

- `artifacts/cache/teacher_logits/qasper_train`
- `artifacts/cache/teacher_logits/qasper_validation`
- `artifacts/cache/teacher_logits/qasper_test`

## 4. 推荐执行顺序

### 4.1 先跑 CE pipeline

```bash
./cpmb/scripts/experiments/run_full_ce_pipeline.sh \
  /path/to/Llama-3.1-8B-Instruct \
  /path/to/MPT-7B-Instruct2 \
  cpmb_ce
```

### 4.2 再跑 CE+KD pipeline

```bash
./cpmb/scripts/experiments/run_full_ce_kd_pipeline.sh \
  /path/to/Llama-3.1-8B-Instruct \
  /path/to/MPT-7B-Instruct2 \
  /path/to/MPT-7B-Instruct2 \
  cpmb_ce_kd
```

### 4.3 再跑 baseline pipeline

```bash
./cpmb/scripts/experiments/run_full_baseline_pipeline.sh \
  /path/to/MPT-7B-Instruct2 \
  baseline
```

### 4.4 最后汇总

```bash
./cpmb/scripts/eval/summarize_results.sh
```

## 5. 关键输出文件

CE 训练：

- `artifacts/checkpoints/train/cpmb_ce/checkpoint_best.pt`
- `artifacts/checkpoints/train/cpmb_ce/checkpoint_final.pt`
- `artifacts/checkpoints/train/cpmb_ce/train_log.jsonl`
- `artifacts/checkpoints/train/cpmb_ce/validation_log.jsonl`

CE+KD 训练：

- `artifacts/checkpoints/train/cpmb_ce_kd/checkpoint_best.pt`
- `artifacts/checkpoints/train/cpmb_ce_kd/checkpoint_final.pt`

Test eval：

- `artifacts/results/test/cpmb_ce/predictions_summary.json`
- `artifacts/results/test/cpmb_ce_kd/predictions_summary.json`

Baselines：

- `artifacts/results/test/baseline_text_comm/predictions_summary.json`
- `artifacts/results/test/baseline_no_comm/predictions_summary.json`

统一汇总：

- `artifacts/results/final/summary_bundle.json`
- `artifacts/results/final/summary_bundle.csv`

## 6. 正常日志信号

CE / CE+KD 训练正常时应看到：

- `use_sender_cache_only: true`
- `sender_model_loaded: false`
- `sender_backbone_trainable_parameters: 0`
- `receiver_backbone_trainable_parameters: 0`
- 周期性 `train_log.jsonl` 写入
- 如果启用 KD，`kd_loss` 非空且会进入 train log

## 7. 常见问题先检查哪里

### 7.1 训练时仍尝试联网

先检查：

- `HF_HUB_OFFLINE=1`
- `TRANSFORMERS_OFFLINE=1`
- 传入的模型参数是不是本地路径

再检查：

- `cpmb/src/cpmb/eval/model_wrappers.py`
- 对应 launcher 是否传入了本地路径

### 7.2 cache 缺失

先检查：

- sender cache 目录是否和 split 对应
- teacher cache 目录是否和 split 对应
- 训练命令里 `TRAIN_*_CACHE_DIR / VALIDATION_*_CACHE_DIR / TEST_*_CACHE_DIR` 是否混了

### 7.3 checkpoint 过大

先检查：

- `SAVE_OPTIMIZER_STATE`
- 是否误把 smoke 之外的需求改成了保存全量 backbone

正常情况下 checkpoint 不应包含 sender/receiver backbone 全量权重。

### 7.4 KD 训练报 cache 对齐错误

先检查：

- teacher cache 是否由当前版本的 `build_teacher_cache.py` 生成
- sample_id 是否和训练数据完全对应
- train / validation teacher cache 是否串目录

## 8. 最终验收最低通过标准

至少满足：

- CE pipeline 完整跑通
- CE+KD pipeline 完整跑通
- text_comm baseline 跑通
- no_comm baseline 跑通
- 四类 summary 能被汇总器统一读出
- 结果目录和 checkpoint 目录结构清晰，没有混 split / 混实验
