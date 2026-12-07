# C2C Llama → Phi 最终结果

完成时间：2026-11-20T18:56:31.907836+08:00

| 数据集 | 指标 | 结果 | 测试题数 |
|---|---|---:|---:|
| OpenBookQA | Accuracy | 0.832000 | 500 |
| ARC-C | Accuracy | 0.858362 | 1172 |
| MMLU-R-Aux | Accuracy | 0.708990 | 1079 |
| Qasper | F1 | 0.052258 | 1451 |
| 2Wiki | F1 | 0.057623 | 200 |
| HotpotQA | F1 | 0.043247 | 200 |
| MuSiQue | F1 | 0.026343 | 200 |
| Transfer Avg. | Mean F1 | 0.042404 | 600 |

Seed 42；训练3轮，按验证集选择checkpoint；后三项使用同一Qasper接口直接迁移。
该结果为项目内C2C-style适配，未匹配全部训练参数/搜索预算。
