| Method | Metric | Score | Drop from Full | Packet Source | Interpretation | num_samples | fallback_count |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CPMB-Full | F1 | 0.4028 | 0.0000 | Current sample | 完整 packet 通信。 | 12 | 0 |
| CPMB-Zero | F1 | 0.1478 | 0.2549 | Zero | 无 packet 信息。 | 12 | 0 |
| CPMB-Random | F1 | 0.1374 | 0.2654 | Random | 随机非零 packet，数值尺度匹配。 | 12 | 0 |
| CPMB-Mismatched | F1 | 0.4028 | 0.0000 | Other sample | 其他样本 packet。 | 12 | 0 |
| CPMB-SameLabelMismatch | F1 | 0.4028 | 0.0000 | Same answer / fallback | 同答案字符串 packet；找不到则 fallback。 | 12 | 10 |
| CPMB-HardNegative | F1 | 0.4028 | 0.0000 | Similar question, different answer | 问题相近但答案不同的 packet。 | 12 | 0 |
