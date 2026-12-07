| Method | Metric | Score | Drop from Full | Packet Source | Interpretation | num_samples | fallback_count |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CPMB-Full | F1 | 0.2578 | 0.0000 | Current sample | 完整 packet 通信。 | 500 | 0 |
| CPMB-Zero | F1 | 0.1270 | 0.1308 | Zero | 无 packet 信息。 | 500 | 0 |
| CPMB-Random | F1 | 0.1270 | 0.1308 | Random | 随机非零 packet，数值尺度匹配。 | 500 | 0 |
| CPMB-Mismatched | F1 | 0.2568 | 0.0011 | Other sample | 其他样本 packet。 | 500 | 0 |
| CPMB-SameLabelMismatch | F1 | 0.2538 | 0.0041 | Same answer / fallback | 同答案字符串 packet；找不到则 fallback。 | 500 | 453 |
| CPMB-HardNegative | F1 | 0.2572 | 0.0006 | Similar question, different answer | 问题相近但答案不同的 packet。 | 500 | 0 |
