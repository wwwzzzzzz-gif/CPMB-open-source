| Method | Metric | Score | Drop from Full | Packet Source | Interpretation | num_samples | fallback_count |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CPMB-Full | F1 | 0.1102 | 0.0000 | Current sample | Uses the current sample's original packet. | 500 | 0 |
| CPMB-Zero | F1 | 0.1039 | 0.0063 | Zero | Uses a zero packet with no semantic content. | 500 | 0 |
| CPMB-Random | F1 | 0.1044 | 0.0059 | Random | Uses RMS-matched random nonzero packet noise. | 500 | 0 |
| CPMB-Mismatched | F1 | 0.1078 | 0.0025 | Other sample | Uses a deterministic non-corresponding sample packet. | 500 | 0 |
| CPMB-SameLabelMismatch | F1 | 0.1077 | 0.0025 | Same answer / fallback | Uses same-answer packet when available; otherwise falls back to mismatched. | 500 | 453 |
| CPMB-HardNegative | F1 | 0.1097 | 0.0005 | Similar question, different answer | Uses a similar-question packet with a different answer. | 500 | 0 |
