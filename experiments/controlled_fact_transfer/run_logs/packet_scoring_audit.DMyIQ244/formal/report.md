# HotpotQA packet scoring audit

500 archived generations per packet condition; teacher-forced answer likelihood on the same 500 questions; direct yes/no scoring on 33 gold yes/no questions.

| Condition | Official clean F1 | Official raw F1 | Raw gold span present | Gold log p/token | Yes/no correct |
|---|---:|---:|---:|---:|---:|
| full | 0.2575 | 0.1017 | 0.2020 | -1.7924 | 20/33 |
| mismatched | 0.2568 | 0.0996 | 0.2020 | -1.7903 | 20/33 |
| same_label_mismatched | 0.2528 | 0.0996 | 0.2020 | -1.7914 | 20/33 |
| hard_negative | 0.2565 | 0.1018 | 0.2020 | -1.7880 | 19/33 |
| zero | 0.1181 | 0.0950 | 0.2020 | -3.0786 | 22/33 |
| random | 0.1184 | 0.0959 | 0.1980 | -3.0739 | 21/33 |
| no_comm | — | — | — | -3.0786 | 22/33 |

Clean extraction follows the existing c2c_like rule; raw scores omit extraction. Lexical gold-span presence is a diagnostic only. Gold likelihood excludes EOS and newline. See the manifest and paired-contrast JSON for the fixed protocol and confidence intervals.
