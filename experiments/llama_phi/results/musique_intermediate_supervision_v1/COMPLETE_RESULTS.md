| Method / actual weights | Validation F1 | Test F1 | EM |
|---|---:|---:|---:|
| original_checkpoint | 0.161883 | 0.107704 | 0.0450 |
| continued_new_weights | 0.155281 | 0.110102 | 0.0450 |
| intermediate_new_weights | 0.158260 | 0.128299 | 0.0500 |

Separate fixed secondary tests of each best TRAINED epoch checkpoint, after primary validation rule selected unchanged original checkpoint. Report all candidates; do not choose model based on these test scores. Single seed42,1600train,240val,200test,3extra epochs,CE+0.1KD,aux0.5 on2110nonfinal training subquestions;600matched optimizer updates; more decoder computation and labels in auxiliary arm. No intermediate answers at inference. Not Qasper-only transfer.
