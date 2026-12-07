# Experiment index

Source root: `/root/autodl-tmp/CPMB_phi/results`

## Paper-score provenance

| Score | Task | Evidence | Scope |
|---|---|---|---|
| 0.8880 | OpenBookQA | [summary](snapshot/results/openbookqa_3epochs_v1/cpmb.summary.json) | generated-option accuracy |
| 0.8754 | ARC-C | [summary](snapshot/results/arc_qknorm_pair_followup_v1/continuation/formal/cpmb.summary.json) | normalized sender/reader continuation, target-task training |
| 0.7164 | MMLU-R-Aux | [summary](snapshot/results/mmlu_redux_aux_kd_3epochs_v1/formal/cpmb.summary.json) | token-KD, option-logprob accuracy |
| 0.1738 | Qasper | [verification](snapshot/results/qasper_eos_kd_3epochs_v1/formal/verified.json) | first-line F1; full-output F1 is 0.1743 |
| 0.2050 | 2Wiki | [verification](snapshot/results/2wiki_qasper_eos_kd_transfer_v1/formal/verified.json) | Qasper interface transfer |
| 0.2619 | HotpotQA | [protocol](snapshot/results/hotpotqa_task_adaptation_v1/protocol.json) | target-task adaptation; not Qasper-only transfer |
| 0.1283 | MuSiQue | [report](snapshot/results/musique_intermediate_supervision_v1/complete_experiment_report.json) | intermediate-supervision secondary candidate; original validation rule selected the 0.1077 fallback |

## Experiment directories

Each directory retains its own configuration and available logs/predictions. Do not merge differing prompts, scoring rules or checkpoints into a single claimed protocol.

- `2wiki_qasper_eos_kd_transfer_v1`: [protocol.json](snapshot/results/2wiki_qasper_eos_kd_transfer_v1/protocol.json)
- `arc_challenge_3epochs_v1`: see per-run files
- `arc_challenge_kd03_3epochs_v1`: see per-run files
- `arc_challenge_kd05_3epochs_v1`: see per-run files
- `arc_challenge_kd_3epochs_v1`: see per-run files
- `arc_evidence_branch_receiver_v1`: [protocol.json](snapshot/results/arc_evidence_branch_receiver_v1/protocol.json) · [selection.json](snapshot/results/arc_evidence_branch_receiver_v1/selection.json)
- `arc_fact_hint_kd05_3epochs_v1`: [protocol.json](snapshot/results/arc_fact_hint_kd05_3epochs_v1/protocol.json)
- `arc_kd05_injection_scale_20261118_v1`: [protocol.json](snapshot/results/arc_kd05_injection_scale_20261118_v1/protocol.json) · [selection.json](snapshot/results/arc_kd05_injection_scale_20261118_v1/selection.json)
- `arc_kd05_scale075_test_20261118_v1`: [protocol.json](snapshot/results/arc_kd05_scale075_test_20261118_v1/protocol.json) · [selection.json](snapshot/results/arc_kd05_scale075_test_20261118_v1/selection.json)
- `arc_kd075_injection05_3epochs_v1`: [protocol.json](snapshot/results/arc_kd075_injection05_3epochs_v1/protocol.json)
- `arc_low_lr_validation_search_v1`: [protocol.json](snapshot/results/arc_low_lr_validation_search_v1/protocol.json) · [selection.json](snapshot/results/arc_low_lr_validation_search_v1/selection.json)
- `arc_option_kd05_3epochs_v1`: [protocol.json](snapshot/results/arc_option_kd05_3epochs_v1/protocol.json)
- `arc_pool_contrast_factorial_v1`: [protocol.json](snapshot/results/arc_pool_contrast_factorial_v1/protocol.json) · [selection.json](snapshot/results/arc_pool_contrast_factorial_v1/selection.json)
- `arc_qknorm_pair_followup_v1`: [protocol.json](snapshot/results/arc_qknorm_pair_followup_v1/protocol.json) · [selection.json](snapshot/results/arc_qknorm_pair_followup_v1/selection.json) · [final_results.json](snapshot/results/arc_qknorm_pair_followup_v1/final_results.json)
- `arc_reader_mechanism_kd05_v1`: [protocol.json](snapshot/results/arc_reader_mechanism_kd05_v1/protocol.json)
- `arc_reader_qknorm_v1`: [protocol.json](snapshot/results/arc_reader_qknorm_v1/protocol.json) · [selection.json](snapshot/results/arc_reader_qknorm_v1/selection.json) · [final_results.json](snapshot/results/arc_reader_qknorm_v1/final_results.json)
- `arc_teacher_gain_pair_v1`: [protocol.json](snapshot/results/arc_teacher_gain_pair_v1/protocol.json) · [selection.json](snapshot/results/arc_teacher_gain_pair_v1/selection.json) · [final_results.json](snapshot/results/arc_teacher_gain_pair_v1/final_results.json)
- `arc_token_kd1_3epochs_v1`: [protocol.json](snapshot/results/arc_token_kd1_3epochs_v1/protocol.json)
- `arc_token_kd1_5epochs_v1`: [protocol.json](snapshot/results/arc_token_kd1_5epochs_v1/protocol.json)
- `arc_token_kd2_3epochs_v1`: [protocol.json](snapshot/results/arc_token_kd2_3epochs_v1/protocol.json)
- `arc_token_kd4_3epochs_v1`: [protocol.json](snapshot/results/arc_token_kd4_3epochs_v1/protocol.json) · [final_results.json](snapshot/results/arc_token_kd4_3epochs_v1/final_results.json)
- `c2c_llama_phi_preparation_v1`: [protocol.json](snapshot/results/c2c_llama_phi_preparation_v1/protocol.json) · [final_results.json](snapshot/results/c2c_llama_phi_preparation_v1/final_results.json)
- `c2c_llama_phi_qasper_1epoch_transfer_v1`: [state.json](snapshot/results/c2c_llama_phi_qasper_1epoch_transfer_v1/state.json) · [final_results.json](snapshot/results/c2c_llama_phi_qasper_1epoch_transfer_v1/final_results.json)
- `c2c_llama_phi_qasper_rank26_1epoch_transfer_v1`: [state.json](snapshot/results/c2c_llama_phi_qasper_rank26_1epoch_transfer_v1/state.json) · [final_results.json](snapshot/results/c2c_llama_phi_qasper_rank26_1epoch_transfer_v1/final_results.json)
- `c2c_llama_phi_rank26_fixed_gate_sweep_v1`: [plan.json](snapshot/results/c2c_llama_phi_rank26_fixed_gate_sweep_v1/plan.json) · [state.json](snapshot/results/c2c_llama_phi_rank26_fixed_gate_sweep_v1/state.json) · [final_results.json](snapshot/results/c2c_llama_phi_rank26_fixed_gate_sweep_v1/final_results.json)
- `c2c_llama_phi_rank26_gate0_transfer_v1`: [plan.json](snapshot/results/c2c_llama_phi_rank26_gate0_transfer_v1/plan.json) · [state.json](snapshot/results/c2c_llama_phi_rank26_gate0_transfer_v1/state.json) · [final_results.json](snapshot/results/c2c_llama_phi_rank26_gate0_transfer_v1/final_results.json)
- `c2c_llama_phi_rank26_legacy_prompt_learned_gate_v1`: [plan.json](snapshot/results/c2c_llama_phi_rank26_legacy_prompt_learned_gate_v1/plan.json) · [state.json](snapshot/results/c2c_llama_phi_rank26_legacy_prompt_learned_gate_v1/state.json) · [final_results.json](snapshot/results/c2c_llama_phi_rank26_legacy_prompt_learned_gate_v1/final_results.json)
- `c2c_llama_phi_reduced_ablation_batch_v1`: [plan.json](snapshot/results/c2c_llama_phi_reduced_ablation_batch_v1/plan.json) · [state.json](snapshot/results/c2c_llama_phi_reduced_ablation_batch_v1/state.json) · [final_results.json](snapshot/results/c2c_llama_phi_reduced_ablation_batch_v1/final_results.json)
- `c2c_phi_legacy_eos_kd01_continue3_v1`: [protocol.json](snapshot/results/c2c_phi_legacy_eos_kd01_continue3_v1/protocol.json) · [state.json](snapshot/results/c2c_phi_legacy_eos_kd01_continue3_v1/state.json) · [final_results.json](snapshot/results/c2c_phi_legacy_eos_kd01_continue3_v1/final_results.json)
- `c2c_phi_mcqa_improvements_v1`: [plan.json](snapshot/results/c2c_phi_mcqa_improvements_v1/plan.json) · [state.json](snapshot/results/c2c_phi_mcqa_improvements_v1/state.json) · [final_results.json](snapshot/results/c2c_phi_mcqa_improvements_v1/final_results.json)
- `c2c_phi_mcqa_mechanism_option_scoring_v1`: [state.json](snapshot/results/c2c_phi_mcqa_mechanism_option_scoring_v1/state.json) · [final_results.json](snapshot/results/c2c_phi_mcqa_mechanism_option_scoring_v1/final_results.json)
- `fixed_budget_text_phi_8_16_ablation_v1`: [protocol.json](snapshot/results/fixed_budget_text_phi_8_16_ablation_v1/protocol.json) · [final_results.json](snapshot/results/fixed_budget_text_phi_8_16_ablation_v1/final_results.json)
- `fixed_budget_text_phi_sequential_v1`: [protocol.json](snapshot/results/fixed_budget_text_phi_sequential_v1/protocol.json) · [final_results.json](snapshot/results/fixed_budget_text_phi_sequential_v1/final_results.json)
- `formal_main_v2`: see per-run files
- `hotpotqa_fulltext_seed43_recheck_v1`: [state.json](snapshot/results/hotpotqa_fulltext_seed43_recheck_v1/state.json)
- `hotpotqa_qasper_eos_kd_transfer_chat_v1`: [protocol.json](snapshot/results/hotpotqa_qasper_eos_kd_transfer_chat_v1/protocol.json)
- `hotpotqa_task_adaptation_kd03_5epochs_v1`: [protocol.json](snapshot/results/hotpotqa_task_adaptation_kd03_5epochs_v1/protocol.json)
- `hotpotqa_task_adaptation_v1`: [protocol.json](snapshot/results/hotpotqa_task_adaptation_v1/protocol.json)
- `mcqa_failure_audit_20261118_v1`: see per-run files
- `mcqa_kd_comparison_20261118_v1`: see per-run files
- `mmlu_redux_aux_3epochs_v1`: see per-run files
- `mmlu_redux_aux_kd_3epochs_v1`: see per-run files
- `mmlu_redux_aux_main_v1`: see per-run files
- `musique_evidence_selection_audit_v1`: see per-run files
- `musique_improvement_v2`: [protocol.json](snapshot/results/musique_improvement_v2/protocol.json) · [selection.json](snapshot/results/musique_improvement_v2/selection.json) · [final_results.json](snapshot/results/musique_improvement_v2/final_results.json)
- `musique_intermediate_supervision_v1`: [protocol.json](snapshot/results/musique_intermediate_supervision_v1/protocol.json) · [selection.json](snapshot/results/musique_intermediate_supervision_v1/selection.json) · [final_results.json](snapshot/results/musique_intermediate_supervision_v1/final_results.json) · [complete_experiment_report.json](snapshot/results/musique_intermediate_supervision_v1/complete_experiment_report.json)
- `musique_length_matched_v1`: [protocol.json](snapshot/results/musique_length_matched_v1/protocol.json) · [selection.json](snapshot/results/musique_length_matched_v1/selection.json) · [final_results.json](snapshot/results/musique_length_matched_v1/final_results.json)
- `musique_mechanism_norm_evidence_v1`: [protocol.json](snapshot/results/musique_mechanism_norm_evidence_v1/protocol.json) · [selection.json](snapshot/results/musique_mechanism_norm_evidence_v1/selection.json) · [final_results.json](snapshot/results/musique_mechanism_norm_evidence_v1/final_results.json)
- `musique_oracle_support_diagnostic_v1`: [protocol.json](snapshot/results/musique_oracle_support_diagnostic_v1/protocol.json) · [final_results.json](snapshot/results/musique_oracle_support_diagnostic_v1/final_results.json)
- `musique_qasper_eos_kd_transfer_chat_v1`: [protocol.json](snapshot/results/musique_qasper_eos_kd_transfer_chat_v1/protocol.json)
- `musique_selection_v1`: [protocol.json](snapshot/results/musique_selection_v1/protocol.json) · [selection.json](snapshot/results/musique_selection_v1/selection.json) · [final_results.json](snapshot/results/musique_selection_v1/final_results.json)
- `musique_task_adaptation_v1`: [final_results.json](snapshot/results/musique_task_adaptation_v1/final_results.json)
- `openbookqa_3epochs_v1`: see per-run files
- `openbookqa_main_v1`: see per-run files
- `other_datasets_slot_audit_20261118_v1`: see per-run files
- `qasper_eos_kd_3epochs_v1`: see per-run files
- `qasper_full_text_sdpa_v1`: see per-run files
- `qasper_native_teacher_kd01_3epochs_v1`: [protocol.json](snapshot/results/qasper_native_teacher_kd01_3epochs_v1/protocol.json)
- `qasper_output_failure_audit_20261118_v1`: see per-run files
- `qasper_to_hotpot_length_audit_v1`: see per-run files
- `smoke`: see per-run files
- `smoke_main_v2`: see per-run files
