# MuSiQue official-training-split task adaptation

This is supervised target-task adaptation, distinct from Qasper-only transfer.

- Initialization: Qasper EOS+KD checkpoint, SHA256 b58e813002d984e1a01169d1e55931f95ee7915b2edd20c8fb3c5a14a5b5dfb4.
- Data: deterministic 1,600-example subset of official-format MuSiQue answerable training split; 240 validation examples from the official development split. The existing 200 LongBench test questions remain unchanged.
- Test questions are all mapped to official dev source records; selected train and validation exclude overlapping component IDs. See data_manifest.json.
- Backbone models frozen; jointly adapt sender encoder and Phi memory bus, three epochs, lr2e-5, CE + 0.1 token KD, T2, batch1/accum8, seed42.
- Packet32x256 BF16; sender layers12,16,20,24; receiver10,18,26; t_sel192/t_cand288; EOS supervised; Phi generation stop IDs taken from native generation config.
- Validation checkpoint selection uses max token-F1 over accepted aliases. Final test uses the same alias-aware scoring for all conditions, no prediction-dependent cleanup.
- Baseline predictions are retained from the prior transfer run. Native-chat baseline vs trained CPMB prompt differences remain; the cleanest adaptation comparison is adapted CPMB vs the original Qasper-transfer CPMB.
- One seed, previously inspected 200-question test; this run alone does not establish training-seed robustness or untouched-confirmation generalization.
- Paired bootstrap:10,000 resamples of145 groups connected by shared official component IDs.

Reproduce: `bash /root/autodl-tmp/CPMB_phi/results/musique_task_adaptation_v1/run.sh` in a NEW output directory after changing the root path. The current output is protected by create-only stage directories.

Files: pipeline.log; pipeline_job.json; data_manifest.json; parquet_download_manifest.json; run_provenance.json; formal/checkpoints/validation_log.jsonl; formal/cpmb.jsonl; formal/cpmb.scored.jsonl; final_results.json; RESULTS.md. The latter files are written only after the corresponding stages finish.
