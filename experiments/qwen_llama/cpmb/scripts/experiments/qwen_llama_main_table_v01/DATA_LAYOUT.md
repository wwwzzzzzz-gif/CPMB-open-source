# Required Local Assets

Models are external assets and must not be committed to Git.

```text
/root/autodl-tmp/models/
  Qwen2.5-7B-Instruct/
    config.json
    tokenizer.json (or tokenizer.model)
    tokenizer_config.json
    model-*.safetensors (or model.safetensors)
  Llama-3.1-8B-Instruct/
    config.json
    tokenizer.json
    tokenizer_config.json
    model-*.safetensors
```

The preferred input is normalized JSONL. Put files under the independent
worktree exactly as follows:

```text
/root/autodl-tmp/CPMB-main-table/artifacts/data/processed/
  openbookqa/additional/
    openbookqa_train.jsonl
    openbookqa_validation.jsonl
    openbookqa_test.jsonl
  arc_challenge/deepseek_fact/
    arc_challenge_train.jsonl
    arc_challenge_validation.jsonl
    arc_challenge_test.jsonl
  mmlu_redux/deepseek_fact/
    mmlu_redux_train.jsonl
    mmlu_redux_validation.jsonl
    mmlu_redux_test.jsonl
  qasper/
    qasper_train.jsonl
    qasper_validation.jsonl
    qasper_test.jsonl
  main_table_longqa/
    hotpotqa_train.jsonl
    hotpotqa_validation.jsonl
    longbench_hotpotqa_test.jsonl
    musique_train.jsonl
    musique_validation.jsonl
    longbench_musique_test.jsonl
    2wiki_train.jsonl
    2wiki_validation.jsonl
    2wiki_test.jsonl
```

Every JSONL record needs `id`, `question`, `context`, and `answer`. Long-QA
evaluation records may additionally contain `answers` as a list of aliases.
MCQA records additionally need `choices` and a gold option letter in `answer`.

The ARC-C and MMLU-Redux C2C runs must use the exact `deepseek_fact1` context
files used by the completed No-Comm/Text-Comm/CPMB runs. Re-generating facts
would make the new C2C scores incomparable. Uploading the already normalized
JSONL files is therefore preferred over uploading raw datasets.

ARC-Challenge uses only records with exactly four choices. The resulting split
sizes are 1,117 train, 295 validation, and 1,165 test. Keep the unfiltered
files under `deepseek_fact/` and place this derived view under
`deepseek_fact_4choice/`.

Long-QA policy in this configuration:

- HotpotQA-LB: ordinary HotpotQA train/validation, LongBench HotpotQA 200 test.
- MuSiQue-LB: ordinary MuSiQue train/validation, LongBench MuSiQue 200 test.
- Qasper: official train/validation/test.
- 2Wiki: 3,000/500 disjoint samples from official train for training/validation.
  official dev is the labeled evaluation split. The official test split has no
  answers and is not used for EM/F1. Evaluation uses 1,000 records sampled
  without replacement from official dev with Python random seed 42. Report
  this row as "2Wiki official dev random 1,000 (seed 42)".

Run the audit after placing the assets:

```bash
cd /root/autodl-tmp/CPMB-main-table
conda activate cpmb
bash cpmb/scripts/experiments/qwen_llama_main_table_v01/run.sh hotpotqa_lb cpmb audit
```

The audit writes `outputs/main_table/qwen_llama_v01/setup_audit.json` and fails
on missing fields, duplicate IDs, or overlap between train/validation/eval.
