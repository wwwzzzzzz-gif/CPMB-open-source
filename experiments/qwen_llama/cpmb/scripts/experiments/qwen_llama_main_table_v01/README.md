# Qwen Sender -> Llama Receiver Main Table

This suite fills only the missing cells in the main comparison table. Existing
OpenBookQA, ARC-C, and MMLU-Redux No-Comm/Text-Comm/CPMB values are retained in
the result collector; their C2C cells are runnable here.

The runner enforces these semantics:

- Sender: Qwen2.5-7B-Instruct; sees question, choices when present, and context.
- Receiver: Llama-3.1-8B-Instruct.
- No-Comm Receiver sees question/choices only.
- Text-Comm Receiver sees question/choices and context.
- CPMB/C2C Receiver never sees the source context as text.
- Long-QA C2C always uses `receiver_context_mode=question_only`.

Run the setup audit before any training:

```bash
bash cpmb/scripts/experiments/qwen_llama_main_table_v01/run.sh hotpotqa_lb cpmb audit
```

Examples:

```bash
# Fill one MCQA C2C cell.
bash cpmb/scripts/experiments/qwen_llama_main_table_v01/run.sh openbookqa c2c train
bash cpmb/scripts/experiments/qwen_llama_main_table_v01/run.sh openbookqa c2c eval

# Long-QA baselines.
bash cpmb/scripts/experiments/qwen_llama_main_table_v01/run.sh hotpotqa_lb no_comm eval
bash cpmb/scripts/experiments/qwen_llama_main_table_v01/run.sh hotpotqa_lb text_comm eval

# Long-QA CPMB. Build the Qwen sender cache before training.
bash cpmb/scripts/experiments/qwen_llama_main_table_v01/run.sh hotpotqa_lb cpmb cache
bash cpmb/scripts/experiments/qwen_llama_main_table_v01/run.sh hotpotqa_lb cpmb train
bash cpmb/scripts/experiments/qwen_llama_main_table_v01/run.sh hotpotqa_lb cpmb eval

# Long-QA KV-fusion baseline.
bash cpmb/scripts/experiments/qwen_llama_main_table_v01/run.sh hotpotqa_lb c2c cache
bash cpmb/scripts/experiments/qwen_llama_main_table_v01/run.sh hotpotqa_lb c2c train
bash cpmb/scripts/experiments/qwen_llama_main_table_v01/run.sh hotpotqa_lb c2c eval
```

Use `DRY_RUN=1` to inspect a command and `MAX_SAMPLES=50` for an evaluation
smoke test. Do not use `MAX_SAMPLES=all`; omit it for a full run.
