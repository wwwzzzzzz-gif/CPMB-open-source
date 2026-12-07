# Main Experiment C2C Results

Model direction: Qwen2.5-7B-Instruct sender to Llama-3.1-8B-Instruct receiver.
The metric for all three datasets is option-logprob accuracy on the test split.

| Dataset | Correct | Test samples | Accuracy |
| --- | ---: | ---: | ---: |
| OpenBookQA | 406 | 500 | 0.8120 |
| ARC-Challenge | 954 | 1,165 | 0.8189 |
| MMLU-Redux | 717 | 1,079 | 0.6645 |

## Common settings

- Seed: 42
- Sender layers: 12,16,20,24
- Receiver layers: 10,18,26
- Batch size / gradient accumulation: 1 / 4
- Epochs: 1
- Learning rate: 1e-4
- Sender and receiver backbones frozen

## OpenBookQA and MMLU-Redux

These two rows use the lightweight C2C configuration:

- Training samples: 1,000
- Fuser rank: 32
- Communication ratio to CPMB: 0.5
- C2C payload: 8 K/V pairs, 16,384 bf16 bytes
- Objective: gold CE, CE weight 1.0, KD weight 0.0
- Maximum input: OpenBookQA 512, MMLU-Redux 1,024

## ARC-Challenge

ARC-Challenge uses the standard C2C configuration and exactly four-choice
records (1,117 train, 295 validation, 1,165 test):

- Fuser rank: 64
- Communication ratio to CPMB: 1.0
- C2C payload: 16 K/V pairs, 32,768 bf16 bytes
- Objective: CE 1.0 plus receiver-text option KD 0.5
- Maximum input: 1,024
