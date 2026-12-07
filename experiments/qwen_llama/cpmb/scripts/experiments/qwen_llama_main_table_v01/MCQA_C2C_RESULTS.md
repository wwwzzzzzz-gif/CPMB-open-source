# Qwen-Llama MCQA C2C Results

Model direction: Qwen2.5-7B-Instruct sender to Llama-3.1-8B-Instruct receiver.

| Dataset | Test samples | Correct | Accuracy |
| --- | ---: | ---: | ---: |
| OpenBookQA | 500 | 457 | 0.9140 |
| ARC-Challenge (four-choice) | 1,165 | 954 | 0.8189 |
| MMLU-Redux | 1,079 | 808 | 0.7488 |

## Shared configuration

- Seed: 42
- Sender layers: 12,16,20,24
- Receiver layers: 10,18,26
- CPMB-equivalent payload: 64 slots x 256 dimensions x bf16 = 32,768 bytes
- C2C payload: 16 full Qwen K/V pairs = 32,768 bytes
- C2C fuser rank: 64
- Token selection: uniform stride
- Maximum input length: 1,024
- Epochs: 1
- Micro batch / gradient accumulation: 1 / 4
- Learning rate: 1e-4
- CE weight: 1.0
- Teacher: receiver text option logits
- KD weight: OpenBookQA 0.2, ARC-Challenge 0.5, MMLU-Redux 0.2
- Frozen: sender and receiver backbones
- Trainable parameters: 2,574,342
- Metric: option-logprob accuracy

The OpenBookQA KD weight was not recoverable from the earlier CPMB result and
uses the project base value of 0.2. ARC-Challenge and MMLU-Redux use the
provided historical values.

## OpenBookQA controls

| Condition | Accuracy |
| --- | ---: |
| Normal C2C | 0.9140 |
| Shuffled sender fact, seed 42 | 0.8400 |
| Fusion disabled | 0.7700 |

The normal-to-shuffled and normal-to-disabled drops confirm that the result
depends on the sample-matched C2C communication path. The fusion-disabled
score differs from the historical No-Comm value of 0.806, so the old table
columns still need a prompt/scoring provenance audit before claiming a strict
apples-to-apples comparison.
