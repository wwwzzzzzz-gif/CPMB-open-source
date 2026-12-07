import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from cpmb.data.input_builders import build_cpmb_receiver_prompt
from cpmb.data.train_dataset import CPMBTrainDataset, cpmb_collate_fn
from cpmb.eval.mcqa_scoring import compute_causal_lm_option_logprobs
from cpmb.train.mcqa_objectives import OPTION_LABELS


def score_options(model, batch, packet_output, max_receiver_input_length):
    reader = model.receiver_packet_reader
    packet = packet_output.stacked_packet_tensor.repeat_interleave(len(OPTION_LABELS), dim=0)
    handles, _, _ = reader._register_hooks(packet)
    try:
        loaded = model.loaded_receiver_model
        prompts = [build_cpmb_receiver_prompt(question) for question in batch.questions]
        scores = compute_causal_lm_option_logprobs(
            model=reader.receiver_model, tokenizer=loaded.tokenizer, device=loaded.device,
            prompts=prompts, max_input_length=max_receiver_input_length,
            option_labels=OPTION_LABELS,
        )
        if not torch.isfinite(scores).all():
            raise RuntimeError("Non-finite option log probability")
        return scores, None, None
    finally:
        for h in handles:
            h.remove()


@torch.no_grad()
def validate(model, input_path, packet_cache_dir, max_samples, max_receiver_input_length,
             output_path, **unused):
    dataset = CPMBTrainDataset(input_path=input_path, packet_cache_dir=packet_cache_dir,
                               require_sender_cache=True, max_samples=max_samples)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=cpmb_collate_fn)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    correct = 0
    seen = set()
    previously_training = model.training
    model.eval()
    try:
        with output_path.open("x", encoding="utf-8") as f:
            for batch in loader:
                sample_id = batch.sample_ids[0]
                gold = batch.answers[0].strip().upper()
                if gold not in OPTION_LABELS or sample_id in seen:
                    raise ValueError(f"Invalid validation row {sample_id}")
                seen.add(sample_id)
                packet_out = model.build_packet_batch(batch)
                scores, _, _ = score_options(model, batch, packet_out, max_receiver_input_length)
                row = scores[0].cpu().tolist()
                pred = OPTION_LABELS[max(range(len(row)), key=row.__getitem__)]
                correct += pred == gold
                f.write(json.dumps(dict(id=sample_id, gold=gold, pred=pred,
                                        option_logprobs=dict(zip(OPTION_LABELS, row)))) + "\n")
    finally:
        model.train(previously_training)
    if len(seen) != max_samples:
        raise RuntimeError(f"Validation expected {max_samples} rows, got {len(seen)}")
    return dict(count=len(seen), accuracy=correct/len(seen), output_path=str(output_path))
