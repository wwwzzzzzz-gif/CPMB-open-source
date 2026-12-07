import argparse,json,collections
from pathlib import Path
import torch
from cpmb.data.dataset_loader import load_jsonl_dataset
from cpmb.data.input_builders import build_openbookqa_text_comm_prompt
from cpmb.data.option_teacher_cache import CachedTeacherOptionLogits,TeacherOptionLogitsCache
from cpmb.eval.mcqa_scoring import compute_causal_lm_option_logprobs
from cpmb.eval.model_wrappers import load_causal_lm

p=argparse.ArgumentParser()
p.add_argument("--input",required=True)
p.add_argument("--output",required=True)
a=p.parse_args()
samples=load_jsonl_dataset(a.input)
cache=TeacherOptionLogitsCache(a.output)
loaded=load_causal_lm("/root/autodl-tmp/models/Phi-3.5-mini-instruct","cuda")
counts=collections.Counter()
correct=0
for i,sample in enumerate(samples):
    labels=[c["label"] for c in sample.choices]
    assert len(labels) in (3,4,5) and len(set(labels))==len(labels)
    assert sample.answer in labels
    counts[len(labels)]+=1
    if cache.exists(sample.id):
        record=cache.load(sample.id)
        assert record.option_labels==labels and record.gold==sample.answer
    else:
        logits=compute_causal_lm_option_logprobs(
            model=loaded.model,tokenizer=loaded.tokenizer,device=loaded.device,
            prompts=[build_openbookqa_text_comm_prompt(sample)],max_input_length=1024,
            option_labels=labels)[0].detach().cpu().float()
        assert len(logits)==len(labels) and torch.isfinite(logits).all()
        pred=labels[int(logits.argmax())]
        record=CachedTeacherOptionLogits(
            sample_id=sample.id,gold=sample.answer,option_labels=labels,logits=logits,
            probs=logits.softmax(-1),teacher_pred=pred,teacher_correct=pred==sample.answer,
            metadata={"model":"Phi-3.5-mini-instruct","input":"full auxiliary fact plus question and all actual choices","score":"sum of label continuation log probabilities, no EOS","top_k":None})
        cache.save(record)
    correct+=record.teacher_correct
    if (i+1)%100==0:print("teacher",i+1,len(samples),flush=True)
report={"count":len(samples),"teacher_correct":correct,"teacher_training_accuracy":correct/len(samples),"choice_count_distribution":dict(counts)}
(Path(a.output)/"manifest.json").write_text(json.dumps(report,indent=2)+"\n")
print(json.dumps(report),flush=True)
