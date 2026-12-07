import json,os,math
from pathlib import Path
from dataclasses import replace
import torch
from cpmb.models.cpmb_model import CPMBModel
from cpmb.data.input_builders import build_cpmb_receiver_prompt
from cpmb.train.mcqa_objectives import compute_option_kd_loss
from option_scoring_grad import compute_causal_lm_option_logprobs
original=CPMBModel.forward
audit={"type":"KL over actual option distribution","temperature":2,"kd_weight":0.5,"gradient_checks":None,"batches":0}
def option_forward(self,*args,**kwargs):
    batch=kwargs["batch"]
    assert len(batch.samples)==1
    kd_weight=float(kwargs["kd_weight"])
    temperature=float(kwargs["kd_temperature"])
    assert kd_weight==0.5 and temperature==2
    ce_kwargs=dict(kwargs)
    ce_kwargs["kd_weight"]=0.0
    ce_kwargs["teacher_topk_batch"]=None
    output=original(self,*args,**ce_kwargs)
    sample=batch.samples[0]
    labels=[c["label"] for c in sample.choices]
    teacher=batch.teacher_option_entries[0]
    if teacher is None or teacher.option_labels!=labels or teacher.gold!=batch.answers[0]:
        raise RuntimeError("Missing or misaligned option teacher")
    z=output.packet_batch.repeat_interleave(len(labels),dim=0)
    handles,_,_=self.receiver_packet_reader._register_hooks(z)
    try:
        loaded=self.loaded_receiver_model
        scores=compute_causal_lm_option_logprobs(
            model=loaded.model,tokenizer=loaded.tokenizer,device=loaded.device,
            prompts=[build_cpmb_receiver_prompt(batch.questions[0])],
            max_input_length=kwargs["max_receiver_input_length"],option_labels=labels)
    finally:
        for h in handles:h.remove()
    if not scores.requires_grad or not torch.isfinite(scores).all():
        raise RuntimeError("Student scores are detached or non-finite")
    teacher_scores=teacher.logits.to(device=scores.device,dtype=scores.dtype).unsqueeze(0)
    kd=compute_option_kd_loss(scores,teacher_scores,temperature)
    if not torch.isfinite(kd):raise RuntimeError("Invalid KD loss")
    if audit["gradient_checks"] is None:
        sender=list(self.sender_packet_builder.trainable_parameters())
        receiver=list(self.receiver_packet_reader.trainable_parameters())
        grads=torch.autograd.grad(kd,sender+receiver,retain_graph=True,allow_unused=True)
        def norm(gs):
            return math.sqrt(sum(float(g.detach().float().square().sum()) for g in gs if g is not None))
        norms={"sender_kd_gradient_norm":norm(grads[:len(sender)]),"receiver_kd_gradient_norm":norm(grads[len(sender):])}
        assert all(math.isfinite(v) and v>0 for v in norms.values()),norms
        audit["gradient_checks"]=norms
        print("[option_kd_gradient_check]",norms,flush=True)
    total=output.loss+kd_weight*kd
    metrics=dict(output.metrics)
    metrics.update(loss_total=float(total.detach()),loss_kd=float(kd.detach()),
                   lambda_kd_current=kd_weight,kd_type="actual_option_distribution",
                   kd_valid_ratio=1.0,kd_skipped_positions=0.0,kd_out_of_range_positions=0.0,
                   kd_effective_positions=1.0,option_count=len(labels),
                   teacher_option_correct=float(teacher.teacher_correct))
    audit["batches"]+=1
    return replace(output,loss=total,kd_loss=kd,metrics=metrics)
CPMBModel.forward=option_forward
def save_audit():
    r=Path(__file__).resolve().parent
    (r/("kd_audit_"+os.environ.get("CPMB_STAGE","unknown")+".json")).write_text(json.dumps(audit,indent=2)+"\n")
