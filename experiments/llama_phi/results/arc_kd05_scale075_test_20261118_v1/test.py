import inspect,json,hashlib,time
from dataclasses import replace
from datetime import datetime
from pathlib import Path
import torch
from cpmb.models.cpmb_model import CPMBModel
from cpmb.modules.packet_reader import ReceiverPacketReader
from cpmb.modules.low_rank_packet_adapter import LowRankPacketAdapter
from cpmb.data.train_dataset import CPMBTrainDataset,cpmb_collate_fn
from cpmb.data.input_builders import build_cpmb_receiver_prompt
from cpmb.eval.model_wrappers import generate_text
from arc_labels import parse_prediction

torch.set_grad_enabled(False)
torch.manual_seed(42)
root=Path(__file__).resolve().parent
source=Path("/root/autodl-tmp/CPMB_phi/results/arc_challenge_kd05_3epochs_v1")
formal=source/"formal"
cfg=json.loads((formal/"checkpoints/experiment_setup.json").read_bytes())["config"]
checkpoint=formal/"checkpoints/checkpoint_best.pt"
scales=[0.75]
def save(name,obj):
    temporary=root/(name+".tmp")
    temporary.write_text(json.dumps(obj,indent=2)+"\n")
    temporary.replace(root/name)
def status(value): (root/"status").write_text(value+"\n")

register=ReceiverPacketReader._register_hooks
ReceiverPacketReader._register_hooks=lambda self,z,*a,**kw:register(self,z.to(torch.bfloat16),*a,**kw)
original_forward=LowRankPacketAdapter.forward
active_scale=1.0
def forward_scaled(self,hidden_states,packet_latents):
    output=original_forward(self,hidden_states,packet_latents)
    if active_scale==1.0: return output
    if active_scale==0.0: updated=hidden_states
    else:
        delta=output.updated_hidden_states.float()-hidden_states.float()
        updated=(hidden_states.float()+active_scale*delta).to(hidden_states.dtype)
    norm=(updated-hidden_states).float().pow(2).mean().sqrt()
    return replace(output,updated_hidden_states=updated,
                   gate_values=None if output.gate_values is None else output.gate_values*active_scale,
                   gate_summary=output.gate_summary*active_scale,
                   injection_norm=norm,injection_hidden_ratio=norm/output.hidden_norm.clamp_min(1e-12))
LowRankPacketAdapter.forward=forward_scaled
status("loading_model")
kwargs={k:v for k,v in cfg.items() if k in inspect.signature(CPMBModel).parameters}
kwargs["packet_cache_dir"]=cfg["validation_packet_cache_dir"]
model=CPMBModel(**kwargs)
model.load_trainable_checkpoint(str(checkpoint));model.eval()
metadata={"checkpoint":str(checkpoint),"checkpoint_sha256":hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
          "scales":scales,"selection_rule":"User-requested exploratory test at fixed scale 0.75, after prior validation selected scale 0.5.",
          "scale_definition":"hidden + scale * (original_updated_hidden - hidden), scale 1 exactly preserves original output",
          "seed":42,"max_new_tokens":8,"decoder":"greedy, original ARC generation settings"}
save("protocol.json",metadata)
selected={"scale":0.75}
selection={"selected_scale":0.75,"selection_basis":"User requested additional exploratory test","prior_validation_selected_scale":0.5}
save("selection.json",selection)
active_scale=selected["scale"]
status("testing_selected_scale")
test=CPMBTrainDataset(input_path=source/"data/test.jsonl",packet_cache_dir=source/"cache/test",require_sender_cache=True)
assert len(test)==1172
rows=[]
with (root/"test_selected.jsonl").open("x") as f:
    for i in range(len(test)):
        batch=cpmb_collate_fn([test[i]])
        packet=model.build_packet_batch(batch)
        predictions,_,_=model.generate(batch,max_receiver_input_length=1024,max_new_tokens=8,packet_output=packet)
        sample=batch.samples[0]
        pred=parse_prediction(predictions[0],{c["label"] for c in sample.choices})
        row={"id":sample.id,"gold":sample.answer,"pred":pred,"raw_output":predictions[0],"scale":active_scale,"correct":pred==sample.answer}
        rows.append(row);f.write(json.dumps(row)+"\n");f.flush()
        if (i+1)%100==0:print("test",i+1,flush=True)
assert len({r["id"] for r in rows})==1172
nc=[json.loads(l) for l in (formal/"no_comm.jsonl").open()]
original=[json.loads(l) for l in (formal/"cpmb.jsonl").open()]
assert [(r["id"],r["gold"]) for r in rows]==[(r["id"],r["gold"]) for r in nc]==[(r["id"],r["gold"]) for r in original]
if active_scale==0:
    assert all(r["pred"]==b["pred"] for r,b in zip(rows,nc))
if active_scale==1:
    assert all(r["pred"]==b["pred"] for r,b in zip(rows,original))
summary={"selected_scale":active_scale,"validation":selection,"test_count":1172,"test_correct":sum(r["correct"] for r in rows),"test_accuracy":sum(r["correct"] for r in rows)/1172,
         "fixed_vs_no_comm":sum(r["correct"] and b["pred"]!=b["gold"] for r,b in zip(rows,nc)),
         "harmed_vs_no_comm":sum(not r["correct"] and b["pred"]==b["gold"] for r,b in zip(rows,nc)),
         "no_comm_correct":sum(b["pred"]==b["gold"] for b in nc),"original_scale1_correct":sum(b["pred"]==b["gold"] for b in original)}
save("summary.json",summary)
status("completed")
print(json.dumps(summary),flush=True)
