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
scales=[0.0,0.25,0.5,0.75,1.0]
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
          "scales":scales,"selection_rule":"Highest accuracy on all 299 validation rows. Ties prefer smaller scale, including zero.",
          "scale_definition":"hidden + scale * (original_updated_hidden - hidden), scale 1 exactly preserves original output",
          "seed":42,"max_new_tokens":8,"decoder":"greedy, original ARC generation settings"}
save("protocol.json",metadata)
status("building_validation_packets")
dataset=CPMBTrainDataset(input_path=cfg["validation_input_path"],packet_cache_dir=cfg["validation_packet_cache_dir"],require_sender_cache=True)
assert len(dataset)==299
batches=[cpmb_collate_fn([dataset[i]]) for i in range(len(dataset))]
packets=[model.build_packet_batch(batch) for batch in batches]
all_results={}
started=time.time()
for scale in scales:
    active_scale=scale
    key=str(scale)
    status("validation_scale_"+key)
    rows=[]
    with (root/f"validation_scale_{key}.jsonl").open("x") as f:
        for i,(batch,packet) in enumerate(zip(batches,packets)):
            predictions,_,_=model.generate(batch,max_receiver_input_length=1024,max_new_tokens=8,packet_output=packet)
            sample=batch.samples[0]
            allowed={c["label"] for c in sample.choices}
            pred=parse_prediction(predictions[0],allowed)
            row={"id":sample.id,"gold":sample.answer,"pred":pred,"raw_output":predictions[0],"scale":scale,"correct":pred==sample.answer}
            rows.append(row);f.write(json.dumps(row)+"\n");f.flush()
            if scale==0 and i<4:
                raw=generate_text(model.loaded_receiver_model,build_cpmb_receiver_prompt(batch.questions[0]),1024,8)
                assert raw==predictions[0],"Scale zero differs from no-bus baseline"
            if (i+1)%50==0:
                print(datetime.now().astimezone().isoformat(),"validation",scale,i+1,flush=True)
    all_results[scale]=rows
    save(f"validation_scale_{key}.summary.json",{"scale":scale,"count":299,"correct":sum(r["correct"] for r in rows),"accuracy":sum(r["correct"] for r in rows)/299})
# Check the unchanged scale reproduces the validation used to select this checkpoint.
old=[json.loads(line) for line in (formal/"validation/validation_step_2238.jsonl").read_text().splitlines()]
new=all_results[1.0]
assert [x["id"] for x in old]==[x["id"] for x in new]
validdata={b.samples[0].id:b.samples[0] for b in batches}
assert all(parse_prediction(x["prediction"],{c["label"] for c in validdata[y["id"]].choices})==y["pred"] for x,y in zip(old,new))
scores=[]
reference=all_results[0.0]
for scale in scales:
    rows=all_results[scale]
    correct=sum(r["correct"] for r in rows)
    scores.append({"scale":scale,"correct":correct,"count":299,"accuracy":correct/299,
                   "fixed_vs_no_bus":sum(r["correct"] and not b["correct"] for r,b in zip(rows,reference)),
                   "harmed_vs_no_bus":sum(not r["correct"] and b["correct"] for r,b in zip(rows,reference))})
selected=max(scores,key=lambda x:(x["correct"],-x["scale"]))
selection={"selected_scale":selected["scale"],"rule":metadata["selection_rule"],"validation_results":scores,"selected_at":datetime.now().astimezone().isoformat(),"seconds":time.time()-started}
save("selection.json",selection)
print("SELECTED",json.dumps(selection),flush=True)
# The test split is accessed only after the validation selection is written.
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
