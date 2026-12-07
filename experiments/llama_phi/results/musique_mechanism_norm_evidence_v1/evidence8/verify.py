import json,sys,statistics,hashlib
from pathlib import Path
import torch
from cpmb.eval.metrics import compute_token_f1
r=Path(__file__).resolve().parent;stage=sys.argv[1];d=r/stage
nt,nv,ne=(16,4,1) if stage=="smoke" else (1600,240,3)
cfg=json.loads((d/'checkpoints/experiment_setup.json').read_text())['config']
assert cfg['epochs']==ne and cfg['seed']==42 and cfg['kd_weight']==0.1 and cfg['learning_rate']==0.00002
obj=torch.load(d/'checkpoints/checkpoint_final.pt',map_location='cpu',weights_only=True)
assert obj['step']==nt*ne and obj['epoch']==ne
val=[json.loads(l) for l in (d/'checkpoints/validation_log.jsonl').read_text().splitlines()]
assert all(x['validation_count']==nv for x in val)
best=max(val,key=lambda x:x['validation_f1'])
ckpt=torch.load(d/'checkpoints/checkpoint_best.pt',map_location='cpu',weights_only=True)
assert ckpt['step']==best['step']
audit=json.loads((r/'train.supervision_audit.json').read_text())
assert audit['eos_supervised_rows']==nt*ne
log=[json.loads(l) for l in (d/'checkpoints/train_log.jsonl').read_text().splitlines()]
assert all(x.get('kd_valid_ratio')==1 for x in log) and any(x['loss_kd']>0 for x in log)
summary={'stage':stage,'train_count':nt,'epochs':ne,'final_step':obj['step'],'best_step':ckpt['step'],'best_validation_f1':best['validation_f1'],'initialized_from':str(r/'initial_checkpoint.pt')}
pred=d/'cpmb.jsonl'
if pred.exists():
 rows=[json.loads(l) for l in pred.read_text().splitlines()]
 ref=[json.loads(l) for l in (r/'data'/('validation.jsonl' if stage=='smoke' else 'test.jsonl')).read_text().splitlines()]
 count=4 if stage=='smoke' else 200
 assert len(rows)==count and [(x['id'],x['gold_answer']) for x in rows]==[(x['id'],x['answer']) for x in ref[:count]]
 assert all(abs(compute_token_f1(x['prediction'],x['gold_answer'])-x['f1'])<1e-12 for x in rows)
 from cpmb.eval.metrics import score_prediction
 scored=[]
 for x,g in zip(rows,ref[:count]):
  ans=g.get('answers',[g['answer']]);ms=[score_prediction(x['prediction'],a) for a in ans]
  scored.append(dict(x,answers=ans,single_answer_f1=x['f1'],f1=max(m.f1 for m in ms),exact_match=max(m.exact_match for m in ms)))
 (d/'cpmb.scored.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in scored))
 summary.update(test_count=count,f1=statistics.mean(x['f1'] for x in scored),exact_match=statistics.mean(x['exact_match'] for x in scored),scoring='max over accepted answers')
(d/'verified.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary),flush=True)
