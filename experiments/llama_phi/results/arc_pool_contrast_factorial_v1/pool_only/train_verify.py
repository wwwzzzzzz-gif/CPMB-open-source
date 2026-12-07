import json,torch
from pathlib import Path
r=Path(__file__).resolve().parent
c=json.loads((r/'formal/checkpoints/experiment_setup.json').read_text())['config']
assert c['epochs']==3 and c['seed']==42 and c['kd_weight']==0.5 and c['learning_rate']==0.0001
x=torch.load(r/'formal/checkpoints/checkpoint_final.pt',map_location='cpu',weights_only=True)
assert x['epoch']==3 and x['step']==3357
v=[json.loads(l) for l in (r/'formal/checkpoints/validation_log.jsonl').read_text().splitlines()]
assert {1119,2238,3357}.issubset({x['step'] for x in v}) and all(x['validation_count']==299 for x in v)
audit=json.loads((r/'extension_audit_formal.json').read_text())
if audit['variant']['contrastive']:assert audit['batches']==3357 and audit['gradient_check']['sender']>0 and audit['gradient_check']['reader']>0
(r/'training_verified.json').write_text(json.dumps({'epochs':3,'batches':3357,'best_validation_accuracy':max(x['validation_accuracy'] for x in v)},indent=2)+'\n')
