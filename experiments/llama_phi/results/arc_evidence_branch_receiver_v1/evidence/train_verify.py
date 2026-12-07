import json,torch
from pathlib import Path
r=Path(__file__).resolve().parent
c=json.loads((r/'formal/checkpoints/experiment_setup.json').read_text())['config']
assert c['epochs']==3 and c['seed']==42 and c['kd_weight']==0.5 and c['learning_rate']==0.00005
x=torch.load(r/'formal/checkpoints/checkpoint_final.pt',map_location='cpu',weights_only=True)
assert x['step']==3357 and x['epoch']==3
setup=json.loads((r/'formal/checkpoints/experiment_setup.json').read_text())
assert setup['parameter_summary']['packet_encoder_trainable_parameters']==0
a=json.loads((r/'extension_audit_formal.json').read_text())
assert a['training_forwards']==3357
if a['variant']['evidence_branch']:assert a['gradient_check']['branch']>0
def tensors(z,p=''):
 if isinstance(z,dict):
  for k,v in z.items():yield from tensors(v,p+'/'+str(k))
 elif torch.is_tensor(z):yield p,z
initial=torch.load(r.parent/'initial_checkpoint.pt',map_location='cpu',weights_only=True)
old=dict(tensors(initial['sender_packet_encoder']));new=dict(tensors(x['sender_packet_encoder']))
assert old.keys()==new.keys() and all(torch.equal(old[k],new[k]) for k in old)
v=[json.loads(l) for l in (r/'formal/checkpoints/validation_log.jsonl').read_text().splitlines()]
assert {1119,2238,3357}.issubset({x['step'] for x in v}) and all(x['validation_count']==299 for x in v)
(r/'training_verified.json').write_text(json.dumps({'epochs':3,'steps':3357,'sender_weights_unchanged':True,'best_validation_accuracy':max(x['validation_accuracy'] for x in v)},indent=2))
