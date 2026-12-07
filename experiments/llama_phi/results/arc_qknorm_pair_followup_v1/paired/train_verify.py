import json,sys,math
from pathlib import Path
import torch
r=Path(__file__).resolve().parent;stage=sys.argv[1];d=r/stage;nt,nv,ne=(16,8,1) if stage=='smoke' else (1119,299,3)
cfg=json.loads((d/'checkpoints/experiment_setup.json').read_text())['config'];assert cfg['epochs']==ne and cfg['seed']==42 and cfg['kd_weight']==.5 and cfg['learning_rate']==2e-5
val=[json.loads(l) for l in (d/'checkpoints/validation_log.jsonl').read_text().splitlines()];assert all(x['validation_count']==nv for x in val);best=max(val,key=lambda x:x['validation_accuracy'])
a=torch.load(d/'checkpoints/checkpoint_best.pt',map_location='cpu',weights_only=True);b=torch.load(d/'checkpoints/checkpoint_final.pt',map_location='cpu',weights_only=True);assert a['step']==best['step'] and b['step']==nt*ne and b['epoch']==ne
assert a['qknorm_variant']==json.loads((r/'variant.json').read_text())
log=[json.loads(l) for l in (d/'checkpoints/train_log.jsonl').read_text().splitlines()];assert log and all(x['lambda_kd_current']==.5 and x['kd_valid_ratio']==1 and math.isfinite(x['loss_total']) for x in log)
audit=json.loads((r/('extension_audit_'+stage+'.json')).read_text());assert audit['batches']==nt*ne and audit['reader_calls']>0
if audit['variant']['token_preserving']:assert audit['token_calls']>0
ps=json.loads((d/'checkpoints/experiment_setup.json').read_text())['parameter_summary'];assert ps['sender_backbone_trainable_parameters']==ps['receiver_backbone_trainable_parameters']==0
sup=json.loads((r/(stage+'.supervision_audit.json')).read_text());assert sup['training_forwards']==nt*ne
if sup['pair_weight']>0:
 assert sup['active_pair_batches']>0 and all(x>0 for x in sup['gradient_check'].values())
 if stage=='formal':assert sup['active_pair_batches']==40*ne
else:assert sup['active_pair_batches']==0
report={'supervision_audit':sup,'epochs':ne,'final_step':b['step'],'best_step':a['step'],'best_epoch':a['epoch'],'best_validation_accuracy':best['validation_accuracy'],'parameter_summary':ps,'variant':audit['variant'],'scale_gradients_first_batch':audit['real_scale_gradients']};(d/'train_verified.json').write_text(json.dumps(report,indent=2)+'\n');print(report)
