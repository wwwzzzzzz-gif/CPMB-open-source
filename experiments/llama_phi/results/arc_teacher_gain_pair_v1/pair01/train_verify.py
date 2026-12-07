import json,sys,math
from pathlib import Path
import torch
r=Path(__file__).resolve().parent;stage=sys.argv[1];d=r/stage;nt,nv,epochs=(16,8,1) if stage=='smoke' else (1119,299,3)
cfg=json.loads((d/'checkpoints/experiment_setup.json').read_text())['config'];assert cfg['seed']==42 and cfg['epochs']==epochs and cfg['kd_weight']==.5 and cfg['learning_rate']==1e-4 and cfg['kd_temperature']==2
val=[json.loads(l) for l in (d/'checkpoints/validation_log.jsonl').read_text().splitlines()];assert all(x['validation_count']==nv for x in val);best=max(val,key=lambda x:x['validation_accuracy'])
final=torch.load(d/'checkpoints/checkpoint_final.pt',map_location='cpu',weights_only=True);ck=torch.load(d/'checkpoints/checkpoint_best.pt',map_location='cpu',weights_only=True);assert final['step']==nt*epochs and final['epoch']==epochs and ck['step']==best['step']
a=json.loads((r/(stage+'.supervision_audit.json')).read_text());assert a['training_forwards']==nt*epochs
rows=[json.loads(l) for l in (d/'paired_supervision_log.jsonl').read_text().splitlines()];assert len(rows)==nt*epochs and all(math.isfinite(x['loss_total']) for x in rows);assert all(x['effective_kd_weight']==(0 if x['teacher_wrong'] else .5) for x in rows);assert all(x['helpful_loss_weight']==(2 if x['teacher_helpful'] else 1) for x in rows)
if a['variant']['pair_weight']>0:assert a['active_pair_batches']>0 and a['gradient_check'] and all(x>0 for x in a['gradient_check'].values())
setup=json.loads((d/'checkpoints/experiment_setup.json').read_text());ps=setup['parameter_summary'];assert ps['sender_backbone_trainable_parameters']==ps['receiver_backbone_trainable_parameters']==0 and ps['packet_encoder_trainable_parameters']>0 and ps['receiver_adapter_trainable_parameters']>0
report={'epochs':epochs,'final_step':final['step'],'best_step':ck['step'],'best_epoch':ck['epoch'],'best_validation_accuracy':best['validation_accuracy'],'variant':a['variant'],'active_pair_batches':a['active_pair_batches'],'helpful_weighted':a['helpful_weighted'],'teacher_wrong_kd_disabled':a['teacher_wrong_kd_disabled'],'gradient_check':a['gradient_check'],'parameter_summary':ps};(d/'train_verified.json').write_text(json.dumps(report,indent=2)+'\n');print(report)
