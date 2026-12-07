import json,sys,math
from pathlib import Path
import torch
r=Path(__file__).resolve().parent;stage=sys.argv[1];d=r/stage;nt,nv,ep=(16,4,1) if stage=='smoke' else (1600,240,3);cfg=json.loads((d/'checkpoints/experiment_setup.json').read_text())['config'];assert cfg['epochs']==ep and cfg['seed']==42 and cfg['learning_rate']==2e-5 and cfg['kd_weight']==.1 and cfg['gradient_accumulation_steps']==8
final=torch.load(d/'checkpoints/checkpoint_final.pt',map_location='cpu',weights_only=True);best=torch.load(d/'checkpoints/checkpoint_best.pt',map_location='cpu',weights_only=True);assert final['step']==nt*ep and final['epoch']==ep
vals=[json.loads(l) for l in (d/'checkpoints/validation_log.jsonl').read_text().splitlines()];assert all(x['validation_count']==nv for x in vals);chosen=max(vals,key=lambda x:x['validation_f1']);assert best['step']==chosen['step'];audit=json.loads((r/(stage+'.intermediate_audit.json')).read_text());assert audit['training_forwards']==nt*ep;logs=[json.loads(l) for l in (d/'step_supervision.jsonl').read_text().splitlines()];assert len(logs)==nt*ep and all(math.isfinite(x['total_loss']) for x in logs)
if audit['aux_weight']>0:assert audit['auxiliary_questions']>0 and all(x>0 for x in audit['gradient_check'].values())
else:assert audit['auxiliary_questions']==0
if stage=='formal' and audit['aux_weight']>0:assert audit['auxiliary_questions']==3*2110
eos=json.loads((r/'train.supervision_audit.json').read_text());assert eos['eos_supervised_rows']==nt*ep+audit['auxiliary_questions'];cache=json.loads((r/'train.fixed_encoder_cache_audit.json').read_text());assert cache['online_builds']==0
ps=json.loads((d/'checkpoints/experiment_setup.json').read_text())['parameter_summary'];assert ps['sender_backbone_trainable_parameters']==ps['receiver_backbone_trainable_parameters']==0
report={'stage':stage,'train_count':nt,'epochs':ep,'minibatches':final['step'],'optimizer_updates':final['step']//8,'best_step':best['step'],'best_validation_f1':chosen['validation_f1'],'intermediate_audit':audit,'supervised_eos_rows':eos['eos_supervised_rows'],'parameters':ps};(d/'verified.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)
