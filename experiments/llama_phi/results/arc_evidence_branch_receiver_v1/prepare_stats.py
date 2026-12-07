import json,inspect,hashlib
from pathlib import Path
import torch
from cpmb.models.cpmb_model import CPMBModel
from cpmb.data.train_dataset import CPMBTrainDataset,cpmb_collate_fn
root=Path(__file__).resolve().parent
source=Path('/root/autodl-tmp/CPMB_phi/results/arc_challenge_kd05_3epochs_v1')
cfg=json.loads((source/'formal/checkpoints/experiment_setup.json').read_text())['config']
torch.set_grad_enabled(False);torch.manual_seed(42)
args={k:v for k,v in cfg.items() if k in inspect.signature(CPMBModel).parameters};args['packet_cache_dir']=cfg['train_packet_cache_dir']
m=CPMBModel(**args);m.load_trainable_checkpoint(str(source/'formal/checkpoints/checkpoint_best.pt'));m.eval()
ds=CPMBTrainDataset(input_path=cfg['train_input_path'],packet_cache_dir=cfg['train_packet_cache_dir'],require_sender_cache=True);assert len(ds)==1119
rows=[]
for i in range(len(ds)):
 b=cpmb_collate_fn([ds[i]]);z=m.build_packet_batch(b).stacked_packet_tensor.to(torch.bfloat16).float().mean(1)[0].cpu();rows.append(z)
 if (i+1)%100==0:print('stats',i+1,flush=True)
x=torch.stack(rows);mean=x.mean(0);std=x.std(0,unbiased=False)
floor=x.square().mean().sqrt()*0.01;std=std.clamp_min(floor)
torch.save({'mean':mean,'std':std,'count':1119,'std_floor':float(floor),'sample_ids':[s.id for s in ds.samples],'source_checkpoint':str(source/'formal/checkpoints/checkpoint_best.pt'),'packet_precision':'BF16 as in actual reader'},root/'packet_normalization.pt')
(root/'packet_normalization_audit.json').write_text(json.dumps({'count':1119,'source':'training only, no gold answers used','std_floor':float(floor),'mean_norm':float(mean.norm()),'std_mean':float(std.mean()),'clip_range':[-5,5]},indent=2)+'\n')
print('normalization ready')
