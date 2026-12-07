import sys,json,math
from pathlib import Path
from common import R,make_model,torch
import research_extensions
from cpmb.data.train_dataset import CPMBTrainDataset

def main(ds):
 model,base=make_model(ds);samples=CPMBTrainDataset(R/'data'/ds/'train.jsonl',max_samples=3).samples;model.eval();results={}
 for method in ['baseline','normalize','lexical_positions','option_kd']:
  cfg=json.loads((R/'jobs'/ds/method/'config.json').read_text());model.research_config=cfg['research'];model.c2c_fuser.normalize_kv=cfg['normalize_kv']
  for layer in model.c2c_fuser.layers.values():layer.normalize_kv=cfg['normalize_kv']
  losses=[];norms=[];changed=0
  for s in samples:
   model.zero_grad(set_to_none=True);out=model.forward_option_ce([s]);assert torch.isfinite(out.loss);out.loss.backward();norm=math.sqrt(sum(float(p.grad.float().square().sum()) for p in model.trainable_parameters() if p.grad is not None));assert math.isfinite(norm) and norm>0;losses.append(float(out.loss.detach()));norms.append(norm)
   if method=='option_kd':assert 'loss_kd' in out.metrics and out.metrics['loss_kd']>=-1e-6
   if method=='lexical_positions':
    audit=model._research_selection_audit;changed+=audit['chosen']!=audit['uniform'];assert len(audit['chosen'])==audit['budget']
  if method=='lexical_positions':assert changed>0
  results[method]={'losses':losses,'gradient_norms':norms,'selection_changed_samples':changed}
 assert all(not p.requires_grad for p in model.loaded_receiver_model.model.parameters());assert all(not p.requires_grad for p in model.loaded_sender_model.model.parameters());assert model.get_budget_config()['actual_estimated_comm_bytes_bf16']==32768
 (R/'checks'/(ds+'_pilot.json')).write_text(json.dumps({'passed':True,'no_optimizer_steps':True,'results':results},indent=2));print('PILOT PASSED',ds,flush=True)
if __name__=='__main__':main(sys.argv[1])
