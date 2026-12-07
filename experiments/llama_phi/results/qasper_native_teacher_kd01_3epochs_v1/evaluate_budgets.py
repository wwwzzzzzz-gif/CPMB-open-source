import argparse,inspect,json,statistics,hashlib,gc,importlib,functools,time
from pathlib import Path
from dataclasses import replace
import torch
import cpmb.eval.model_wrappers as wrappers
p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
a=p.parse_args();a.output.mkdir(exist_ok=False)
def status(t):(a.output/'status').write_text(t+'\n')
def save(name,x):(a.output/name).write_text(json.dumps(x,indent=2)+'\n')
original=wrappers.load_causal_lm
def load(name,device='auto'):
 loaded=original(name,device)
 if 'Phi-3.5-mini-instruct' in str(name):
  mod=importlib.import_module(type(loaded.model).__module__)
  for layer in loaded.model.model.layers:layer.self_attn.__class__=mod.Phi3SdpaAttention
  stops=json.loads((Path(name)/'generation_config.json').read_text())['eos_token_id']
  generate=loaded.model.generate
  def stopped(*args,**kw):kw['eos_token_id']=stops;return generate(*args,**kw)
  loaded.model.generate=stopped
 return loaded
wrappers.load_causal_lm=load
from cpmb.models.cpmb_model import CPMBModel
from cpmb.modules.packet_reader import ReceiverPacketReader
from cpmb.eval.eval_cpmb import run_validation
reg=ReceiverPacketReader._register_hooks
ReceiverPacketReader._register_hooks=lambda self,z,*args,**kw:reg(self,z.to(torch.bfloat16),*args,**kw)
torch.set_grad_enabled(False);torch.manual_seed(42)
cfg=json.loads((a.source/'formal/checkpoints/experiment_setup.json').read_text())['config']
checkpoint=a.source/'formal/checkpoints/checkpoint_best.pt'
kwargs={k:v for k,v in cfg.items() if k in inspect.signature(CPMBModel).parameters}
kwargs['packet_cache_dir']=cfg['validation_packet_cache_dir'];kwargs['use_sender_cache_only']=True
model=CPMBModel(**kwargs);model.load_trainable_checkpoint(str(checkpoint));model.eval()
result=[]
for selected,candidates in [(192,288),(384,576)]:
 status('validation_'+str(selected))
 selector=model.sender_packet_builder.token_selector
 selector.config=replace(selector.config,t_sel=selected,t_cand=candidates)
 summary=run_validation(model=model,input_path=cfg['validation_input_path'],packet_cache_dir=cfg['validation_packet_cache_dir'],max_samples=200,max_receiver_input_length=4096,max_new_tokens=64,output_path=a.output/('validation_'+str(selected)+'.jsonl'))
 rows=[json.loads(l) for l in (a.output/('validation_'+str(selected)+'.jsonl')).read_text().splitlines()]
 assert len(rows)==200
 assert all(x['selected_token_count']==selected for x in rows)
 result.append({'t_sel':selected,'t_cand':candidates,'count':200,'f1':statistics.mean(x['f1'] for x in rows),'exact_match':statistics.mean(x['exact_match'] for x in rows)})
 save('validation_results.json',result)
 # Verify reproduction of the original selected checkpoint before trusting a larger budget.
 if selected==192:
  old=[json.loads(l) for l in (a.source/'formal/checkpoints/validation_log.jsonl').read_text().splitlines()]
  recorded=max(old,key=lambda x:x['validation_f1'])['validation_f1']
  assert abs(result[-1]['f1']-recorded)<1e-8,(result[-1]['f1'],recorded)
best=max(result,key=lambda x:(x['f1'],-x['t_sel']))
save('selection.json',{'selected':best,'criterion':'highest Qasper validation F1, ties 192','results':result,'checkpoint':str(checkpoint),'sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest(),'no_target_training':True})
status('target_evaluation')
if best['t_sel']==192 and a.source.name=='qasper_eos_kd_3epochs_v1':
 existing=Path('/root/autodl-tmp/CPMB_phi/results/hotpotqa_qasper_eos_kd_transfer_chat_v1/formal/cpmb.jsonl')
 (a.output/'hotpotqa.jsonl').symlink_to(existing)
 target=[json.loads(l) for l in existing.read_text().splitlines()]
else:
 del model;gc.collect();torch.cuda.empty_cache()
 status('waiting_target_memory')
 while torch.cuda.mem_get_info()[0]<56*1024**3:time.sleep(15)
 kwargs['use_sender_cache_only']=False;kwargs['packet_cache_dir']=None
 kwargs['t_sel']=best['t_sel'];kwargs['t_cand']=best['t_cand']
 model=CPMBModel(**kwargs);model.load_trainable_checkpoint(str(checkpoint));model.eval()
 run_validation(model=model,input_path='/root/autodl-tmp/CPMB_phi/results/hotpotqa_qasper_eos_kd_transfer_chat_v1/data.jsonl',packet_cache_dir=None,max_samples=200,max_receiver_input_length=4096,max_new_tokens=64,output_path=a.output/'hotpotqa.jsonl')
 target=[json.loads(l) for l in (a.output/'hotpotqa.jsonl').read_text().splitlines()]
assert len(target)==200 and len({x['id'] for x in target})==200
import numpy as np
basepath=Path('/root/autodl-tmp/CPMB_phi/results/hotpotqa_qasper_eos_kd_transfer_chat_v1/formal/cpmb.jsonl')
base=[json.loads(l) for l in basepath.read_text().splitlines()]
assert [(x['id'],x['gold_answer']) for x in target]==[(x['id'],x['gold_answer']) for x in base]
diff=np.array([x['f1']-b['f1'] for x,b in zip(target,base)])
rng=np.random.default_rng(20261118)
boot=diff[rng.integers(0,200,size=(10000,200))].mean(axis=1)
save('paired_comparison.json',{'baseline_f1':float(np.mean([x['f1'] for x in base])),'delta_f1':float(diff.mean()),'delta_95pct_bootstrap_ci':np.quantile(boot,[.025,.975]).tolist(),'bootstrap_unit':'test question','bootstrap_resamples':10000,'bootstrap_seed':20261118,'training_variability_not_measured':True})
save('summary.json',{'selected':best,'target_count':200,'target_f1':statistics.mean(x['f1'] for x in target),'target_exact_match':statistics.mean(x['exact_match'] for x in target),'training_dataset':'Qasper only','checkpoint':str(checkpoint),'interpretation':'exploratory source-validation-selected transfer; target test was previously observed'})
status('completed');print((a.output/'summary.json').read_text(),flush=True)
