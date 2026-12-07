import os,json,time,subprocess,traceback,math,hashlib
from pathlib import Path
import numpy as np
r=Path(__file__).resolve().parent;project=Path('/root/autodl-tmp/CPMB_phi');base=project/'results/arc_challenge_kd05_3epochs_v1';py=project/'venv/bin/python';env=dict(os.environ,PYTHONPATH=str(project/'cpmb/src'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
def save(f,x):(r/f).write_text(json.dumps(x,indent=2)+'\n')
def status(s):(r/'status').write_text(s+'\n')
def run(cmd,path):
 with path.open('xb') as f:subprocess.run([str(x) for x in cmd],cwd=project,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,check=True)
try:
 names=['reader_only','sender_reader','token_reader'];jobs={};procs={};status('training_three_new_arms')
 for name in names:
  d=r/name;f=(d/'run.log').open('xb');p=subprocess.Popen(['bash',str(d/'run.sh')],cwd=project,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True);f.close();jobs[name]={'pid':p.pid,'started':time.strftime('%F %T %Z')};procs[name]=p;save('training_jobs.json',jobs)
 while any(p.poll() is None for p in procs.values()):
  for name,p in procs.items():
   if p.returncode is not None and p.returncode!=0:raise RuntimeError(name+' failed; other jobs preserved; inspect its run.log')
  time.sleep(15)
 assert all(p.returncode==0 for p in procs.values())
 order=['baseline','sender_only']+names;ranking=[]
 for name in order:
  p=r/name/'formal/checkpoints/validation_log.jsonl';rows=[json.loads(l) for l in p.read_text().splitlines()];best=max(rows,key=lambda x:x['validation_accuracy']);ranking.append({'name':name,'validation_accuracy':best['validation_accuracy'],'correct':round(best['validation_accuracy']*299),'best_step':best['step'],'best_epoch':best['epoch']})
 selected=max(enumerate(ranking),key=lambda it:(it[1]['validation_accuracy'],-it[0]))[1];save('selection.json',{'selected':selected,'validation':ranking,'rule':'highest full299 validation accuracy; tie order baseline, sender-only, reader-only, sender-reader, token-reader; all new arms are predeclared test comparisons','selection_unix':time.time()})
 for name in order:
  status('mechanism_'+name);run([py,'-Bu',r/name/'wrapper.py','mechanism'],r/name/'mechanism.log')
 cfg=json.loads((base/'formal/checkpoints/experiment_setup.json').read_text())['config'];keys=['device','seed','sender_model_name_or_path','receiver_model_name_or_path','sender_path','reader_path','sender_layer_indices','receiver_inject_layer_indices','packet_length','packet_proj_dim','t_sel','t_cand','candidate_pool_mode','candidate_pool_start_ratio','candidate_pool_end_ratio','selection_window_size','selection_per_window_quota','redundancy_radius','tau_red','lambda_v','lambda_q','lambda_r','eta_v','eta_k','eta_d','sender_projection_rank','receiver_projection_rank','receiver_use_token_gate','packet_pooling_mode','max_sender_input_length']
 for name in names:
  status('test_'+name);d=r/name;cmd=[py,'-Bu',d/'wrapper.py','eval']
  for k in keys:
   v=cfg[k];v=','.join(map(str,v)) if isinstance(v,list) else str(int(v)) if isinstance(v,bool) else str(v);cmd+=['--'+k,v]
  cmd+=['--checkpoint_path',d/'formal/checkpoints/checkpoint_best.pt','--use_sender_cache_only','--packet_cache_dir',d/'cache/test','--mode','cpmb','--scoring_mode','generate','--split','test','--model_name_or_path','/root/autodl-tmp/models/Phi-3.5-mini-instruct','--max_input_length','1024','--max_new_tokens','8','--max_samples','1172','--input_path',d/'data/test.jsonl','--output_path',d/'formal/cpmb.jsonl','--summary_output_path',d/'formal/cpmb.summary.json'];save(name+'/test_command.json',[str(x) for x in cmd]);run(cmd,d/'test.log')
 paths={'baseline':base/'formal/cpmb.jsonl','sender_only':r/'sender_only/formal/test_selected.jsonl','no_comm':base/'formal/no_comm.jsonl','full_text':base/'formal/text_comm.jsonl'};paths.update({name:r/name/'formal/cpmb.jsonl' for name in names});rows={k:[json.loads(l) for l in p.read_text().splitlines()] for k,p in paths.items()}
 for name,xs in rows.items():assert len(xs)==1172 and [(x['id'],x['gold']) for x in xs]==[(x['id'],x['gold']) for x in rows['baseline']]
 report={'selection':json.loads((r/'selection.json').read_text()),'test':{k:{'count':1172,'correct':sum(x['pred']==x['gold'] for x in xs),'accuracy':sum(x['pred']==x['gold'] for x in xs)/1172,'source':str(paths[k])} for k,xs in rows.items()},'mechanisms':{n:json.loads((r/n/'mechanism_summary.json').read_text()) for n in order},'scope':'ARC-C generated-option accuracy, single seed architecture modifications, full299 validation selection recorded before1172test; archived baseline and sender-only share1119training,3epochs,seed42,KD0.5,lr1e-4; frozen backbones; no test-based retuning'}
 rng=np.random.default_rng(4215)
 for name,refs in [('reader_only',['baseline','no_comm']),('sender_reader',['sender_only','reader_only','no_comm']),('token_reader',['sender_reader','no_comm'])]:
  for ref in refs:
   delta=np.array([int(x['pred']==x['gold'])-int(y['pred']==y['gold']) for x,y in zip(rows[name],rows[ref])]);boot=delta[rng.integers(0,1172,size=(10000,1172))].mean(1);fixed=int((delta>0).sum());harmed=int((delta<0).sum());n=fixed+harmed;report[name+'_vs_'+ref]={'fixed':fixed,'harmed':harmed,'gain_accuracy':float(delta.mean()),'bootstrap95ci':np.quantile(boot,[.025,.975]).tolist(),'bootstrap_seed':4215,'resamples':10000,'mcnemar_exact_p':min(1.,2*sum(math.comb(n,k) for k in range(min(fixed,harmed)+1))/(2**n)) if n else 1.}
 save('final_results.json',report);status('completed');print(json.dumps(report,indent=2),flush=True)
except Exception:
 status('failed');(r/'error.txt').write_text(traceback.format_exc());raise
