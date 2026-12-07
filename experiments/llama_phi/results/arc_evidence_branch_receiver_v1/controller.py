import json,subprocess,os,time,math,statistics,hashlib
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent
py='/root/autodl-tmp/CPMB_phi/venv/bin/python'
env=dict(os.environ,PYTHONPATH='/root/autodl-tmp/CPMB_phi/cpmb/src',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
def save(name,x):(root/name).write_text(json.dumps(x,indent=2)+'\n')
def status(x):(root/'status').write_text(x+'\n')
def start(name):
 p=root/name
 subprocess.run(['bash','-n',str(p/'run.sh')],check=True)
 log=(p/'run.log').open('xb')
 proc=subprocess.Popen(['bash',str(p/'run.sh')],cwd='/root/autodl-tmp/CPMB_phi',env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 log.close();return proc
def check_finished(name,proc):
 if proc.returncode!=0:raise RuntimeError(name+' failed; see '+str(root/name/'run.log'))
status('preparing_training_packet_stats')
with (root/'prepare_stats.log').open('xb') as f:
 subprocess.run([py,'-Bu',str(root/'prepare_stats.py')],cwd='/root/autodl-tmp/CPMB_phi',env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,check=True)
status('training_control_and_evidence')
p1=start('control');p2=start('evidence');save('training_jobs.json',{'control':p1.pid,'evidence':p2.pid})
while p1.poll() is None or p2.poll() is None:
 if p1.returncode is not None:check_finished('control',p1)
 if p2.returncode is not None:check_finished('evidence',p2)
 time.sleep(15)
check_finished('control',p1);check_finished('evidence',p2)
order=['initial','control','evidence'];ranking=[]
for name in order:
 p=root/name
 v=[json.loads(l) for l in (p/'formal/checkpoints/validation_log.jsonl').read_text().splitlines()]
 best=max(v,key=lambda x:x['validation_accuracy'])
 setup=json.loads((p/'formal/checkpoints/experiment_setup.json').read_text())
 ranking.append({'name':name,'validation_correct':round(best['validation_accuracy']*299),'validation_accuracy':best['validation_accuracy'],'best_step':best['step'],'best_epoch':best['epoch'],'parameter_summary':setup['parameter_summary']})
save('validation_ranking.json',ranking)
recommended=max(enumerate(ranking),key=lambda ix:(ix[1]['validation_correct'],-ix[0]))[1]
save('selection.json',{'recommended_by_validation':recommended,'rule':'highest validation accuracy, ties initial then control then evidence; both new arms will be tested as predeclared controls'})
for name in order:
 status('mechanism_'+name)
 with (root/name/'mechanism.log').open('xb') as f:
  subprocess.run([py,'-Bu',str(root/name/'wrapper.py'),'mechanism'],cwd='/root/autodl-tmp/CPMB_phi',env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,check=True)
for name in ['control','evidence']:
 status('testing_'+name)
 p=root/name
 cmd=[py,'-Bu',str(p/'wrapper.py'),'eval','--device','cuda','--seed','42','--sender_model_name_or_path','/root/autodl-tmp/models/Llama-3.1-8B-Instruct','--receiver_model_name_or_path','/root/autodl-tmp/models/Phi-3.5-mini-instruct','--sender_path','final_v2','--reader_path','final_v2','--sender_layer_indices','12,16,20,24','--receiver_inject_layer_indices','10,18,26','--packet_length','64','--packet_proj_dim','256','--t_sel','64','--t_cand','96','--candidate_pool_mode','auto_band','--selection_window_size','128','--selection_per_window_quota','1','--sender_projection_rank','64','--receiver_projection_rank','64','--receiver_use_token_gate','1','--packet_pooling_mode','low_rank_v1','--max_sender_input_length','1024','--checkpoint_path',str(p/'formal/checkpoints/checkpoint_best.pt'),'--use_sender_cache_only','--packet_cache_dir',str(p/'cache/test'),'--mode','cpmb','--scoring_mode','generate','--split','test','--model_name_or_path','/root/autodl-tmp/models/Phi-3.5-mini-instruct','--max_input_length','1024','--max_new_tokens','8','--max_samples','1172','--input_path',str(p/'data/test.jsonl'),'--output_path',str(p/'formal/test_evaluation.jsonl'),'--summary_output_path',str(p/'formal/test_evaluation.summary.json')]
 with (p/'test_evaluation.log').open('xb') as f:
  subprocess.run(cmd,cwd='/root/autodl-tmp/CPMB_phi',env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,check=True)
paths={'initial':root/'initial/formal/cpmb.jsonl','control':root/'control/formal/test_evaluation.jsonl','evidence':root/'evidence/formal/test_evaluation.jsonl','no_comm':root/'initial/formal/no_comm.jsonl','full_text':root/'initial/formal/text_comm.jsonl'}
rows={k:[json.loads(l) for l in p.read_text().splitlines()] for k,p in paths.items()}
for name,xs in rows.items():
 assert len(xs)==1172 and [(x['id'],x['gold']) for x in xs]==[(x['id'],x['gold']) for x in rows['initial']]
report={'validation':ranking,'recommended_by_validation':recommended,'test':{k:{'count':1172,'correct':sum(x['pred']==x['gold'] for x in xs),'accuracy':sum(x['pred']==x['gold'] for x in xs)/1172} for k,xs in rows.items()},'mechanisms':{n:json.loads((root/n/'mechanism_summary.json').read_text()) for n in order},'limitations':'single seed exploratory receiver architecture extension; source encoder frozen and test set previously observed; both new arms reported without test-based retuning'}
rng=np.random.default_rng(20261118)
for name in ['control','initial','no_comm']:
 d=np.array([int(x['pred']==x['gold'])-int(y['pred']==y['gold']) for x,y in zip(rows['evidence'],rows[name])])
 ci=np.quantile(d[rng.integers(0,1172,size=(10000,1172))].mean(1),[.025,.975]).tolist()
 fixed=int((d>0).sum());harmed=int((d<0).sum());n=fixed+harmed
 pval=min(1.,2*sum(math.comb(n,k) for k in range(min(fixed,harmed)+1))/(2**n)) if n else 1.
 report['evidence_vs_'+name]={'fixed':fixed,'harmed':harmed,'delta_accuracy':float(d.mean()),'paired_bootstrap_95pct_ci':ci,'mcnemar_exact_p':pval}
save('summary.json',report);status('completed');print(json.dumps(report,indent=2),flush=True)
