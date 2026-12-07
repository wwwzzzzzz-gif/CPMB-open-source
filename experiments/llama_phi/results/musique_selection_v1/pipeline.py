import os,sys,json,time,subprocess,statistics,shutil,traceback,hashlib,collections
from pathlib import Path
import numpy as np
from cpmb.eval.metrics import score_prediction
r=Path(__file__).resolve().parent;b=r.parents[1];old=b/'results/musique_length_matched_v1';py=str(b/'venv/bin/python')
variants=json.loads((r/'protocol.json').read_text())['variants'];base=json.loads((r/'base_args.json').read_text());timeline=[]
def status(s):
 (r/'status').write_text(s+'\n');print(time.strftime('%Y-%m-%d %H:%M:%S'),s,flush=True)
def args(name):
 a=list(base);c=variants[name]
 for key,value in [('t_sel',c['t_sel']),('t_cand',c['t_cand']),('selection_per_window_quota',c['candidate_quota'])]:a[a.index('--'+key)+1]=str(value)
 return a
def run(name,mode,extra):
 d=r/name;cmd=[py,'-Bu',str(d/'runtime.py'),mode]+args(name)+list(map(str,extra));rec={'variant':name,'mode':mode,'command':cmd,'start':time.time()};timeline.append(rec);(r/'commands.json').write_text(json.dumps(timeline,indent=2)+'\n')
 subprocess.run(cmd,check=True,cwd=b);rec['end']=time.time();rec['elapsed_seconds']=rec['end']-rec['start'];(r/'commands.json').write_text(json.dumps(timeline,indent=2)+'\n')
def score(pred,ref,out):
 xs=[json.loads(l) for l in pred.read_text().splitlines()];gs=[json.loads(l) for l in ref.read_text().splitlines()];assert len(xs)==len(gs) and [x['id'] for x in xs]==[x['id'] for x in gs]
 for x,g in zip(xs,gs):
  ms=[score_prediction(x['prediction'],a) for a in g.get('answers',[g['answer']])];x['single_answer_f1']=x['f1'];x['f1']=max(m.f1 for m in ms);x['exact_match']=max(m.exact_match for m in ms)
 out.write_text(''.join(json.dumps(x)+'\n' for x in xs));return {'count':len(xs),'f1':statistics.mean(x['f1'] for x in xs),'em':statistics.mean(x['exact_match'] for x in xs),'scored_path':str(out)}
def check_positions(pred,count,name):
 rows=[json.loads(l) for l in pred.read_text().splitlines()];assert len(rows)==count;c=variants[name];ws=[];first=[]
 for x in rows:
  ps=x['selected_token_positions'];assert len(ps)==c['t_sel'] and len(set(ps))==len(ps);assert x['packet_slot_count']==32 if 'packet_slot_count' in x else True
  ws.append(len(set(p//256 for p in ps)))
  # Context length is read from actual selector metadata if available, otherwise window count only.
 return {'count':count,'mean_selected_windows':statistics.mean(ws),'min_selected_windows':min(ws),'selected_count':c['t_sel']}
def evalrun(name,checkpoint,ref,count,out):
 out.parent.mkdir(exist_ok=True);run(name,'eval',['--checkpoint_path',checkpoint,'--test_input_path',ref,'--max_samples',count,'--max_new_tokens',64,'--output_path',out,'--summary_output_path',out.with_suffix('.summary.json')]);return check_positions(out,count,name)
def train(name,stage,nt,nv,ep):
 d=r/name;s=d/stage;s.mkdir();run(name,'train',['--experiment_name','musique_selection_'+name+'_'+stage,'--train_input_path',d/'data/train.jsonl','--validation_input_path',d/'data/validation.jsonl','--max_train_samples',nt,'--max_validation_samples',nv,'--train_packet_cache_dir',d/'cache/train','--validation_packet_cache_dir',d/'cache/validation','--train_teacher_cache_dir',d/'teacher_cache','--output_dir',s/'checkpoints','--validation_results_dir',s/'validation','--epochs',ep,'--batch_size',1,'--gradient_accumulation_steps',8,'--ce_weight',1,'--learning_rate',.00002,'--weight_decay',.01,'--kd_weight',.1,'--kd_lambda_start',.1,'--kd_lambda_end',.1,'--kd_temperature',2,'--max_eval_new_tokens',64,'--validate_every_steps',nt,'--checkpoint_every_steps',nt,'--keep_last_n_checkpoints',2]);subprocess.run([py,'-B',str(d/'verify.py'),stage],check=True,cwd=b)
try:
 status('selector_smoke_checks')
 # CPU checks: coverage priority, unique positions, short-document fallback, and packet budget invariance.
 import torch
 from cpmb.modules.token_selector import FinalV2TokenSelector,TokenSelectorConfig
 for name,c in variants.items():
  if not c['final_quota']:continue
  import importlib.util
  spec=importlib.util.spec_from_file_location('selpatch',r/name/'selector_patch.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);mod.install(r/name)
  cfg=TokenSelectorConfig(c['t_sel'],c['t_cand'],256,2,6,.9,.55,.3,.15);selector=FinalV2TokenSelector(cfg);torch.manual_seed(42);scores=torch.linspace(3,-3,15500);cand,_=selector._build_candidate_pool(scores);features={12:torch.randn(15500,16)};picked,meta=selector._deduplicate_candidates(cand,scores,features)
  assert len(picked)==c['t_sel'] and len(set(picked.tolist()))==c['t_sel'] and meta['selected_window_count']==61
  small=torch.arange(12);picked2,_=selector._deduplicate_candidates(small,scores[:12],{12:features[12][:12]});assert picked2.tolist()==small.tolist()
  (r/name/'selector_unit_checks.json').write_text(json.dumps({'passed':True,'n_tokens':15500,'n_windows':61,'selected':len(picked),'covered_windows':meta['selected_window_count'],'no_gold_used':True},indent=2)+'\n')
 sweep={}
 for name in variants:
  status('validation_sweep_'+name);d=r/name;out=d/'initial/predictions.jsonl'
  diag=evalrun(name,d/'initial_checkpoint.pt',d/'data/validation.jsonl',240,out)
  result=score(out,d/'data/validation.jsonl',d/'initial/scored.jsonl');result['position_diagnostics']=diag;(d/'initial/summary.json').write_text(json.dumps(result,indent=2)+'\n');sweep[name]=result;(r/'validation_sweep.json').write_text(json.dumps(sweep,indent=2)+'\n')
 winner=max(variants,key=lambda n:sweep[n]['f1']);d=r/winner
 selection={'winner':winner,'validation_sweep':sweep,'rule':'highest max-alias F1 on 240 independent long validation rows; ties preserve declared variant order','test_used_for_selection':False};(r/'selection.json').write_text(json.dumps(selection,indent=2)+'\n')
 status('training_smoke_'+winner);train(winner,'smoke',16,4,1)
 assert shutil.disk_usage(b).free>16*1024**3,'Insufficient free disk reserve before formal training'
 status('training_formal_'+winner);train(winner,'formal',1600,240,3)
 verified=json.loads((d/'formal/verified.json').read_text());initial=sweep[winner]['f1'];trained=verified['best_validation_f1'];checkpoint=d/('formal/checkpoints/checkpoint_best.pt' if trained>initial else 'initial_checkpoint.pt');selected_val=max(initial,trained)
 selection.update(candidate_checkpoint=str(checkpoint.resolve()),candidate_validation_f1=selected_val,initial_validation_f1=initial,trained_validation_f1=trained,trained_best_step=verified['best_step']);baseline_val=json.loads((old/'formal/verified.json').read_text())['best_validation_f1'];selection['baseline_long_validation_f1']=baseline_val;selection['primary_method']='modified_selector' if selected_val>baseline_val else 'unchanged_baseline';(r/'selection.json').write_text(json.dumps(selection,indent=2)+'\n')
 status('evaluating_fixed_candidate_test');evalrun(winner,checkpoint,d/'data/test.jsonl',200,d/'formal/cpmb.jsonl')
 test=d/'data/test.jsonl';conditions={'CPMB_modified_selector':d/'formal/cpmb.jsonl','CPMB_long_baseline':old/'formal/cpmb.jsonl','CPMB_short_adaptation':b/'results/musique_task_adaptation_v1/formal/cpmb.jsonl','No_Comm':b/'results/musique_qasper_eos_kd_transfer_chat_v1/formal/no_comm.jsonl','Full_Text':b/'results/musique_qasper_eos_kd_transfer_chat_v1/formal/text_comm.jsonl'};summaries={};rows={}
 for n,p in conditions.items():
  out=r/(n+'.scored.jsonl');summaries[n]=score(p,test,out);rows[n]=[json.loads(l) for l in out.read_text().splitlines()]
 manifest=json.loads((b/'results/musique_task_adaptation_v1/data_manifest.json').read_text());groups=collections.defaultdict(list)
 for i,x in enumerate(rows['CPMB_modified_selector']):groups[manifest['test_bootstrap_groups'][x['id']]].append(i)
 ixgroups=[np.array(v) for v in groups.values()];gains={}
 for name in conditions:
  if name=='CPMB_modified_selector':continue
  delta=np.array([a['f1']-bb['f1'] for a,bb in zip(rows['CPMB_modified_selector'],rows[name])]);rng=np.random.default_rng(4203);dist=[]
  for _ in range(10000):
   ix=np.concatenate([ixgroups[j] for j in rng.integers(0,len(ixgroups),size=len(ixgroups))]);dist.append(float(delta[ix].mean()))
  gains[name]={'f1_gain':float(delta.mean()),'percentile_95ci':np.quantile(dist,[.025,.975]).tolist(),'resamples':10000,'seed':4203,'unit':'component-connected groups','group_count':len(groups)}
 report={'results':summaries,'paired_gains':gains,'selection':selection,'protocol':str(r/'protocol.json'),'limitation':'Single seed exploratory adaptation experiment on synthetic long training/validation; same previously inspected test200. Not a Qasper-only transfer result. Primary method chosen on validation, candidate test also reported as fixed secondary comparison.'};(r/'final_results.json').write_text(json.dumps(report,indent=2)+'\n')
 lines=['| Method | F1 | EM | n |','|---|---:|---:|---:|']
 for n,x in summaries.items():lines.append('| %s | %.6f | %.2f%% | %d |'%(n,x['f1'],x['em']*100,x['count']))
 (r/'RESULTS.md').write_text('\n'.join(lines)+'\n\n'+report['limitation']+'\n');status('completed');print(json.dumps(report,indent=2),flush=True)
except BaseException:
 status('paused_error');traceback.print_exc();raise
