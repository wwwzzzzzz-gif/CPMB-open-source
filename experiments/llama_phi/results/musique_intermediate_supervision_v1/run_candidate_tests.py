import os,json,time,subprocess,traceback,statistics
from pathlib import Path
r=Path(__file__).resolve().parent;b=r.parents[1];base=json.loads((r/'base_args.json').read_text());plan=json.loads((r/'candidate_test_plan.json').read_text())['plans'];env=dict(os.environ,PYTHONPATH=str(b/'incoming/src'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false');py=str(b/'venv/bin/python')
try:
 while (r/'status').read_text().strip()!='completed':
  if (r/'status').read_text().strip()=='paused_error':raise RuntimeError('main pipeline failed')
  time.sleep(10)
 while int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip().splitlines()[0])<65000:time.sleep(10)
 jobs={};ps={}
 for name,rec in plan.items():
  d=r/('candidate_'+name);cmd=[py,'-Bu',str(d/'runtime.py'),'eval']+base+['--test_input_path',str(r/name/'data/test.jsonl'),'--max_samples','200','--checkpoint_path',rec['checkpoint'],'--max_new_tokens','64','--output_path',str(d/'predictions.jsonl'),'--summary_output_path',str(d/'raw_summary.json')];f=(d/'run.log').open('xb');p=subprocess.Popen(cmd,cwd=b,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT);f.close();ps[name]=p;jobs[name]={'pid':p.pid,'start':time.time(),'command':cmd};(r/'candidate_test_jobs.json').write_text(json.dumps(jobs,indent=2)+'\n')
 while any(p.poll() is None for p in ps.values()):
  if any(p.poll() not in [None,0] for p in ps.values()):raise RuntimeError('candidate evaluation failed; other preserved')
  time.sleep(10)
 assert all(p.returncode==0 for p in ps.values());(r/'candidate_tests_complete').write_text('completed\n')
except BaseException:(r/'candidate_test_error.txt').write_text(traceback.format_exc());raise
