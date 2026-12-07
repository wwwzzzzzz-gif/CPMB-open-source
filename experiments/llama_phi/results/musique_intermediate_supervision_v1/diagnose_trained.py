import os,json,time,subprocess,traceback
from pathlib import Path
r=Path(__file__).resolve().parent;b=r.parents[1];env=dict(os.environ,PYTHONPATH=str(b/'incoming/src'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false');result={}
try:
 for name in ['intermediate','continuation']:
  while int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip().splitlines()[0])<35000:time.sleep(10)
  d=r/('trained_diag_'+name)
  with (d/'run.log').open('xb') as f:subprocess.run([str(b/'venv/bin/python'),'-Bu',str(d/'runtime.py'),'diagnose'],cwd=b,env=env,stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,check=True)
  x=json.loads((d/'summary.json').read_text());v=json.loads((r/name/'formal/verified.json').read_text());assert x['count']==240 and abs(x['correct_f1']-v['best_validation_f1'])<1e-10;result[name]={'checkpoint':str((d/'selected_checkpoint.pt').resolve()),'summary':x};(r/'trained_checkpoint_diagnostics.json').write_text(json.dumps(result,indent=2)+'\n')
 (r/'trained_diagnostics_complete').write_text('complete\n')
except BaseException:(r/'trained_diagnostics_error.txt').write_text(traceback.format_exc());raise
