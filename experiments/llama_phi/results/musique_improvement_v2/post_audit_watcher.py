import json,time,subprocess,os,traceback
from pathlib import Path
r=Path(__file__).resolve().parent;py='/root/autodl-tmp/CPMB_phi/venv/bin/python';env=dict(os.environ,PYTHONPATH='/root/autodl-tmp/CPMB_phi/incoming/src',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
try:
 start=time.time()
 while not (r/'final_results.json').exists():
  if (r/'controller_status').read_text().strip()=='failed':raise RuntimeError('main experiment failed; post audit not run')
  if time.time()-start>6*3600:raise RuntimeError('post audit waiting timeout')
  time.sleep(30)
 winner=json.loads((r/'selection.json').read_text())['selected']
 if winner['name']=='original_adaptation':
  report={'selected':winner,'diagnostic':json.loads((r/'diagnostic_summary.json').read_text()),'note':'baseline selected; existing baseline diagnostics reused'}
 else:
  d=Path(winner['path']);(d/'post_diagnostic').mkdir()
  rt=(d/'runtime.py').read_text();rt=rt[:rt.index('mode=sys.argv.pop(1)')]+"runpy.run_path(str(root/'post_diagnose.py'),run_name='__main__')\n";(d/'post_audit_runtime.py').write_text(rt)
  driver=(r/'diagnose.py').read_text();a=driver.index('# Raw F1');b=driver.index('torch.manual_seed(42)',a);driver=driver[:a]+driver[b:]
  driver=driver.replace("r=Path(__file__).resolve().parent;src=r.parent/'musique_task_adaptation_v1'", "r=Path(__file__).resolve().parent/'post_diagnostic';src=Path("+repr(str(d))+")")
  driver=driver.replace("old=[json.loads(l) for l in (src/'formal/validation/validation_step_4800.jsonl').read_text().splitlines()]", "best_step=int(torch.load(src/'formal/checkpoints/checkpoint_best.pt',map_location='cpu',weights_only=True)['step']);old=[json.loads(l) for l in (src/'formal/validation'/('validation_step_%d.jsonl'%best_step)).read_text().splitlines()]")
  (d/'post_diagnose.py').write_text(driver)
  with (d/'post_audit.log').open('xb') as f:subprocess.run([py,'-Bu',str(d/'post_audit_runtime.py')],env=env,cwd='/root/autodl-tmp/CPMB_phi',stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,check=True)
  report={'selected':winner,'diagnostic':json.loads((d/'post_diagnostic/diagnostic_summary.json').read_text()),'scope':'same 64 validation questions as baseline intervention audit; no further selection based on this post audit'}
 (r/'post_diagnostic_summary.json').write_text(json.dumps(report,indent=2)+'\n');(r/'post_audit_status').write_text('completed\n')
except Exception:
 (r/'post_audit_status').write_text('failed\n');(r/'post_audit_error.txt').write_text(traceback.format_exc());raise
