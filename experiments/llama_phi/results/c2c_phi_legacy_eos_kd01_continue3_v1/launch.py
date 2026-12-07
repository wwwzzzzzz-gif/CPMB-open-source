import subprocess,os,json,traceback
from pathlib import Path
R=Path(__file__).resolve().parent;PY='/root/autodl-tmp/CPMB_phi/venv/bin/python'
try:
 with (R/'pilot.log').open('x') as out:
  p=subprocess.Popen([PY,'-u',str(R/'pilot.py')],cwd=R,stdout=out,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,env=dict(os.environ,OMP_NUM_THREADS='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1'));code=p.wait()
 if code or not json.loads((R/'checks/combined_pilot.json').read_text())['passed']:raise RuntimeError('Combined pilot failed; training not started')
 with (R/'run.log').open('x') as out:
  p=subprocess.Popen([PY,'-u',str(R/'run.py')],cwd=R,stdout=out,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL);code=p.wait()
 if code:raise RuntimeError('Training/evaluation queue failed')
except BaseException:
 (R/'launcher_failure.txt').write_text(traceback.format_exc());raise
