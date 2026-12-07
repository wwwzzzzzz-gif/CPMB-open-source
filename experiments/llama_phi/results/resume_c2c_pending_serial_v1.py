import subprocess,os
from pathlib import Path
import torch
B=Path('/root/autodl-tmp/CPMB_phi/results')
if not torch.cuda.is_available():raise SystemExit('GPU unavailable. No jobs started; resume prepared.')
for folder,script in [('c2c_phi_legacy_eos_kd01_continue3_v1','run.py'),('c2c_phi_mcqa_improvements_v1','run_sequence.py')]:
 p=B/folder
 with (p/'resumed_supervisor.log').open('x') as out:
  code=subprocess.call(['/root/autodl-tmp/CPMB_phi/venv/bin/python','-u',str(p/script)],cwd=p,stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,env=dict(os.environ,OMP_NUM_THREADS='1'))
 if code:raise SystemExit(folder+' failed '+str(code))
