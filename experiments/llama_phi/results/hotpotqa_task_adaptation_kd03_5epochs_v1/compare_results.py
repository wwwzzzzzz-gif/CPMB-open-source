import json,statistics
from pathlib import Path
import numpy as np
r=Path(__file__).resolve().parent
paths={'CPMB_KD03_5epochs':r/'formal/cpmb.jsonl','CPMB_KD01_3epochs':Path('/root/autodl-tmp/CPMB_phi/results/hotpotqa_task_adaptation_v1/formal/cpmb.jsonl'),'CPMB_Qasper_transfer':Path('/root/autodl-tmp/CPMB_phi/results/hotpotqa_qasper_eos_kd_transfer_chat_v1/formal/cpmb.jsonl'),'No_Comm':r/'formal/no_comm.jsonl','Full_Text':r/'formal/text_comm.jsonl'}
rows={k:[json.loads(l) for l in p.read_text().splitlines()] for k,p in paths.items()}
new=rows['CPMB_KD03_5epochs'];assert len(new)==200
result={}
for name,xs in rows.items():
 assert [(x['id'],x['gold_answer']) for x in xs]==[(x['id'],x['gold_answer']) for x in new]
 result[name]={'count':len(xs),'f1':statistics.mean(x['f1'] for x in xs),'exact_match':statistics.mean(x['exact_match'] for x in xs),'exact_correct':sum(x['exact_match'] for x in xs)}
d=np.array([x['f1']-y['f1'] for x,y in zip(new,rows['CPMB_KD01_3epochs'])])
rng=np.random.default_rng(20261118);boot=d[rng.integers(0,200,size=(10000,200))].mean(axis=1)
report={'results':result,'vs_previous_adaptation':{'delta_f1':float(d.mean()),'paired_question_bootstrap_95pct_ci':np.quantile(boot,[.025,.975]).tolist(),'resamples':10000,'seed':20261118},'limitations':'single seed, two changed hyperparameters KD and epochs, test previously observed'}
(r/'comparison.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2),flush=True)
