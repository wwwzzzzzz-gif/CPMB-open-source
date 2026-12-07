import json,math,statistics
from pathlib import Path
import numpy as np
r=Path(__file__).resolve().parent;source=r.parent/'arc_token_kd2_3epochs_v1'
rows={name:[json.loads(l) for l in p.read_text().splitlines()] for name,p in {'kd4':r/'formal/cpmb.jsonl','kd2':source/'formal/cpmb.jsonl','no_comm':r/'formal/no_comm.jsonl','full_text':r/'formal/text_comm.jsonl'}.items()}
for name,xs in rows.items():assert len(xs)==1172 and [(x['id'],x['gold']) for x in xs]==[(x['id'],x['gold']) for x in rows['kd4']]
new=json.loads((r/'formal/checkpoints/experiment_setup.json').read_text())['config'];old=json.loads((source/'formal/checkpoints/experiment_setup.json').read_text())['config']
allowed={'kd_weight','kd_lambda_start','kd_lambda_end','experiment_name','output_dir','validation_results_dir'}
diffs={k:{'old':old.get(k),'new':new.get(k)} for k in old.keys()|new.keys() if old.get(k)!=new.get(k)}
assert set(diffs)<=allowed,diffs
assert all(new[k]==4 for k in ['kd_weight','kd_lambda_start','kd_lambda_end']) and new['epochs']==3 and new['seed']==42
report={'configuration_differences':diffs,'results':{name:{'accuracy':statistics.mean(x['pred']==x['gold'] for x in xs),'correct':sum(x['pred']==x['gold'] for x in xs),'total':len(xs)} for name,xs in rows.items()},'training':json.loads((r/'formal/verified.json').read_text()),'scope':'ARC-C accuracy, token KD; same configuration as KD2 except KD4 and run output paths; single seed; validation selects checkpoint; known test set evaluated once for this configuration'}
rng=np.random.default_rng(20261119)
for name in ['kd2','no_comm']:
 d=np.array([int(x['pred']==x['gold'])-int(y['pred']==y['gold']) for x,y in zip(rows['kd4'],rows[name])]);boot=d[rng.integers(0,1172,size=(10000,1172))].mean(1);fixed=int((d>0).sum());harmed=int((d<0).sum());n=fixed+harmed
 report['vs_'+name]={'fixed':fixed,'harmed':harmed,'delta_accuracy':float(d.mean()),'paired_bootstrap_95ci':np.quantile(boot,[.025,.975]).tolist(),'bootstrap_seed':20261119,'resamples':10000,'mcnemar_exact_p':min(1.,2*sum(math.comb(n,k) for k in range(min(fixed,harmed)+1))/(2**n)) if n else 1.}
(r/'final_results.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)
