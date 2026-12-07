import json,hashlib,statistics,collections
from pathlib import Path
import numpy as np
from cpmb.eval.metrics import score_prediction
r=Path(__file__).resolve().parent;old=Path('/root/autodl-tmp/CPMB_phi/results/musique_qasper_eos_kd_transfer_chat_v1')
test=[json.loads(l) for l in (r/'data/test.jsonl').read_text().splitlines()];ids=[x['id'] for x in test]
manifest=json.loads(Path('/root/autodl-tmp/CPMB_phi/results/musique_task_adaptation_v1/data_manifest.json').read_text())
selection=json.loads((r/'selection.json').read_text())
if selection['selected']!='long_trained':
 (r/'formal/cpmb.jsonl').symlink_to(Path('/root/autodl-tmp/CPMB_phi/results/musique_task_adaptation_v1/formal/cpmb.jsonl'))
conditions={'CPMB_adapted':r/'formal/cpmb.jsonl','CPMB_original_short_adaptation':Path('/root/autodl-tmp/CPMB_phi/results/musique_task_adaptation_v1/formal/cpmb.jsonl'),'CPMB_Qasper_transfer':old/'formal/cpmb.jsonl','No_Comm':old/'formal/no_comm.jsonl','Full_Text':old/'formal/text_comm.jsonl'}
allrows={};summary={}
for name,p in conditions.items():
 rows=[json.loads(l) for l in p.read_text().splitlines()];assert len(rows)==200 and [x['id'] for x in rows]==ids
 scored=[]
 for x,g in zip(rows,test):
  answers=g.get('answers',[g['answer']]);ms=[score_prediction(x['prediction'],a) for a in answers]
  scored.append(dict(x,answers=answers,single_answer_f1=x['f1'],f1=max(m.f1 for m in ms),exact_match=max(m.exact_match for m in ms)))
 allrows[name]=scored
 summary[name]={'f1':statistics.mean(x['f1'] for x in scored),'exact_match':statistics.mean(x['exact_match'] for x in scored),'exact_count':sum(x['exact_match'] for x in scored),'count':len(rows),'source':str(p)}
 (r/'formal'/f'{name}.scored.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in scored))
groups=collections.defaultdict(list)
for i in ids:groups[manifest['test_bootstrap_groups'][i]].append(ids.index(i))
groupidx=[np.array(v) for v in groups.values()];rng=np.random.default_rng(4203);bootstrap={}
for comparator in ['CPMB_original_short_adaptation','CPMB_Qasper_transfer','No_Comm','Full_Text']:
 delta=np.array([a['f1']-b['f1'] for a,b in zip(allrows['CPMB_adapted'],allrows[comparator])]);dist=[]
 for _ in range(10000):
  ix=np.concatenate([groupidx[j] for j in rng.integers(0,len(groupidx),size=len(groupidx))]);dist.append(float(delta[ix].mean()))
 bootstrap[comparator]={'f1_gain':float(delta.mean()),'percentile_95ci':np.quantile(dist,[.025,.975]).tolist(),'resamples':10000,'rng_seed':4203,'unit':'connected groups sharing mapped official component IDs','group_count':len(groupidx)}
report={'results':summary,'paired_bootstrap_gains':bootstrap,'scoring':'max token F1 and EM over canonical answer and accepted aliases; unchanged original predictions','scope':'1600 synthetic-long official training examples and240 independently constructed synthetic-long validation examples, all base evidence preserved; initial interface from original short MuSiQue adaptation;3extra epochs; online sender; same known200LongBench test; single seed42; length matching does not guarantee full content-distribution matching; no test-based configuration selection.','selection':selection,'checkpoint':str(r/'formal/checkpoints/checkpoint_best.pt') if selection['selected']=='long_trained' else str(r/'initial_checkpoint.pt')}
(r/'final_results.json').write_text(json.dumps(report,indent=2)+'\n')
lines=['| Method | F1 | EM | Count |','|---|---:|---:|---:|']
for k,v in summary.items():lines.append('| %s | %.6f | %.2f%% | %d |'%(k,v['f1'],v['exact_match']*100,v['count']))
(r/'RESULTS.md').write_text('\n'.join(lines)+'\n\n'+report['scope']+'\n');print(json.dumps(report,indent=2),flush=True)
