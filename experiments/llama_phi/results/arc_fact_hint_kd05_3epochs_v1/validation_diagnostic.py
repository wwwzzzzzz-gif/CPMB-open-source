import json,statistics,math
from pathlib import Path
from cpmb.data.dataset_loader import load_jsonl_dataset
from cpmb.data.input_builders import build_openbookqa_no_comm_prompt,build_openbookqa_text_comm_prompt
from cpmb.eval.model_wrappers import load_causal_lm,generate_text
from arc_labels import parse_prediction
root=Path(__file__).resolve().parent
source=Path('/root/autodl-tmp/CPMB_phi/results/arc_challenge_kd05_3epochs_v1')
old=load_jsonl_dataset(source/'data/validation.jsonl');new=load_jsonl_dataset(root/'data/validation.jsonl')
assert len(old)==len(new)==299
assert [(s.id,s.question,s.answer) for s in old]==[(s.id,s.question,s.answer) for s in new]
loaded=load_causal_lm('/root/autodl-tmp/models/Phi-3.5-mini-instruct','cuda')
results={};out=root/'validation_diagnostic';out.mkdir()
for name,samples,builder in [('no_comm',old,build_openbookqa_no_comm_prompt),('fact_only',old,build_openbookqa_text_comm_prompt),('fact_hint',new,build_openbookqa_text_comm_prompt)]:
 rows=[]
 with (out/(name+'.jsonl')).open('x') as f:
  for i,s in enumerate(samples,1):
   text=builder(s)
   raw=generate_text(loaded,text,1024,8)
   pred=parse_prediction(raw,{c['label'] for c in s.choices})
   x={'id':s.id,'gold':s.answer,'pred':pred,'raw_output':raw,'correct':pred==s.answer}
   rows.append(x);f.write(json.dumps(x)+'\n');f.flush()
   if i%50==0:print('validation',name,i,flush=True)
 results[name]=rows
summary={name:{'count':299,'correct':sum(x['correct'] for x in rows),'accuracy':sum(x['correct'] for x in rows)/299} for name,rows in results.items()}
for name in ['fact_only','fact_hint']:
 rows=results[name];base=results['no_comm']
 summary[name].update(fixed_vs_no_comm=sum(x['correct'] and not b['correct'] for x,b in zip(rows,base)),harmed_vs_no_comm=sum(not x['correct'] and b['correct'] for x,b in zip(rows,base)))
summary['hint_vs_fact']={'fixed':sum(x['correct'] and not b['correct'] for x,b in zip(results['fact_hint'],results['fact_only'])),'harmed':sum(not x['correct'] and b['correct'] for x,b in zip(results['fact_hint'],results['fact_only']))}
(out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary),flush=True)
# Save validation-only cases for human review. No judge verdict is treated as factual ground truth.
cases=[]
for i,(a,b,n) in enumerate(zip(results['fact_only'],results['fact_hint'],results['no_comm'])):
 if a['correct']!=b['correct'] or (not a['correct'] and n['correct']):
  s=old[i];cases.append({'id':s.id,'question':s.question,'old_fact':s.context,'fact_plus_hint':new[i].context,'gold':s.answer,'fact_prediction':a['pred'],'hint_prediction':b['pred'],'no_comm_prediction':n['pred']})
(out/'review_cases.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in cases))
