import json,time,random,collections,hashlib,statistics
from pathlib import Path
import torch
from cpmb.data.dataset_loader import load_jsonl_dataset
from cpmb.data.input_builders import build_openbookqa_no_comm_prompt,build_openbookqa_text_comm_prompt,build_openbookqa_text_comm_prompt_from_fields,build_openbookqa_receiver_text,build_openbookqa_sender_text,build_cpmb_receiver_prompt
from cpmb.eval.model_wrappers import load_causal_lm,generate_text
from cpmb.eval.mcqa_scoring import compute_causal_lm_option_logprobs
from arc_labels import parse_prediction
r=Path(__file__).resolve().parent;loaded=load_causal_lm('/root/autodl-tmp/models/Phi-3.5-mini-instruct','cuda');tok=loaded.tokenizer;torch.set_grad_enabled(False);torch.manual_seed(42)
def save(f,x):(r/f).write_text(json.dumps(x,indent=2)+'\n')
def score(prompt,labels):
 pids=tok(prompt,add_special_tokens=True)['input_ids']
 for a in labels:
  full=tok(prompt+a,add_special_tokens=True)['input_ids'];assert full[:len(pids)]==pids and len(full)>len(pids),'option token boundary mismatch'
 ss=compute_causal_lm_option_logprobs(model=loaded.model,tokenizer=tok,device=loaded.device,prompts=[prompt],max_input_length=1024,option_labels=labels)[0].float();assert torch.isfinite(ss).all()
 return ss.cpu().tolist(),torch.softmax(ss/2,dim=-1).cpu().tolist(),labels[int(ss.argmax())]
allstats={};datasets={}
for split,expected in [('train',1119),('validation',299)]:
 samples=load_jsonl_dataset(r/'data'/(split+'.jsonl'));assert len(samples)==expected;datasets[split]=samples;rows=[];start=time.time()
 with (r/'teacher_statistics'/(split+'.jsonl')).open('x') as handle:
  for i,s in enumerate(samples):
   labels=[c['label'] for c in s.choices];q=build_openbookqa_receiver_text(s);assert s.question==q,'student questions differ from teacher receiver text'
   nc=build_openbookqa_no_comm_prompt(s);ft=build_openbookqa_text_comm_prompt(s);assert nc==build_cpmb_receiver_prompt(s.question)
   ns,np,narg=score(nc,labels);fs,fp,farg=score(ft,labels)
   ng=generate_text(loaded,nc,1024,8);fg=generate_text(loaded,ft,1024,8);nparsed=parse_prediction(ng,set(labels));fparsed=parse_prediction(fg,set(labels));gold=s.answer.strip().upper()
   group=('both_correct' if narg==gold else 'gain') if farg==gold else ('harm' if narg==gold else 'both_wrong')
   stable=farg==gold and narg!=gold and fparsed==gold and nparsed!=gold
   row={'id':s.id,'labels':labels,'gold':gold,'nc_scores':ns,'full_scores':fs,'nc_probs_t2':np,'full_probs_t2':fp,'nc_candidate_pred':narg,'full_candidate_pred':farg,'nc_raw':ng,'full_raw':fg,'nc_generated_pred':nparsed,'full_generated_pred':fparsed,'group':group,'helpful':stable,'teacher_wrong':farg!=gold,'teacher_gold_probability_gain_t2':fp[labels.index(gold)]-np[labels.index(gold)],'no_comm_prompt_sha256':hashlib.sha256(nc.encode()).hexdigest(),'full_prompt_sha256':hashlib.sha256(ft.encode()).hexdigest()}
   rows.append(row);handle.write(json.dumps(row)+'\n');handle.flush()
   if (i+1)%100==0 or i+1==expected:save('teacher_statistics/progress.json',{'split':split,'completed':i+1,'total':expected,'seconds':time.time()-start});print('TEACHER_STATS',split,i+1,'seconds',round(time.time()-start),flush=True)
 allstats[split]=rows
summary={}
for split,rows in allstats.items():
 summary[split]={'count':len(rows),'candidate_groups':dict(collections.Counter(x['group'] for x in rows)),'stable_helpful_count':sum(x['helpful'] for x in rows),'teacher_wrong_count':sum(x['teacher_wrong'] for x in rows),'nc_candidate_correct':sum(x['nc_candidate_pred']==x['gold'] for x in rows),'full_candidate_correct':sum(x['full_candidate_pred']==x['gold'] for x in rows),'nc_generated_correct':sum(x['nc_generated_pred']==x['gold'] for x in rows),'full_generated_correct':sum(x['full_generated_pred']==x['gold'] for x in rows)}
save('teacher_statistics/summary.json',summary);print('GAIN_SUMMARY',json.dumps(summary),flush=True)
train=datasets['train'];index={x.id:i for i,x in enumerate(train)};rng=random.Random(4213);pairs={};eligible=[]
for row in allstats['train']:
 if not row['helpful']:continue
 i=index[row['id']];s=train[i];candidates=[];used={i}
 for _ in range(3):
  while True:
   j=rng.randrange(len(train))
   if j not in used and build_openbookqa_sender_text(train[j]).strip()!=build_openbookqa_sender_text(s).strip():break
  used.add(j);donor=train[j];prompt=build_openbookqa_text_comm_prompt_from_fields(receiver_text=build_openbookqa_receiver_text(s),sender_text=build_openbookqa_sender_text(donor));ss,pp,arg=score(prompt,row['labels']);goldidx=row['labels'].index(row['gold']);gain=row['full_probs_t2'][goldidx]-pp[goldidx]
  candidates.append({'donor_id':donor.id,'wrong_scores':ss,'wrong_probs_t2':pp,'wrong_candidate_pred':arg,'gold_probability_drop':gain})
 best=max(candidates,key=lambda x:x['gold_probability_drop']);active=best['gold_probability_drop']>=.05
 pairs[row['id']]={'labels':row['labels'],'teacher_delta_probs_t2':[a-b for a,b in zip(row['full_probs_t2'],best['wrong_probs_t2'])],'active':active,'selected':best,'candidates':candidates}
 if active:eligible.append(row['id'])
save('teacher_statistics/pairs.json',pairs);summary['pairing']={'helpful_questions':len(pairs),'active_pairs':len(eligible),'donor_candidates_per_helpful':3,'temperature':2,'minimum_gold_probability_drop':.05,'donors_from':'training only'};save('teacher_statistics/summary.json',summary)
assert eligible,'No teacher-verified evidence-sensitive pairs; stop rather than train an empty paired objective'
# Technical smoke includes active pairs, but all rows remain ordinary training examples.
active=[x for x in train if x.id in set(eligible)][:4];chosen=active+[x for x in train if x.id not in {s.id for s in active}][:16-len(active)];raw={x['id']:x for x in [json.loads(l) for l in (r/'data/train.jsonl').read_text().splitlines()]};(r/'data/smoke_train.jsonl').write_text(''.join(json.dumps(raw[x.id])+'\n' for x in chosen));save('teacher_statistics/smoke_ids.json',[x.id for x in chosen]);(r/'teacher_stats_ready').write_text('ready\n');print('TEACHER_READY',json.dumps(summary),flush=True)
