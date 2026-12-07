from pathlib import Path
import json,time,re,statistics,sys
import pyarrow.parquet as pq
from transformers import AutoTokenizer
sys.path.insert(0,'/root/autodl-tmp/CPMB_phi/incoming/src')
from cpmb.modules.sender_packet_builder import fit_sender_prompt_to_budget,compute_sender_prompt_token_spans,build_sender_prompt
out=Path(__file__).resolve().parent;root=out.parent;r=root/'musique_length_matched_v1';tok=AutoTokenizer.from_pretrained('/root/autodl-tmp/models/Llama-3.1-8B-Instruct',local_files_only=True)
gold=[json.loads(l) for l in (r/'data/validation.jsonl').read_text().splitlines()];pred=[json.loads(l) for l in (r/'formal/validation/validation_step_1600.jsonl').read_text().splitlines()];assert [x['id'] for x in gold]==[x['id'] for x in pred]
byid={x['id']:x for x in pq.read_table(root/'musique_task_adaptation_v1/raw/validation.parquet').to_pylist()};rows=[];started=time.time();strip_count=0
p=out/'validation.jsonl'
if p.exists():p.rename(out/('validation.previous_'+str(time.time_ns())+'.jsonl'))
with p.open('x') as f:
 for i,(g,prediction) in enumerate(zip(gold,pred)):
  source=byid[g['metadata']['source_id']];prepared=fit_sender_prompt_to_budget(tokenizer=tok,question=g['question'],context=g['context'],max_input_length=16384);assert not prepared.prompt_was_truncated;ctx=prepared.adjusted_context;assert ctx==g['context'].strip();strip_count+=ctx!=g['context']
  spans=compute_sender_prompt_token_spans(tokenizer=tok,question=g['question'],context=ctx);prompt=build_sender_prompt(g['question'],ctx);enc=tok(prompt,add_special_tokens=False,return_offsets_mapping=True);assert enc['input_ids']==spans.encoded['input_ids'][0].tolist()
  start=prompt.index(ctx);offsets=[(max(0,a-start),max(0,b-start)) for a,b in enc['offset_mapping'][spans.context_token_start:spans.context_token_start+spans.context_token_length]];selected=set(prediction['selected_token_positions']);assert len(selected)==192 and max(selected)<len(offsets)
  def overlap(a,b):return {j for j,(x,y) in enumerate(offsets) if y>a and x<b and y>x}
  ps={x['idx']:x for x in source['paragraphs']};facts=[]
  for d in source['question_decomposition']:
   par=ps[d['paragraph_support_idx']];body=par['title']+'\n'+par['paragraph_text'];occ=list(re.finditer(re.escape(body),ctx));assert occ;ts=set();anssets=[]
   for match in occ:
    a=match.start()+len(par['title'])+1;b=match.end();ts|=overlap(a,b)
    for m in re.finditer(re.escape(d['answer']),par['paragraph_text'],re.I):anssets.append(overlap(a+m.start(),a+m.end()))
   facts.append({'component_id':d['id'],'title':par['title'],'paragraph_tokens':len(ts),'selected_body_tokens':len(ts&selected),'intermediate_answer':d['answer'],'literal_answer_found':bool(anssets),'literal_answer_any_token_selected':any(bool(s&selected) for s in anssets),'literal_answer_all_tokens_selected':any(bool(s) and s<=selected for s in anssets)})
  n=len(offsets);punct=0;header=0;headers=[(m.start(),m.end()) for m in re.finditer(r'(?m)^Passage \d+:\n[^\n]*',ctx)]
  for j in selected:
   a,b=offsets[j];punct+=not bool(re.search(r'\w',ctx[a:b]));header+=any(a<e and b>s for s,e in headers)
  row={'id':g['id'],'context_tokens':n,'first_quarter_fraction':sum(j<n*.25 for j in selected)/192,'first_tenth_fraction':sum(j<n*.1 for j in selected)/192,'punctuation_or_space_fraction':punct/192,'header_or_title_fraction':header/192,'facts':facts,'all_support_paragraphs_touched':all(x['selected_body_tokens']>0 for x in facts),'all_literal_answers_any_selected':all(x['literal_answer_found'] and x['literal_answer_any_token_selected'] for x in facts),'f1':prediction['f1']};rows.append(row);f.write(json.dumps(row)+'\n')
  if (i+1)%80==0:print('AUDIT',i+1,'seconds',round(time.time()-started),flush=True)
facts=[y for x in rows for y in x['facts']];literal=[x for x in facts if x['literal_answer_found']]
summary={'count':len(rows),'scope':'independent synthetic-long validation only; official support annotations are diagnostic, not model inputs or formal retrieval','selected_tokens':192,'mean_context_tokens':statistics.mean(x['context_tokens'] for x in rows),'mean_first_quarter_fraction':statistics.mean(x['first_quarter_fraction'] for x in rows),'mean_first_tenth_fraction':statistics.mean(x['first_tenth_fraction'] for x in rows),'mean_punctuation_space_fraction':statistics.mean(x['punctuation_or_space_fraction'] for x in rows),'mean_header_title_fraction':statistics.mean(x['header_or_title_fraction'] for x in rows),'all_hop_paragraphs_touched_count':sum(x['all_support_paragraphs_touched'] for x in rows),'hop_count':len(facts),'hop_paragraph_touched_count':sum(x['selected_body_tokens']>0 for x in facts),'literal_intermediate_answers_found':len(literal),'literal_answer_any_selected':sum(x['literal_answer_any_token_selected'] for x in literal),'literal_answer_all_tokens_selected':sum(x['literal_answer_all_tokens_selected'] for x in literal),'all_hop_literal_answers_any_selected_count':sum(x['all_literal_answers_any_selected'] for x in rows),'contexts_only_whitespace_stripped':strip_count,'true_context_truncations':0,'caution':'V-cache states are contextual; token overlap is a coverage diagnostic, not proof that a packet lacks or contains a fact.'};(out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print('SUMMARY',json.dumps(summary,indent=2),flush=True)
