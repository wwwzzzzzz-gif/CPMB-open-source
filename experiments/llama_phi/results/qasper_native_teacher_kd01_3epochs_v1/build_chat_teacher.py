import argparse,json,time
from pathlib import Path
import torch
from cpmb.data.dataset_loader import load_jsonl_dataset
from cpmb.data.teacher_cache import TeacherTopKCache,CachedTeacherTopK
from cpmb.data.input_builders import build_cpmb_receiver_prompt
from cpmb.eval.model_wrappers import load_causal_lm
from cpmb.utils.prompt_budgeting import fit_prompt_with_variable_text_to_budget
p=argparse.ArgumentParser()
p.add_argument('--input_path',type=Path,required=True);p.add_argument('--output_dir',type=Path,required=True)
p.add_argument('--teacher_model_name_or_path',required=True);p.add_argument('--device',default='cuda')
p.add_argument('--teacher_max_input_length',type=int,default=32768);p.add_argument('--top_k',type=int,default=64)
p.add_argument('--teacher_temperature',type=float,default=2);p.add_argument('--max_samples',type=int)
a=p.parse_args();root=Path(__file__).resolve().parent
samples=load_jsonl_dataset(a.input_path)[:a.max_samples]
loaded=load_causal_lm(a.teacher_model_name_or_path,a.device)
tok=loaded.tokenizer;cache=TeacherTopKCache(a.output_dir)
audit={'teacher_template':'native Phi chat + short-answer instruction, matching reported Full-Text','count':len(samples),'completed':0,'exact_student_answer_alignment':True,'kd_on_eos':False,'examples':[]}
started=time.time()
for i,s in enumerate(samples,1):
 if cache.exists(s.id):
  old=cache.load(s.id)
  assert old.metadata.get('native_chat_teacher') and old.metadata.get('answer_ids_aligned')
 else:
  student_prompt=build_cpmb_receiver_prompt(s.question)
  prefix=tok.encode(student_prompt,add_special_tokens=True)
  full=tok.encode(student_prompt+s.answer.strip()+tok.eos_token,add_special_tokens=True)
  assert full[:len(prefix)]==prefix and full[-1]==tok.eos_token_id
  answer_ids=full[len(prefix):-1]
  assert answer_ids,'Empty answer'
  def render(context):
   user="Answer the question with a short answer only. Do not explain or repeat the question.\n\nQuestion:\n"+s.question.strip()+"\n\nContext:\n"+context.strip()
   return tok.apply_chat_template([{'role':'user','content':user}],tokenize=False,add_generation_prompt=True)
  # Reserve answer tokens using the exact student IDs; budget helper may be conservative by BOS.
  adjusted=fit_prompt_with_variable_text_to_budget(build_prompt=render,variable_text=s.context,tokenizer=tok,max_input_length=a.teacher_max_input_length-len(answer_ids),variable_name='context')
  text=render(adjusted.adjusted_variable_text)
  teacher_prefix=tok.encode(text,add_special_tokens=False)
  ids=teacher_prefix+answer_ids
  assert len(ids)<=a.teacher_max_input_length
  inputs=torch.tensor([ids],device=loaded.device)
  with torch.no_grad():out=loaded.model(input_ids=inputs,attention_mask=torch.ones_like(inputs),use_cache=False,return_dict=True)
  positions=torch.arange(len(answer_ids))
  logits=out.logits[0,len(teacher_prefix)-1:len(teacher_prefix)-1+len(answer_ids),:].float()
  values,indices=torch.topk(logits,k=min(a.top_k,logits.shape[-1]),dim=-1)
  record=CachedTeacherTopK(sample_id=s.id,positions=positions,token_ids=indices.cpu().long(),logits=values.cpu().float(),metadata={'native_chat_teacher':True,'answer_ids_aligned':True,'answer_token_ids':answer_ids,'teacher_vocab_size':out.logits.shape[-1],'teacher_tokenizer_vocab_size':tok.vocab_size,'teacher_prompt_token_length':len(teacher_prefix),'teacher_full_token_length':len(ids),'teacher_max_input_length':a.teacher_max_input_length,'prompt_was_truncated':adjusted.prompt_was_truncated,'top_k':a.top_k,'teacher_temperature':a.teacher_temperature,'teacher_model_name_or_path':a.teacher_model_name_or_path})
  cache.save(record);del out,logits,values,indices,inputs
  if len(audit['examples'])<4:audit['examples'].append({'id':s.id,'answer_token_ids':answer_ids,'teacher_prefix_suffix':text[-90:]})
 audit['completed']=i;audit['seconds']=time.time()-started
 if i%10==0 or i==len(samples):
  (root/'chat_teacher_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
  if i%100==0 or i==len(samples):print('teacher',i,len(samples),audit['seconds'],flush=True)
print('teacher complete',flush=True)
