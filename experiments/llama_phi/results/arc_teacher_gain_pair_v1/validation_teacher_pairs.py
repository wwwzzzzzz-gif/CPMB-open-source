import json
from pathlib import Path
import torch
from cpmb.data.dataset_loader import load_jsonl_dataset
from cpmb.data.input_builders import build_openbookqa_receiver_text,build_openbookqa_sender_text,build_openbookqa_text_comm_prompt_from_fields
from cpmb.eval.model_wrappers import load_causal_lm
from cpmb.eval.mcqa_scoring import compute_causal_lm_option_logprobs
r=Path(__file__).resolve().parent;ds=load_jsonl_dataset(r/'data/validation.jsonl');stats={x['id']:x for x in [json.loads(l) for l in (r/'teacher_statistics/validation.jsonl').read_text().splitlines()]};lm=load_causal_lm('/root/autodl-tmp/models/Phi-3.5-mini-instruct','cuda');torch.set_grad_enabled(False);pairs={}
for i,s in enumerate(ds):
 donor=next(ds[j] for j in list(range(i+1,len(ds)))+list(range(i)) if build_openbookqa_sender_text(ds[j]).strip()!=build_openbookqa_sender_text(s).strip() and ds[j].id!=s.id);row=stats[s.id];prompt=build_openbookqa_text_comm_prompt_from_fields(receiver_text=build_openbookqa_receiver_text(s),sender_text=build_openbookqa_sender_text(donor));ss=compute_causal_lm_option_logprobs(model=lm.model,tokenizer=lm.tokenizer,device=lm.device,prompts=[prompt],max_input_length=1024,option_labels=row['labels'])[0].float();pp=torch.softmax(ss/2,dim=-1).cpu().tolist();pairs[s.id]={'donor_id':donor.id,'labels':row['labels'],'teacher_delta_probs_t2':[a-b for a,b in zip(row['full_probs_t2'],pp)],'wrong_probs_t2':pp,'helpful':row['helpful']}
 if (i+1)%100==0:print('VALIDATION_PAIRS',i+1,flush=True)
(r/'teacher_statistics/validation_pairs.json').write_text(json.dumps(pairs,indent=2)+'\n');print('Validation teacher pairs',len(pairs),flush=True)
