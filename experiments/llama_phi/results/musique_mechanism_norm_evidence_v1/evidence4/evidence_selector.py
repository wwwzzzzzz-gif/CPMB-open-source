import json,sys,hashlib,contextvars,math
from pathlib import Path
from dataclasses import replace
import numpy as np
import torch
import torch.nn.functional as F
root=Path(__file__).resolve().parent;rankroot=root.parent/'ranker';sys.path.insert(0,str(rankroot))
from features import paragraphs,matrix
from cpmb.modules.packet_builder import SenderPacketBuilder
from cpmb.modules.token_selector import FinalV2TokenSelector
from cpmb.modules.sender_packet_builder import fit_sender_prompt_to_budget,compute_sender_prompt_token_spans,build_sender_prompt
variant=json.loads((root/'variant.json').read_text());TOPK=variant['evidence_topk'];state=torch.load(rankroot/'model.pt',map_location='cpu',weights_only=True);ranker=torch.nn.Sequential(torch.nn.Linear(16,32),torch.nn.ReLU(),torch.nn.Linear(32,1));ranker.load_state_dict(state['state_dict']);ranker.eval().requires_grad_(False);idf=json.loads((rankroot/'idf.json').read_text());modelhash=hashlib.sha256((rankroot/'model.pt').read_bytes()).hexdigest();current=contextvars.ContextVar('sample_for_evidence');encode_original=SenderPacketBuilder.encode_cached_state
from functools import wraps
@wraps(encode_original)
def encode(self,sample,cached_sender_state):
 assert self.loaded_sender_model is not None;token=current.set((sample,self.loaded_sender_model.tokenizer,self.max_sender_input_length))
 try:return encode_original(self,sample,cached_sender_state)
 finally:current.reset(token)
SenderPacketBuilder.encode_cached_state=encode
select_original=FinalV2TokenSelector.select
@wraps(select_original)
def select(self,cached_sender_state,candidate_layer_indices,device,dtype):
 original=select_original(self,cached_sender_state,candidate_layer_indices,device,dtype);sample,tok,maxlen=current.get();prepared=fit_sender_prompt_to_budget(tokenizer=tok,question=sample.question,context=sample.context,max_input_length=maxlen);ctx=prepared.adjusted_context;ps=paragraphs(ctx);X=matrix(sample.question,ps,idf)
 with torch.no_grad():scores=ranker((torch.from_numpy(X)-state['mean'])/state['std']).squeeze(-1).numpy()
 chosen=np.argsort(-scores,kind='stable')[:TOPK].tolist();spans=compute_sender_prompt_token_spans(tokenizer=tok,question=sample.question,context=ctx);prompt=build_sender_prompt(sample.question,ctx);enc=tok(prompt,add_special_tokens=False,return_offsets_mapping=True);assert enc['input_ids']==spans.encoded['input_ids'][0].tolist();start=prompt.index(ctx);offsets=[(max(0,a-start),max(0,b-start)) for a,b in enc['offset_mapping'][spans.context_token_start:spans.context_token_start+spans.context_token_length]];assert len(offsets)==len(original.aggregate_scores)
 values=original.aggregate_scores.detach().float().cpu().tolist();groups=[]
 for pidx in chosen:
  p=ps[pidx];bs=ctx.find(p['body'],p['start'],p['end']);assert bs>=0;be=bs+len(p['body']);indices=[i for i,(a,b) in enumerate(offsets) if b>bs and a<be and b>a];indices.sort(key=lambda i:(-values[i],i));groups.append(indices)
 candidates=[];seen=set();quota=max(1,self.config.t_cand//len(groups))
 for rank in range(quota):
  for g in groups:
   if rank<len(g) and g[rank] not in seen:candidates.append(g[rank]);seen.add(g[rank])
 allowed=set(i for g in groups for i in g);ordered=sorted(allowed,key=lambda i:(-values[i],i));fallback=False
 for i in ordered:
  if len(candidates)>=self.config.t_cand:break
  if i not in seen:candidates.append(i);seen.add(i)
 if len(candidates)<min(self.config.t_sel,len(values)):
  fallback=True
  for i in sorted(range(len(values)),key=lambda i:(-values[i],i)):
   if len(candidates)>=min(self.config.t_cand,len(values)):break
   if i not in seen:candidates.append(i);seen.add(i)
 candidates=candidates[:self.config.t_cand];candidate_set=set(candidates);reserve=[];quota=max(1,self.config.t_sel//(2*len(groups)))
 for rank in range(quota):
  for g in groups:
   if rank<len(g) and g[rank] in candidate_set and g[rank] not in reserve:reserve.append(g[rank])
 reserve=reserve[:self.config.t_sel];kept=list(reserve);kept_set=set(kept);deferred=[];layers=original.candidate_layer_indices;references={l:F.normalize((cached_sender_state.layer_keys.get(l,cached_sender_state.layer_values[l])).to(device=device,dtype=torch.float32),dim=-1) for l in layers};ordered=sorted(candidates,key=lambda i:(-values[i],i))
 for i in ordered:
  if len(kept)>=self.config.t_sel:break
  if i in kept_set:continue
  ix=torch.tensor(kept,device=device,dtype=torch.long);sim=sum(float((x.index_select(0,ix)@x[i]).max()) for x in references.values())/len(references) if kept else 0
  if sim<=self.config.tau_red:kept.append(i);kept_set.add(i)
  else:deferred.append(i)
 before=len(kept)
 for i in deferred:
  if len(kept)>=self.config.t_sel:break
  kept.append(i);kept_set.add(i)
 assert len(kept)==len(set(kept))==min(self.config.t_sel,len(candidates));selected=torch.tensor(kept,device=device,dtype=torch.long);candidate_tensor=torch.tensor(candidates,device=device,dtype=torch.long);meta=dict(original.metadata);meta.update(selected_token_count=len(kept),candidate_token_count=len(candidates),coverage_preselected_count=len(reserve),global_fill_count=len(candidates)-len(reserve),dedup_kept=kept,dedup_dropped=[i for i in candidates if i not in kept_set],dedup_kept_preview=kept[:32],dedup_dropped_preview=[i for i in candidates if i not in kept_set][:32],dedup_kept_count=len(kept),dedup_dropped_count=len(candidates)-len(kept),deferred_count=len(deferred),filled_from_deferred_count=len(kept)-before,candidate_token_indices_preview=candidates[:32],selected_token_indices_preview=kept[:32],v_score=original.v_scores[selected].detach().cpu().tolist(),q_score=original.q_scores[selected].detach().cpu().tolist(),redundancy_penalty=original.redundancy_scores[selected].detach().cpu().tolist(),final_score=original.aggregate_scores[selected].detach().cpu().tolist(),evidence_selector={'topk':TOPK,'predicted_paragraph_indices':chosen,'predicted_scores':[float(scores[i]) for i in chosen],'reserved_final_slots':len(reserve),'fallback_global_fill':fallback,'ranker_sha256':modelhash,'test_gold_used':False})
 with (root/'selector_trace.jsonl').open('a') as f:f.write(json.dumps({'id':sample.id,**meta['evidence_selector']})+'\n')
 return replace(original,selected_token_indices=selected,candidate_token_indices=candidate_tensor,metadata=meta)
FinalV2TokenSelector.select=select
