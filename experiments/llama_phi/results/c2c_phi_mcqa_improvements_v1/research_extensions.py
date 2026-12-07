import json,re,math
from pathlib import Path
import torch
import torch.nn.functional as F
from cpmb.models.c2c_factprefix_model import C2CFactPrefixModel,C2CLossOutput,build_c2c_receiver_prompt,sample_fact_text
_original_align=C2CFactPrefixModel.build_alignments
_original_select=C2CFactPrefixModel._select_budgeted_positions
_original_loss=C2CFactPrefixModel.forward_option_ce
_STOP=set('a an the and or of to in on for is are was were be by as at with which what who how when where why statement true false question choices answer only option letter directly concisely return without explanation'.split())
def align(self,samples):
 result=_original_align(self,samples)
 if getattr(self,'research_config',{}).get('method')=='lexical_positions':
  assert len(samples)==1;s=samples[0];prompt=build_c2c_receiver_prompt(s);idf_path=self.research_config['idf_path']
  if not hasattr(self,'_research_idf'):self._research_idf=json.loads(Path(idf_path).read_text())
  fact_terms=set(re.findall(r'[a-z0-9]+',sample_fact_text(s).lower()));target=set(re.findall(r'[a-z0-9]+',s.question.lower()+' '+' '.join(c['text'].lower() for c in s.choices)))-_STOP
  words=[m for m in re.finditer(r'[A-Za-z0-9]+',prompt) if m.group().lower() in target and (len(m.group())>=2 or m.group().isdigit())]
  encoded=self.loaded_receiver_model.tokenizer(prompt,return_offsets_mapping=True,add_special_tokens=True);assert encoded['input_ids']==result[0].receiver_input_ids
  self._research_priority={}
  for i,(a,b) in enumerate(encoded['offset_mapping']):
   candidates=[m for m in words if max(a,m.start())<min(b,m.end())]
   if candidates:
    term=max(candidates,key=lambda m:self._research_idf.get(m.group().lower(),1)).group().lower();score=self._research_idf.get(term,1)+(2 if term in fact_terms else 0);self._research_priority[i]=(score,term)
 return result

def select(self,available,budget):
 if getattr(self,'research_config',{}).get('method')!='lexical_positions' or budget<0 or len(available)<=budget or budget==0:return _original_select(self,available,budget)
 priority=getattr(self,'_research_priority',{});ranked=sorted((p for p in available if p in priority),key=lambda p:(-priority[p][0],p));chosen=[];terms=set()
 for p in ranked:
  if priority[p][1] not in terms:chosen.append(p);terms.add(priority[p][1])
  if len(chosen)==budget:break
 for p in _original_select(self,available,budget)+available:
  if len(chosen)==budget:break
  if p not in chosen:chosen.append(p)
 chosen=sorted(chosen);assert len(chosen)==min(budget,len(available));self._research_selection_audit={'available':len(available),'budget':budget,'uniform':_original_select(self,available,budget),'chosen':chosen};return chosen

def loss(self,samples):
 output=_original_loss(self,samples);cfg=getattr(self,'research_config',{})
 if not cfg.get('kd_weight'):return output
 if not hasattr(self,'_research_teacher'):self._research_teacher={str(x['id']):x for x in [json.loads(l) for l in Path(cfg['teacher_cache_path']).read_text().splitlines() if l.strip()]}
 sample=samples[0];cached=self._research_teacher[sample.id];labels=[c['label'] for c in sample.choices];assert labels==cached['labels'];teacher=output.option_scores.new_tensor([cached['teacher_scores']]);temperature=cfg['temperature'];kd=F.kl_div(F.log_softmax(output.option_scores/temperature,dim=-1),F.softmax(teacher/temperature,dim=-1),reduction='batchmean')*temperature**2;total=output.loss+cfg['kd_weight']*kd
 return C2CLossOutput(loss=total,option_scores=output.option_scores,metrics=dict(output.metrics,loss_ce=float(output.loss.detach()),loss_kd=float(kd.detach()),loss=float(total.detach())))
C2CFactPrefixModel.build_alignments=align
C2CFactPrefixModel._select_budgeted_positions=select
C2CFactPrefixModel.forward_option_ce=loss
