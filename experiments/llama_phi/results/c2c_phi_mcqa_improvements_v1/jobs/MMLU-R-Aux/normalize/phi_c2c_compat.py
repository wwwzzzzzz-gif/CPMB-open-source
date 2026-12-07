import os,math,json,importlib,functools
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
import cpmb.eval.model_wrappers as wrappers
root=Path(__file__).resolve().parent;audit={'phi_bridge_layers':0,'equivalence':[],'sender_lm_head_bypass':[]};original_load=wrappers.load_causal_lm
class ProjectionTap(nn.Module):
 def __init__(self,width):super().__init__();self.out_features=int(width)
 def forward(self,x):return x
class SplitQKVBridge(nn.Module):
 def __init__(self,linear,qwidth,kvwidth):
  super().__init__();self.linear=linear;self.qwidth=qwidth;self.kvwidth=kvwidth;self.in_features=linear.in_features;self.out_features=linear.out_features;assert self.out_features==qwidth+2*kvwidth;self.q_tap=ProjectionTap(qwidth);self.k_tap=ProjectionTap(kvwidth);self.v_tap=ProjectionTap(kvwidth)
 @property
 def weight(self):return self.linear.weight
 def forward(self,x):
  raw=self.linear(x);q,k,v=raw.split([self.qwidth,self.kvwidth,self.kvwidth],dim=-1);return torch.cat([self.q_tap(q),self.k_tap(k),self.v_tap(v)],dim=-1)
@functools.wraps(original_load)
def load_compatible(model_name_or_path,*args,**kwargs):
 loaded=original_load(model_name_or_path,*args,**kwargs);model=loaded.model;layers=model.model.layers;module=importlib.import_module(type(layers[0].self_attn).__module__)
 if 'Llama-3.1-8B-Instruct' in str(model_name_or_path):
  for layer in layers:
   if type(layer.self_attn).__name__=='LlamaAttention':layer.self_attn.__class__=module.LlamaSdpaAttention
  check=loaded.tokenizer('C2C sender KV backend equivalence.',return_tensors='pt');check={k:v.to(loaded.device) for k,v in check.items()}
  with torch.no_grad():
   a=model(**check,use_cache=True,return_dict=True).past_key_values;b=model.model(**check,use_cache=True,return_dict=True).past_key_values;err=max(float((x-y).abs().max()) for aa,bb in zip(a,b) for x,y in zip(aa,bb))
  assert err==0;model.forward=model.model.forward;audit['sender_lm_head_bypass'].append({'max_kv_error':err});del a,b,check
 if 'Phi-3.5-mini-instruct' in str(model_name_or_path):
  backend=os.environ.get('C2C_PHI_BACKEND','sdpa')
  for layer in layers:layer.self_attn.__class__=module.Phi3SdpaAttention if backend=='sdpa' else module.Phi3Attention
  check=loaded.tokenizer('Question: What does this projection test verify?\nAnswer:',return_tensors='pt');check={k:v.to(loaded.device) for k,v in check.items()}
  with torch.no_grad():before=model(**check,use_cache=False,return_dict=True).logits.detach()
  for layer in layers:
   a=layer.self_attn;assert not hasattr(a,'k_proj') and hasattr(a,'qkv_proj');hd=a.head_dim;bridge=SplitQKVBridge(a.qkv_proj,a.num_heads*hd,a.num_key_value_heads*hd);a.qkv_proj=bridge;a.q_proj=bridge.q_tap;a.k_proj=bridge.k_tap;a.v_proj=bridge.v_tap;audit['phi_bridge_layers']+=1
  with torch.no_grad():after=model(**check,use_cache=False,return_dict=True).logits.detach()
  error=float((before-after).abs().max());assert error==0,('fused-QKV bridge changed unfused model',error);audit['equivalence'].append({'backend':backend,'max_logit_error':error,'model':str(model_name_or_path)})
  # Prove that changing the exposed K/V taps changes the actual attention input.
  h=layers[10].self_attn.v_proj.register_forward_hook(lambda m,ins,out:out+.125)
  try:
   with torch.no_grad():perturbed=model(**check,use_cache=False,return_dict=True).logits.detach()
  finally:h.remove()
  effect=float((after-perturbed).abs().max());assert effect>0;audit['equivalence'][-1]['tap_effect_max_logit_change']=effect;del before,after,perturbed,check
  stops=json.loads((Path(model_name_or_path)/'generation_config.json').read_text())['eos_token_id'];generate=model.generate
  @functools.wraps(generate)
  def generate_with_stops(*a,**kw):
   if os.environ.get('C2C_NATIVE_STOPS','1')=='1':kw['eos_token_id']=stops
   return generate(*a,**kw)
  model.generate=generate_with_stops
 return loaded
wrappers.load_causal_lm=load_compatible
# Methods below affect only the isolated C2C workspace.
from cpmb.models.c2c_factprefix_model import C2CFactPrefixModel,C2CLossOutput,build_c2c_receiver_prompt
from cpmb.models.c2c_qasper_model import QasperC2CModel
# The long-QA hook already skips cached one-token decode steps. Apply that same rule to MCQA generation.
C2CFactPrefixModel._register_receiver_projection_hooks=QasperC2CModel._register_receiver_projection_hooks

def forward_variable_options(self,samples):
 assert len(samples)==1;labels=[x['label'] for x in samples[0].choices];out=self.compute_option_scores(samples,option_labels=labels);gold=samples[0].answer.strip().upper();assert gold in labels;target=torch.tensor([labels.index(gold)],device=out.option_scores.device);loss=F.cross_entropy(out.option_scores,target);metrics=dict(out.metrics,loss=float(loss.detach()));return C2CLossOutput(loss=loss,option_scores=out.option_scores,metrics=metrics)
C2CFactPrefixModel.forward_option_ce=forward_variable_options

def generate_choices(self,samples,*,max_new_tokens=8):
 assert len(samples)==1;align=self.build_alignments(samples);captures=self._capture_sender_projected_kv(align);prompts=[build_c2c_receiver_prompt(samples[0])];encoded,lengths=self._encode_texts(texts=prompts,length_texts=prompts,padding_side='right');contexts=self._build_receiver_contexts(alignments=align,sender_captures=captures,row_sample_indices=[0],prompt_token_lengths=lengths,receiver_seq_len=encoded['input_ids'].shape[1]);self._apply_packet_ablation(contexts);handles=self._register_receiver_projection_hooks(contexts)
 try:generated=self.loaded_receiver_model.model.generate(**encoded,max_new_tokens=max_new_tokens,do_sample=False,use_cache=True,pad_token_id=self.loaded_receiver_model.tokenizer.pad_token_id,eos_token_id=self.loaded_receiver_model.tokenizer.eos_token_id)
 finally:
  for h in handles:h.remove()
 text=self.loaded_receiver_model.tokenizer.decode(generated[0][lengths[0]:],skip_special_tokens=True).strip();return text,self._collect_metrics(contexts)
C2CFactPrefixModel.generate_choices=generate_choices

def save_audit(name):
 (root/'checks'/(name+'_compatibility.json')).write_text(json.dumps(audit,indent=2)+'\n')
