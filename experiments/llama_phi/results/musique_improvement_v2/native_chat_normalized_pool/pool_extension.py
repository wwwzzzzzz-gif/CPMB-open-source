import json,math,random,os
from pathlib import Path
from dataclasses import replace
import torch
import torch.nn.functional as F
from cpmb.modules.packet_encoder import FinalV2PacketEncoder
from cpmb.models.cpmb_model import CPMBModel
root=Path(__file__).resolve().parent
variant=json.loads((root/'variant.json').read_text())
mode=os.environ.get('CPMB_RUN_MODE','unknown')
audit={'variant':variant,'batches':0,'pool_calls':0,'gradient_check':None,'donors':[]}
original_encoder_init=FinalV2PacketEncoder.__init__
if variant['pool_normalization']:
 original_mha=torch.nn.MultiheadAttention.forward
 def cosine_forward(self,query,key,value,key_padding_mask=None,need_weights=True,attn_mask=None,average_attn_weights=True,is_causal=False):
  if not getattr(self,'_cpmb_cosine_pool',False):
   return original_mha(self,query,key,value,key_padding_mask=key_padding_mask,need_weights=need_weights,attn_mask=attn_mask,average_attn_weights=average_attn_weights,is_causal=is_causal)
  assert self.batch_first and self._qkv_same_embed_dim and key_padding_mask is None and attn_mask is None and not is_causal
  assert self.bias_k is None and self.bias_v is None and not self.add_zero_attn and self.dropout==0
  wq,wk,wv=self.in_proj_weight.chunk(3,dim=0)
  bq,bk,bv=self.in_proj_bias.chunk(3) if self.in_proj_bias is not None else (None,None,None)
  q=F.linear(query,wq,bq);k=F.linear(key,wk,bk);v=F.linear(value,wv,bv)
  batch,nt,d=q.shape;ns=k.shape[1];nh=self.num_heads;hd=d//nh
  split=lambda x:x.reshape(batch,-1,nh,hd).transpose(1,2)
  qh=F.normalize(split(q).float(),dim=-1,eps=1e-6)
  kh=F.normalize(split(k).float(),dim=-1,eps=1e-6)
  weights=torch.softmax((qh@kh.transpose(-1,-2))/variant['pool_temperature'],dim=-1)
  out=(weights.to(v.dtype)@split(v)).transpose(1,2).contiguous().reshape(batch,nt,d)
  out=self.out_proj(out)
  if audit['pool_calls']<4:
   audit.setdefault('pool_examples',[]).append({'normalized_entropy':float((-(weights.detach()*weights.detach().clamp_min(1e-12).log()).sum(-1).mean()/math.log(ns))) if ns>1 else 1.,'max_weight':float(weights.detach().amax(-1).mean()),'n_source_tokens':ns})
  audit['pool_calls']+=1
  result_weights=weights.mean(1) if average_attn_weights else weights
  return out,result_weights if need_weights else None
 torch.nn.MultiheadAttention.forward=cosine_forward
 def normalized_init(self,*args,**kwargs):
  original_encoder_init(self,*args,**kwargs)
  if self.low_rank_packet_pooler is not None:self.low_rank_packet_pooler._cpmb_cosine_pool=True
 FinalV2PacketEncoder.__init__=normalized_init
