import json,math,inspect,textwrap,copy
from pathlib import Path
from functools import wraps
import torch
import torch.nn.functional as F
from torch import nn
from cpmb.modules.packet_encoder import FinalV2PacketEncoder
from cpmb.modules.packet_reader import ReceiverPacketReader
from cpmb.modules.low_rank_packet_adapter import LowRankPacketAdapter,LowRankPacketAdapterOutput
from cpmb.models.cpmb_model import CPMBModel
root=Path(__file__).resolve().parent;variant=json.loads((root/'variant.json').read_text());audit={'variant':variant,'pool_calls':0,'reader_calls':0,'added_initial_scale_keys':[],'gradient_check':None}
if variant['sender_norm']:
 original_mha=nn.MultiheadAttention.forward
 def cosine_pool(self,query,key,value,key_padding_mask=None,need_weights=True,attn_mask=None,average_attn_weights=True,is_causal=False):
  if not getattr(self,'_mu_cosine_pool',False):return original_mha(self,query,key,value,key_padding_mask=key_padding_mask,need_weights=need_weights,attn_mask=attn_mask,average_attn_weights=average_attn_weights,is_causal=is_causal)
  assert self.batch_first and self._qkv_same_embed_dim and self.dropout==0 and key_padding_mask is None and attn_mask is None and not is_causal
  wq,wk,wv=self.in_proj_weight.chunk(3);bq,bk,bv=self.in_proj_bias.chunk(3) if self.in_proj_bias is not None else (None,None,None);q=F.linear(query,wq,bq);k=F.linear(key,wk,bk);v=F.linear(value,wv,bv);B,N,D=q.shape;H=self.num_heads;hd=D//H;split=lambda x:x.reshape(B,-1,H,hd).transpose(1,2);qh=F.normalize(split(q).float(),dim=-1,eps=1e-6);kh=F.normalize(split(k).float(),dim=-1,eps=1e-6);p=(qh@kh.transpose(-1,-2)/.2).softmax(-1);z=(p.to(v.dtype)@split(v)).transpose(1,2).contiguous().reshape(B,N,D);z=self.out_proj(z);audit['pool_calls']+=1
  return z,(p.mean(1) if average_attn_weights else p) if need_weights else None
 nn.MultiheadAttention.forward=cosine_pool
 init_encoder=FinalV2PacketEncoder.__init__
 @wraps(init_encoder)
 def init_pool(self,*a,**kw):
  init_encoder(self,*a,**kw);assert self.low_rank_packet_pooler is not None;self.low_rank_packet_pooler._mu_cosine_pool=True
 FinalV2PacketEncoder.__init__=init_pool
if variant['reader_norm']:
 init_adapter=LowRankPacketAdapter.__init__
 @wraps(init_adapter)
 def init_scale(self,*a,**kw):init_adapter(self,*a,**kw);self.qk_log_scale=nn.Parameter(torch.tensor(math.log(math.sqrt(self.head_dim)),dtype=torch.float32))
 LowRankPacketAdapter.__init__=init_scale
 old='        attention_scores = torch.matmul(query, key.transpose(-1, -2))\n        attention_scores = attention_scores / math.sqrt(self.head_dim)\n        attention_probs = torch.softmax(attention_scores, dim=-1)'
 new='        query = F.normalize(query.float(), dim=-1, eps=1e-6)\n        key = F.normalize(key.float(), dim=-1, eps=1e-6)\n        attention_scores = torch.matmul(query, key.transpose(-1, -2)) * self.qk_log_scale.clamp(0, math.log(100.0)).exp()\n        attention_probs = torch.softmax(attention_scores, dim=-1).to(value.dtype)\n        audit["reader_calls"] += 1'
 source=inspect.getsource(LowRankPacketAdapter.forward);assert source.count(old)==1
 namespace={'torch':torch,'math':math,'F':F,'LowRankPacketAdapterOutput':LowRankPacketAdapterOutput,'audit':audit};exec(textwrap.dedent(source.replace(old,new)),namespace);LowRankPacketAdapter.forward=namespace['forward']
 load=ReceiverPacketReader.load_lightweight_state_dict
 @wraps(load)
 def load_with_new_scales(self,state):
  state=copy.deepcopy(state);assert 'adapters' in state
  for k,v in self.adapters.state_dict().items():
   if k.endswith('qk_log_scale') and k not in state['adapters']:state['adapters'][k]=v.detach().clone();audit['added_initial_scale_keys'].append(k)
  return load(self,state)
 ReceiverPacketReader.load_lightweight_state_dict=load_with_new_scales
 original=CPMBModel.forward
 @wraps(original)
 def forward_checked(self,*a,**kw):
  out=original(self,*a,**kw)
  if self.training and audit['gradient_check'] is None:
   ps=[p for n,p in self.receiver_packet_reader.named_parameters() if n.endswith('qk_log_scale')];gs=torch.autograd.grad(out.loss,ps,allow_unused=True,retain_graph=True);values=[None if g is None else float(g.detach()) for g in gs];assert all(x is not None and math.isfinite(x) for x in values);audit['gradient_check']=values
  return out
 CPMBModel.forward=forward_checked
save=CPMBModel.save_trainable_checkpoint
@wraps(save)
def save_checkpoint(self,*a,**kw):
 extra=dict(kw.get('extra_state') or {});extra['mu_method_variant']=variant;kw['extra_state']=extra;return save(self,*a,**kw)
CPMBModel.save_trainable_checkpoint=save_checkpoint
def save_audit(mode):(root/(mode+'.normalization_audit.json')).write_text(json.dumps(audit,indent=2)+'\n')
