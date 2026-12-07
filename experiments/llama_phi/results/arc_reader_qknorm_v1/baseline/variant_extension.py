import json,math,random,os
from pathlib import Path
from dataclasses import replace
import torch
import torch.nn.functional as F
from cpmb.modules.packet_encoder import FinalV2PacketEncoder
from cpmb.models.cpmb_model import CPMBModel
root=Path(__file__).resolve().parent
variant=json.loads((root/'variant.json').read_text())
mode=os.environ['CPMB_RUN_MODE']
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

import inspect,textwrap
from functools import wraps
from torch import nn
from cpmb.modules.low_rank_packet_adapter import LowRankPacketAdapter,LowRankPacketAdapterOutput
from cpmb.modules.packet_builder import SenderPacketBuilder
from cpmb.modules.packet_encoder import PacketEncodingResult
from cpmb.models.cpmb_model import CPMBModel
audit.update(reader_calls=0,reader_examples=[],real_scale_gradients=None,token_calls=0)
if variant['reader_normalization']:
    _adapter_init=LowRankPacketAdapter.__init__
    @wraps(_adapter_init)
    def adapter_init(self,*args,**kwargs):
        _adapter_init(self,*args,**kwargs)
        self.qk_log_scale=nn.Parameter(torch.tensor(math.log(math.sqrt(self.head_dim)),dtype=torch.float32))
    LowRankPacketAdapter.__init__=adapter_init
    old='            attention_scores = torch.matmul(query, key.transpose(-1, -2))\n            attention_scores = attention_scores / math.sqrt(self.head_dim)\n            attention_probs = torch.softmax(attention_scores, dim=-1)'
    new="            query = F.normalize(query.float(), dim=-1, eps=1e-6)\n            key = F.normalize(key.float(), dim=-1, eps=1e-6)\n            scale = self.qk_log_scale.clamp(min=0.0, max=math.log(100.0)).exp()\n            attention_scores = torch.matmul(query, key.transpose(-1, -2)) * scale\n            if variant['token_preserving']:\n                valid = packet_latents.detach().abs().sum(-1) > 0\n                empty = ~valid.any(-1)\n                if empty.any():\n                    valid = valid.clone()\n                    valid[empty, 0] = True\n                attention_scores = attention_scores.masked_fill(~valid[:, None, None, :], float('-inf'))\n            else:\n                valid = torch.ones(packet_latents.shape[:2], device=packet_latents.device, dtype=torch.bool)\n            attention_probs = torch.softmax(attention_scores, dim=-1).to(value.dtype)\n            if len(audit['reader_examples']) < 12:\n                pp = attention_probs.detach().float()\n                ent = -(pp * pp.clamp_min(1e-12).log()).sum(-1).mean()\n                audit['reader_examples'].append({'scale':float(scale.detach()),'entropy':float(ent),'max_weight':float(pp.amax(-1).mean()),'valid_slots':int(valid[0].sum()),'slot_count':packet_latents.shape[1]})\n            audit['reader_calls'] += 1"
    source=inspect.getsource(LowRankPacketAdapter.forward)
    assert source.count(old)==1,'Receiver attention implementation changed'
    source=textwrap.dedent(source.replace(old,new))
    namespace={'torch':torch,'math':math,'F':F,'LowRankPacketAdapterOutput':LowRankPacketAdapterOutput,'variant':variant,'audit':audit}
    exec(source,namespace);LowRankPacketAdapter.forward=namespace['forward']
if variant['token_preserving']:
    @wraps(original_encoder_init)
    def token_init(self,*args,**kwargs):
        original_encoder_init(self,*args,**kwargs)
        for name in ['packet_pooler','packet_queries','low_rank_query_proj','low_rank_token_proj','low_rank_packet_pooler','low_rank_output_proj']:
            obj=getattr(self,name,None)
            if isinstance(obj,nn.Parameter):obj.requires_grad_(False)
            elif isinstance(obj,nn.Module):obj.requires_grad_(False)
        self.packet_pooling_mode='token_preserving'
    FinalV2PacketEncoder.__init__=token_init
    def token_forward(self,selected_layer_values,layer_weights,selected_token_indices,token_scores,sender_ablation_mode='full'):
        assert sender_ablation_mode=='full'
        layers=[i for i in self.layer_indices if i in selected_layer_values];assert len(layers)==len(layer_weights)
        projected={i:self.input_up_projs[str(i)](self.input_down_projs[str(i)](selected_layer_values[i].unsqueeze(0))) for i in layers}
        fused=sum(w*projected[i] for w,i in zip(layer_weights,layers));order=selected_token_indices.argsort();fused=fused[:,order,:];count=fused.shape[1];assert 0<count<=self.packet_length
        assert (fused.detach().abs().sum(-1)>0).all(),'Real token collided with zero-padding sentinel'
        packet=F.pad(fused,(0,0,0,self.packet_length-count));audit['token_calls']+=1
        return PacketEncodingResult(packet=packet,layer_weights=layer_weights,per_layer_packets=projected,fused_tokens=fused,selected_token_indices=selected_token_indices[order],token_scores=token_scores[order],metadata={'packet_pooling_mode':'token_preserving','available_layers':layers,'packet_space':'latent','packet_latent_dim':self.packet_proj_dim,'receiver_hidden_size':self.receiver_hidden_size,'packet_output_dim':self.packet_proj_dim,'fused_token_shape':list(fused.shape),'packet_shape':list(packet.shape),'valid_slots':count,'padding_slots':self.packet_length-count,'padding_mask':'derived from exact zero rows, no additional payload'})
    FinalV2PacketEncoder.forward=token_forward
    _builder_init=SenderPacketBuilder.__init__
    @wraps(_builder_init)
    def builder_init(self,*args,**kwargs):
        _builder_init(self,*args,**kwargs);self.packet_pooling_mode='token_preserving'
    SenderPacketBuilder.__init__=builder_init
if mode=='train':
    _forward=CPMBModel.forward
    def forward_audited(self,*args,**kwargs):
        out=_forward(self,*args,**kwargs)
        if self.training:
            audit['batches']+=1
            if audit['real_scale_gradients'] is None:
                ps=[p for n,p in self.receiver_packet_reader.named_parameters() if n.endswith('qk_log_scale')]
                gs=torch.autograd.grad(out.loss,ps,allow_unused=True,retain_graph=True)
                values=[None if g is None else float(g.detach()) for g in gs]
                assert all(v is None or math.isfinite(v) for v in values)
                audit['real_scale_gradients']=values
            metrics=dict(out.metrics);metrics['qk_scale_mean']=sum(float(a.qk_log_scale.detach().clamp(0,math.log(100)).exp()) for a in self.receiver_packet_reader.adapters.values())/len(self.receiver_packet_reader.adapters)
            return replace(out,metrics=metrics)
        return out
    CPMBModel.forward=forward_audited
_save=CPMBModel.save_trainable_checkpoint
@wraps(_save)
def save_checkpoint(self,*args,**kwargs):
    extra=dict(kwargs.get('extra_state') or {});extra['qknorm_variant']=variant;kwargs['extra_state']=extra
    return _save(self,*args,**kwargs)
CPMBModel.save_trainable_checkpoint=save_checkpoint
def save_audit():
    stage=os.environ.get('CPMB_STAGE',mode)
    (root/('extension_audit_'+stage+'.json')).write_text(json.dumps(audit,indent=2)+'\n')
