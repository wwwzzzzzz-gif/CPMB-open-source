import json,os,math
from pathlib import Path
from dataclasses import replace
import torch
from torch import nn
import torch.nn.functional as F
from cpmb.modules.low_rank_packet_adapter import LowRankPacketAdapter
from cpmb.models.cpmb_model import CPMBModel
arm=Path(__file__).resolve().parent;root=arm.parent
variant=json.loads((arm/'variant.json').read_text())
audit={'variant':variant,'training_forwards':0,'gradient_check':None,'branch_calls':0,'branch_examples':[]}
counter=0
class EvidenceBranch(nn.Module):
 def __init__(self,hidden,latent,rank,seed):
  super().__init__()
  stats=torch.load(root/'packet_normalization.pt',map_location='cpu',weights_only=True)
  self.register_buffer('packet_mean',stats['mean']);self.register_buffer('packet_std',stats['std'])
  with torch.random.fork_rng(devices=[]):
   torch.manual_seed(seed)
   self.down=nn.Linear(latent,rank,bias=False);self.up=nn.Linear(rank,hidden,bias=False)
   self.gate=nn.Linear(hidden*2,1,bias=True)
   nn.init.zeros_(self.up.weight);nn.init.zeros_(self.gate.weight);nn.init.constant_(self.gate.bias,-2.0)
 def forward(self,hidden,z):
  dtype=self.down.weight.dtype
  centered=((z.float().mean(1)-self.packet_mean)/self.packet_std).clamp(-5,5).to(dtype)
  vector=self.up(F.silu(self.down(centered)))[:,None,:]
  expanded=vector.expand(hidden.shape[0],hidden.shape[1],hidden.shape[2])
  gate_input=torch.cat([F.layer_norm(hidden.to(dtype),(hidden.shape[-1],)),F.layer_norm(expanded,(hidden.shape[-1],))],-1)
  gate=torch.sigmoid(self.gate(gate_input))
  return (gate*expanded).to(hidden.dtype),gate
original_init=LowRankPacketAdapter.__init__
original_forward=LowRankPacketAdapter.forward
if variant['evidence_branch']:
 def adapter_init(self,*args,**kwargs):
  global counter
  original_init(self,*args,**kwargs)
  self.evidence_branch=EvidenceBranch(self.hidden_size,self.packet_latent_dim,64,420099+counter);counter+=1
 LowRankPacketAdapter.__init__=adapter_init
 def adapter_forward(self,hidden_states,packet_latents):
  out=original_forward(self,hidden_states,packet_latents)
  extra,gate=self.evidence_branch(hidden_states,packet_latents)
  updated=out.updated_hidden_states+extra
  norm=(updated-hidden_states).float().square().mean().sqrt()
  if audit['branch_calls']<4:
   audit['branch_examples'].append({'gate':float(gate.detach().mean()),'extra_rms':float(extra.detach().float().square().mean().sqrt()),'hidden_rms':float(hidden_states.detach().float().square().mean().sqrt())})
  audit['branch_calls']+=1
  return replace(out,updated_hidden_states=updated,injection_norm=norm,injection_hidden_ratio=norm/out.hidden_norm.clamp_min(1e-12))
 LowRankPacketAdapter.forward=adapter_forward
model_init=CPMBModel.__init__
from functools import wraps
@wraps(model_init)
def warm_init(self,*args,**kwargs):
 model_init(self,*args,**kwargs)
 initial=root/'initial_checkpoint.pt'
 self.load_trainable_checkpoint(str(initial))
 self.sender_packet_builder.requires_grad_(False)
 assert not self.sender_packet_builder.trainable_parameters()
 (arm/'initialization_audit.json').write_text(json.dumps({'initial_checkpoint':str(initial.resolve()),'sender_encoder_frozen':True,'fresh_optimizer_and_steps':True,'evidence_zero_output_initialization':variant['evidence_branch']},indent=2)+'\n')
CPMBModel.__init__=warm_init
if os.environ['CPMB_RUN_MODE']=='train':
 forward=CPMBModel.forward
 def audited_forward(self,*args,**kwargs):
  out=forward(self,*args,**kwargs)
  audit['training_forwards']+=1
  if audit['gradient_check'] is None:
   assert not self.sender_packet_builder.trainable_parameters()
   branch=[];bus=[]
   for name,p in self.receiver_packet_reader.named_parameters():
    if p.requires_grad:(branch if '.evidence_branch.' in name else bus).append(p)
   groups=branch+bus
   gs=torch.autograd.grad(out.loss,groups,allow_unused=True,retain_graph=True)
   def norm(g):return math.sqrt(sum(float(x.detach().float().square().sum()) for x in g if x is not None))
   check={'branch':norm(gs[:len(branch)]) if branch else None,'bus':norm(gs[len(branch):]),'sender_trainable_count':0}
   assert math.isfinite(check['bus']) and check['bus']>0
   if branch:assert math.isfinite(check['branch']) and check['branch']>0
   audit['gradient_check']=check;print('[gradient_check]',check,flush=True)
  return out
 CPMBModel.forward=audited_forward
def save_audit():
 (arm/('extension_audit_'+os.environ.get('CPMB_STAGE',os.environ['CPMB_RUN_MODE'])+'.json')).write_text(json.dumps(audit,indent=2)+'\n')
print('[evidence_variant]',variant,flush=True)
