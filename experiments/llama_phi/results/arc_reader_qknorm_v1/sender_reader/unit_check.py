import math,json,torch
from pathlib import Path
from cpmb.modules.low_rank_packet_adapter import LowRankPacketAdapter
from cpmb.modules.packet_encoder import FinalV2PacketEncoder
r=Path(__file__).resolve().parent;v=json.loads((r/'variant.json').read_text());torch.manual_seed(101)
a=LowRankPacketAdapter(hidden_size=64,num_heads=4,packet_latent_dim=32,projection_rank=8)
h=torch.randn(2,3,64);z=torch.randn(2,10,32);out=a(h,z);handles=[a.q_up_proj.register_forward_hook(lambda m,i,o:o*2),a.kz_up_proj.register_forward_hook(lambda m,i,o:o*3)]
scaled=a(h,z)
for x in handles:x.remove()
error=float((out.updated_hidden_states-scaled.updated_hidden_states).detach().abs().max());assert error<1e-5,error
loss=out.updated_hidden_states.square().mean();g=torch.autograd.grad(loss,a.qk_log_scale)[0];assert torch.isfinite(g) and float(g.abs())>0
report={'normalization_rescaling_max_error':error,'synthetic_scale_gradient':float(g),'zero_packet_finite':bool(torch.isfinite(a(h,torch.zeros(2,64,32)).updated_hidden_states).all())}
if v['token_preserving']:
 padded=torch.nn.functional.pad(z,(0,0,0,54));p=a(h,padded);mask_error=float((p.updated_hidden_states-out.updated_hidden_states).detach().abs().max());assert mask_error<1e-5,mask_error
 enc=FinalV2PacketEncoder(sender_layer_input_dims={12:16,16:16},packet_length=64,packet_proj_dim=32,receiver_hidden_size=64,sender_projection_rank=8,packet_pooling_mode='low_rank_v1')
 raw={i:torch.randn(10,16) for i in [12,16]};result=enc(selected_layer_values=raw,layer_weights=torch.tensor([.5,.5]),selected_token_indices=torch.arange(10).flip(0),token_scores=torch.ones(10));assert result.packet.shape==(1,64,32) and not result.packet[:,10:].count_nonzero();report.update(mask_padding_max_error=mask_error,token_packet_shape=list(result.packet.shape),valid_slots=result.metadata['valid_slots'])
(r/'unit_verified.json').write_text(json.dumps(report,indent=2)+'\n');print(report,flush=True)
