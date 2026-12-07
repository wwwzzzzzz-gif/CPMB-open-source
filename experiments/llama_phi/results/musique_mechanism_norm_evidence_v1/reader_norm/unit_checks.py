import json,torch
import norm_extension as ex
from cpmb.modules.low_rank_packet_adapter import LowRankPacketAdapter
torch.manual_seed(42);a=LowRankPacketAdapter(16,4,8,4);h=torch.randn(1,5,16);z=torch.randn(1,32,8,requires_grad=True);out=a(h,z);out.updated_hidden_states.square().mean().backward();assert torch.isfinite(z.grad).all() and z.grad.norm()>0
m=torch.nn.MultiheadAttention(16,4,batch_first=True,dropout=0);m._mu_cosine_pool=True;q=torch.randn(1,32,16,requires_grad=True);v=torch.randn(1,192,16);o,_=m(q,v,v);o.square().mean().backward();assert torch.isfinite(q.grad).all()
(ex.root/'unit_verified.json').write_text(json.dumps({'passed':True,'variant':ex.variant,'packet_gradient_norm':float(z.grad.norm()),'pool_query_gradient_norm':float(q.grad.norm())},indent=2)+'\n');print('unit_passed',ex.variant,flush=True)
