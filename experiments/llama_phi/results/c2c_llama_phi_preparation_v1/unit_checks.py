import sys,json,torch
from pathlib import Path
r=Path(__file__).resolve().parent;sys.path.insert(0,str(r/'src'))
import phi_c2c_compat as p
from cpmb.modules.c2c_fuser import C2CFuser
torch.manual_seed(42);linear=torch.nn.Linear(12,36).requires_grad_(False);bridge=p.SplitQKVBridge(linear,12,12);x=torch.randn(2,5,12,requires_grad=True);assert torch.equal(linear(x),bridge(x));h=bridge.k_tap.register_forward_hook(lambda m,i,o:o*2);y=bridge(x);assert not torch.equal(y,linear(x));y.sum().backward();assert x.grad is not None;h.remove();spec={i:{'sender_key_dim':1024,'sender_value_dim':1024,'receiver_key_dim':3072,'receiver_value_dim':3072,'receiver_num_key_value_heads':32} for i in [10,18,26]};counts={}
for rank in [64,26]:
 f=C2CFuser(spec,fuser_rank=rank);counts[str(rank)]=sum(z.numel() for z in f.parameters())
(r/'checks/unit_checks.json').write_text(json.dumps({'passed':True,'fusedQKV_equivalence_and_hook_gradient_passed':True,'fuser_parameter_counts':counts},indent=2)+'\n');print('UNIT',counts)
