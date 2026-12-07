import os,runpy,sys
from pathlib import Path
entry=sys.argv.pop(1)
assert entry in ['train','eval','mechanism']
os.environ['CPMB_RUN_MODE']=entry
import variant_extension
from cpmb.modules.packet_reader import ReceiverPacketReader
import torch
register=ReceiverPacketReader._register_hooks
def register_bf16(self,packet_batch,*args,**kwargs):
 assert packet_batch.shape[-2:]==(64,256)
 return register(self,packet_batch.to(torch.bfloat16),*args,**kwargs)
ReceiverPacketReader._register_hooks=register_bf16
if entry=='eval':
 from cpmb.models.cpmb_model import CPMBModel
 if not hasattr(CPMBModel,'generate_from_packet_batch'):CPMBModel.generate_from_packet_batch=CPMBModel.generate
try:
 runpy.run_path(str(Path(__file__).with_name({'train':'train_arc.py','eval':'eval_arc.py','mechanism':'mechanism_validate.py'}[entry])),run_name='__main__')
finally:variant_extension.save_audit()
