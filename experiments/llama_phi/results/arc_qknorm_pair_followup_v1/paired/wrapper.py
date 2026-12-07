import os,sys,runpy
from pathlib import Path
import torch
mode=sys.argv.pop(1);os.environ['CPMB_RUN_MODE']=mode
import variant_extension
from cpmb.modules.packet_reader import ReceiverPacketReader
original=ReceiverPacketReader._register_hooks
def bf16(self,z,*a,**kw):
 assert z.shape[-2:]==(64,256)
 return original(self,z.to(torch.bfloat16),*a,**kw)
ReceiverPacketReader._register_hooks=bf16
if mode=='train':
 import followup_supervision
if mode=='eval':
 from cpmb.models.cpmb_model import CPMBModel
 if not hasattr(CPMBModel,'generate_from_packet_batch'):CPMBModel.generate_from_packet_batch=CPMBModel.generate
try:runpy.run_path(str(Path(__file__).with_name({'train':'train_arc.py','eval':'eval_arc.py','unit':'unit_check.py','mechanism':'mechanism_validate.py','diagnose':'diagnose.py'}[mode])),run_name='__main__')
finally:
 variant_extension.save_audit()
 if mode=='train':followup_supervision.save_audit()
