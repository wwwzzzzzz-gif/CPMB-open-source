import runpy,torch
from pathlib import Path
from cpmb.modules.packet_reader import ReceiverPacketReader
original=ReceiverPacketReader._register_hooks
def bf16(self,z,*a,**kw):return original(self,z.to(torch.bfloat16),*a,**kw)
ReceiverPacketReader._register_hooks=bf16
runpy.run_path(str(Path(__file__).with_name('mechanism_validate.py')),run_name='__main__')
