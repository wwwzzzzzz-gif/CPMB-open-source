import runpy
import sys

entry = sys.argv.pop(1)
if entry not in {"cpmb.train.train_cpmb", "cpmb.eval.eval_cpmb"}:
    raise SystemExit("Unsupported CPMB module")

from cpmb.modules.packet_reader import ReceiverPacketReader
import torch

register = ReceiverPacketReader._register_hooks
def register_bf16(self, packets):
    if packets.shape[-2:] != (32, 256):
        raise ValueError(f"Expected a 32 by 256 packet, got {packets.shape}")
    return register(self, packets.to(dtype=torch.bfloat16))
ReceiverPacketReader._register_hooks = register_bf16
runpy.run_module(entry, run_name="__main__")
