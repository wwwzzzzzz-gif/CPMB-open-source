import runpy
import sys
from pathlib import Path

entry = {"train": "cpmb.train.train_cpmb", "eval": "cpmb.eval.eval_openbookqa_mcqa"}[sys.argv.pop(1)]
if entry not in {"cpmb.train.train_cpmb", "cpmb.eval.eval_openbookqa_mcqa"}:
    raise SystemExit("Unsupported CPMB module")

from cpmb.modules.packet_reader import ReceiverPacketReader
import torch

register = ReceiverPacketReader._register_hooks
def register_bf16(self, packet_batch, *args, **kwargs):
    if packet_batch.shape[-2:] != (64, 256):
        raise ValueError(f"Expected a 64 by 256 packet, got {packet_batch.shape}")
    return register(self, packet_batch.to(dtype=torch.bfloat16), *args, **kwargs)
ReceiverPacketReader._register_hooks = register_bf16
if entry == "cpmb.eval.eval_openbookqa_mcqa":
    from cpmb.models.cpmb_model import CPMBModel
    if not hasattr(CPMBModel, "generate_from_packet_batch"):
        CPMBModel.generate_from_packet_batch = CPMBModel.generate
if entry == "cpmb.train.train_cpmb":
    import supervision_extension
    try:
        runpy.run_path(str(Path(__file__).with_name("train_arc.py")), run_name="__main__")
    finally:
        supervision_extension.save_audit()
else:
    runpy.run_path(str(Path(__file__).with_name("eval_arc.py")), run_name="__main__")
