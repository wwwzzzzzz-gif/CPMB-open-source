import runpy
import sys
from pathlib import Path

import torch
from cpmb.models.cpmb_model import CPMBModel
from cpmb.modules.packet_reader import ReceiverPacketReader
from mmlu_scorer import score_options

entry = sys.argv.pop(1)
register = ReceiverPacketReader._register_hooks

def register_bf16(self, packet_batch, *args, **kwargs):
    if packet_batch.shape[-2:] != (64, 256):
        raise ValueError(f"Unexpected MMLU packet shape {packet_batch.shape}")
    return register(self, packet_batch.to(dtype=torch.bfloat16), *args, **kwargs)

ReceiverPacketReader._register_hooks = register_bf16
if entry == "train":
    runpy.run_path(str(Path(__file__).with_name("train_mmlu.py")), run_name="__main__")
elif entry == "eval":
    CPMBModel.score_options = score_options
    runpy.run_module("cpmb.eval.eval_openbookqa_mcqa", run_name="__main__")
else:
    raise ValueError(entry)
