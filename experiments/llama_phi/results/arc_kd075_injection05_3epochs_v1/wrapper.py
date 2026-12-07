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

from dataclasses import replace
from cpmb.modules.low_rank_packet_adapter import LowRankPacketAdapter

original_adapter_forward = LowRankPacketAdapter.forward
def forward_with_inference_scale(self, hidden_states, packet_latents):
    output = original_adapter_forward(self, hidden_states, packet_latents)
    if self.training:
        return output
    scale = 0.5
    delta = output.updated_hidden_states.float() - hidden_states.float()
    updated = (hidden_states.float() + scale * delta).to(hidden_states.dtype)
    norm = (updated - hidden_states).float().pow(2).mean().sqrt()
    return replace(
        output, updated_hidden_states=updated,
        gate_values=None if output.gate_values is None else output.gate_values * scale,
        gate_summary=output.gate_summary * scale,
        injection_norm=norm,
        injection_hidden_ratio=norm / output.hidden_norm.clamp_min(1e-12),
    )
LowRankPacketAdapter.forward = forward_with_inference_scale
print("[protocol] training injection scale=1.0, validation and test injection scale=0.5", flush=True)

if entry == "cpmb.eval.eval_openbookqa_mcqa":
    from cpmb.models.cpmb_model import CPMBModel
    if not hasattr(CPMBModel, "generate_from_packet_batch"):
        CPMBModel.generate_from_packet_batch = CPMBModel.generate
if entry == "cpmb.train.train_cpmb":
    runpy.run_path(str(Path(__file__).with_name("train_arc.py")), run_name="__main__")
else:
    runpy.run_path(str(Path(__file__).with_name("eval_arc.py")), run_name="__main__")
