from __future__ import annotations

import torch

from cpmb.data.c2c_qasper_prompts import (
    PROMPT_STYLE_RECEIVER_QUESTION_ONLY,
    compose_qasper_c2c_prompt,
)
from cpmb.data.input_builders import build_cpmb_receiver_prompt
from cpmb.models.c2c_qasper_model import (
    build_receiver_to_sender_layer_map,
    build_supervised_answer,
)
from cpmb.modules.c2c_fuser import C2CLayerFuser, C2CProjectorLayerFuser
from cpmb.train.train_c2c_qasper import rescale_partial_gradients


def test_c2c_receiver_prompt_matches_cpmb_prompt() -> None:
    question = "Which city hosted the event?"
    prompt = compose_qasper_c2c_prompt(
        context="This must not be visible.",
        question=question,
        prompt_style=PROMPT_STYLE_RECEIVER_QUESTION_ONLY,
    )

    assert prompt.text == build_cpmb_receiver_prompt(question)
    assert prompt.text[prompt.question_span[0] : prompt.question_span[1]] == question
    assert "This must not be visible." not in prompt.text


def test_c2c_supervised_answer_appends_eos() -> None:
    assert build_supervised_answer("  Paris  ", "<eos>") == "Paris<eos>"


def test_normalized_fuser_preserves_masked_receiver_residual() -> None:
    torch.manual_seed(7)
    fuser = C2CLayerFuser(
        sender_key_dim=4,
        sender_value_dim=4,
        receiver_key_dim=6,
        receiver_value_dim=6,
        fuser_rank=2,
        normalize_kv=True,
    )
    receiver_key = torch.randn(1, 2, 6)
    receiver_value = torch.randn(1, 2, 6)
    sender_key = 50.0 * torch.randn(1, 2, 4)
    sender_value = 50.0 * torch.randn(1, 2, 4)
    mask = torch.tensor([[1, 0]])

    output = fuser.forward_flat(
        receiver_key=receiver_key,
        receiver_value=receiver_value,
        sender_key=sender_key,
        sender_value=sender_value,
        sender_mask=mask,
        force_gate=1.0,
    )

    assert torch.equal(output.key[:, 1], receiver_key[:, 1])
    assert torch.equal(output.value[:, 1], receiver_value[:, 1])
    assert torch.isfinite(output.key).all()
    assert torch.isfinite(output.value).all()
    assert float(output.metrics["delta_k_rms"]) <= 1.01
    assert float(output.metrics["delta_v_rms"]) <= 1.01


def test_partial_accumulation_rescales_to_true_micro_batch_mean() -> None:
    parameter = torch.nn.Parameter(torch.tensor([1.0]))
    parameter.grad = torch.tensor([0.25])

    rescale_partial_gradients(
        [parameter],
        pending_micro_steps=2,
        gradient_accumulation_steps=8,
    )

    assert torch.allclose(parameter.grad, torch.tensor([1.0]))



def test_last_aligned_layer_mapping_uses_terminal_sender_layers() -> None:
    mapping = build_receiver_to_sender_layer_map(
        sender_layer_indices=[12, 16, 20, 24],
        receiver_layer_indices=[10, 18, 26],
        strategy="last_aligned",
    )
    assert mapping == {10: [16], 18: [20], 26: [24]}


def test_official_projector_preserves_mask_and_receives_gradients() -> None:
    torch.manual_seed(17)
    fuser = C2CProjectorLayerFuser(
        sender_key_dim=4,
        sender_value_dim=4,
        receiver_key_dim=8,
        receiver_value_dim=8,
        receiver_num_key_value_heads=2,
        hidden_dim=8,
        intermediate_dim=8,
        dropout=0.0,
        gate_init=0.1,
        normalize_kv=True,
    )
    receiver_key = torch.randn(1, 3, 8)
    receiver_value = torch.randn(1, 3, 8)
    sender_key = torch.randn(1, 3, 4)
    sender_value = torch.randn(1, 3, 4)
    mask = torch.tensor([[1, 0, 1]])
    fused_key, _ = fuser.fuse_key_flat(
        receiver_key=receiver_key,
        sender_key=sender_key,
        sender_mask=mask,
    )
    fused_value, _ = fuser.fuse_value_flat(
        receiver_value=receiver_value,
        sender_value=sender_value,
        sender_mask=mask,
    )
    loss = fused_key.square().mean() + fused_value.square().mean()
    loss.backward()

    assert torch.equal(fused_key[:, 1], receiver_key[:, 1])
    assert torch.equal(fused_value[:, 1], receiver_value[:, 1])
    assert any(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in fuser.parameters()
    )


def test_official_projector_temperature_anneals() -> None:
    fuser = C2CProjectorLayerFuser(
        sender_key_dim=4,
        sender_value_dim=4,
        receiver_key_dim=8,
        receiver_value_dim=8,
        receiver_num_key_value_heads=2,
        hidden_dim=8,
        intermediate_dim=8,
        dropout=0.0,
        initial_temperature=1.0,
        final_temperature=0.1,
        anneal_steps=100,
    )
    fuser.update_temperature(100)
    assert torch.allclose(fuser.gate_temperature, torch.tensor(0.1))
