from __future__ import annotations

import math
import sys
from pathlib import Path

import torch

PROJECT_SRC = Path(__file__).resolve().parents[2] / "src"
if str(PROJECT_SRC) not in sys.path:
    sys.path.append(str(PROJECT_SRC))

from cpmb.models.cpmb_model import (
    compose_training_loss,
    compute_topk_kd_loss,
    compute_budget_loss,
    summarize_packet_and_reader_metrics,
)
from cpmb.train.train_cpmb import resolve_kd_lambda_current


def _assert_close(actual: float, expected: float, tol: float = 1e-6) -> None:
    if not math.isclose(actual, expected, rel_tol=tol, abs_tol=tol):
        raise AssertionError(f"expected {expected}, got {actual}")


def test_kd_schedule_static_smoke() -> None:
    value = resolve_kd_lambda_current(
        schedule_type="static",
        step=7,
        lambda_start=0.0,
        lambda_end=0.2,
        warmup_steps=10,
    )
    _assert_close(value, 0.2)


def test_kd_schedule_linear_warmup_smoke() -> None:
    step0 = resolve_kd_lambda_current(
        schedule_type="linear_warmup",
        step=0,
        lambda_start=0.0,
        lambda_end=0.2,
        warmup_steps=10,
    )
    step5 = resolve_kd_lambda_current(
        schedule_type="linear_warmup",
        step=5,
        lambda_start=0.0,
        lambda_end=0.2,
        warmup_steps=10,
    )
    step10 = resolve_kd_lambda_current(
        schedule_type="linear_warmup",
        step=10,
        lambda_start=0.0,
        lambda_end=0.2,
        warmup_steps=10,
    )
    _assert_close(step0, 0.0)
    _assert_close(step5, 0.1)
    _assert_close(step10, 0.2)


def test_budget_loss_gate_mean_smoke() -> None:
    budget_loss, budget_stats = compute_budget_loss(
        {
            "gate_mean": torch.tensor(0.45),
            "gate_activation_ratio": torch.tensor(0.60),
            "packet_rms": torch.tensor(0.90),
        },
        budget_mode="gate_mean",
        budget_gate_target=0.30,
        budget_packet_rms_target=1.0,
    )
    assert budget_loss is not None
    _assert_close(float(budget_loss.item()), 0.15)
    _assert_close(budget_stats["budget_gate_mean"], 0.45)
    _assert_close(budget_stats["budget_packet_rms"], 0.90)
    _assert_close(budget_stats["budget_gate_penalty"], 0.15)
    _assert_close(budget_stats["budget_packet_rms_penalty"], 0.0)


def test_budget_loss_gate_mean_packet_rms_smoke() -> None:
    budget_loss, budget_stats = compute_budget_loss(
        {
            "gate_mean": torch.tensor(0.45),
            "gate_activation_ratio": torch.tensor(0.60),
            "packet_rms": torch.tensor(1.20),
        },
        budget_mode="gate_mean_packet_rms",
        budget_gate_target=0.30,
        budget_packet_rms_target=1.0,
    )
    assert budget_loss is not None
    _assert_close(float(budget_loss.item()), 0.35)
    _assert_close(budget_stats["budget_gate_penalty"], 0.15)
    _assert_close(budget_stats["budget_packet_rms_penalty"], 0.20)


def test_loss_stack_modes_smoke() -> None:
    ce_loss = torch.tensor(2.0)
    kd_loss = torch.tensor(0.5)
    budget_loss = torch.tensor(0.25)

    total_ce, metrics_ce = compose_training_loss(
        ce_loss=ce_loss,
        ce_weight=1.0,
        kd_loss=None,
        kd_weight=0.0,
        budget_loss=None,
        budget_weight=0.0,
    )
    _assert_close(float(total_ce.item()), 2.0)
    _assert_close(metrics_ce["loss_total"], 2.0)
    _assert_close(metrics_ce["loss_kd"], 0.0)
    _assert_close(metrics_ce["loss_budget"], 0.0)

    total_ce_kd_static, metrics_ce_kd_static = compose_training_loss(
        ce_loss=ce_loss,
        ce_weight=1.0,
        kd_loss=kd_loss,
        kd_weight=0.2,
        budget_loss=None,
        budget_weight=0.0,
    )
    _assert_close(float(total_ce_kd_static.item()), 2.1)
    _assert_close(metrics_ce_kd_static["loss_total"], 2.1)
    _assert_close(metrics_ce_kd_static["loss_kd"], 0.5)

    lambda_kd_sched = resolve_kd_lambda_current(
        schedule_type="linear_warmup",
        step=5,
        lambda_start=0.0,
        lambda_end=0.2,
        warmup_steps=10,
    )
    total_ce_kd_sched, metrics_ce_kd_sched = compose_training_loss(
        ce_loss=ce_loss,
        ce_weight=1.0,
        kd_loss=kd_loss,
        kd_weight=lambda_kd_sched,
        budget_loss=None,
        budget_weight=0.0,
    )
    _assert_close(float(total_ce_kd_sched.item()), 2.05)
    _assert_close(metrics_ce_kd_sched["loss_total"], 2.05)

    total_ce_kd_budget, metrics_ce_kd_budget = compose_training_loss(
        ce_loss=ce_loss,
        ce_weight=1.0,
        kd_loss=kd_loss,
        kd_weight=0.2,
        budget_loss=budget_loss,
        budget_weight=0.4,
    )
    _assert_close(float(total_ce_kd_budget.item()), 2.2)
    _assert_close(metrics_ce_kd_budget["loss_total"], 2.2)
    _assert_close(metrics_ce_kd_budget["loss_budget"], 0.25)


def test_topk_kd_loss_skip_invalid_indices_smoke() -> None:
    student_logits = torch.tensor(
        [
            [
                [0.1, 0.2, 0.3, 0.4],
                [0.5, 0.6, 0.7, 0.8],
                [0.9, 1.0, 1.1, 1.2],
            ]
        ],
        dtype=torch.float32,
    )
    teacher_topk_batch = [
        {
            "positions": [0, 1],
            "token_ids": [
                [1, 3, 9],
                [8, 10, 11],
            ],
            "logits": [
                [2.0, 1.0, 0.5],
                [1.5, 1.0, 0.5],
            ],
        }
    ]
    result = compute_topk_kd_loss(
        student_logits=student_logits,
        student_prompt_token_lengths=[1],
        teacher_topk_batch=teacher_topk_batch,
        temperature=2.0,
        invalid_index_policy="skip",
    )
    assert torch.isfinite(result.loss)
    _assert_close(result.metrics["kd_total_token_count"], 6.0)
    _assert_close(result.metrics["kd_valid_token_count"], 2.0)
    _assert_close(result.metrics["kd_invalid_token_count"], 4.0)
    _assert_close(result.metrics["kd_valid_ratio"], 2.0 / 6.0)
    _assert_close(result.metrics["kd_effective_positions"], 1.0)
    _assert_close(result.metrics["kd_skipped_positions"], 1.0)


def test_topk_kd_loss_clamp_invalid_indices_smoke() -> None:
    student_logits = torch.tensor(
        [
            [
                [0.1, 0.2, 0.3, 0.4],
                [0.5, 0.6, 0.7, 0.8],
            ]
        ],
        dtype=torch.float32,
    )
    teacher_topk_batch = [
        {
            "positions": [0],
            "token_ids": [[-3, 2, 99]],
            "logits": [[1.2, 0.7, 0.1]],
        }
    ]
    result = compute_topk_kd_loss(
        student_logits=student_logits,
        student_prompt_token_lengths=[1],
        teacher_topk_batch=teacher_topk_batch,
        temperature=2.0,
        invalid_index_policy="clamp",
    )
    assert torch.isfinite(result.loss)
    _assert_close(result.metrics["kd_total_token_count"], 3.0)
    _assert_close(result.metrics["kd_valid_token_count"], 3.0)
    _assert_close(result.metrics["kd_invalid_token_count"], 2.0)
    _assert_close(result.metrics["kd_effective_positions"], 1.0)
    _assert_close(result.metrics["kd_skipped_positions"], 0.0)


def test_loss_metric_contract_smoke() -> None:
    packet_metadata = [
        {
            "selected_token_count": 12,
            "candidate_token_count": 24,
            "candidate_layer_indices": [12, 16, 20, 24],
            "layer_fusion_weights": [0.2, 0.3, 0.1, 0.4],
            "packet_shape": [1, 8, 16],
            "packet_latent_dim": 16,
        }
    ]
    injection_state = {
        10: {
            "gate_value": 0.42,
            "gate_activation_ratio": 0.55,
            "token_gate_enabled": True,
        },
        18: {
            "gate_value": 0.38,
            "gate_activation_ratio": 0.50,
            "token_gate_enabled": True,
        },
    }
    packet_batch = torch.ones((1, 8, 16), dtype=torch.float32)
    packet_metrics = summarize_packet_and_reader_metrics(
        packet_metadata=packet_metadata,
        injection_state=injection_state,
        packet_batch=packet_batch,
    )
    budget_loss, budget_stats = compute_budget_loss(
        {
            "gate_mean": torch.tensor(0.40),
            "gate_activation_ratio": torch.tensor(0.525),
            "packet_rms": torch.tensor(1.0),
        },
        budget_mode="gate_mean",
        budget_gate_target=0.30,
        budget_packet_rms_target=1.0,
    )
    assert budget_loss is not None
    _, loss_metrics = compose_training_loss(
        ce_loss=torch.tensor(2.0),
        ce_weight=1.0,
        kd_loss=torch.tensor(0.5),
        kd_weight=0.2,
        budget_loss=budget_loss,
        budget_weight=0.4,
    )
    metrics = {
        **packet_metrics,
        **loss_metrics,
        "lambda_kd_current": 0.2,
        "kd_valid_token_count": 5.0,
        "kd_total_token_count": 8.0,
        "kd_valid_ratio": 0.625,
        "kd_skipped_positions": 1.0,
        "kd_effective_positions": 2.0,
        "kd_invalid_token_count": 3.0,
        **budget_stats,
    }
    expected_keys = {
        "loss_total",
        "loss_ce",
        "loss_kd",
        "loss_budget",
        "lambda_kd_current",
        "kd_valid_token_count",
        "kd_total_token_count",
        "kd_valid_ratio",
        "kd_skipped_positions",
        "kd_effective_positions",
        "kd_invalid_token_count",
        "budget_gate_mean",
        "budget_packet_rms",
        "budget_gate_penalty",
        "selected_token_count_mean",
        "candidate_layer_count_mean",
        "packet_slot_count_mean",
        "gate_mean",
    }
    missing = expected_keys.difference(metrics.keys())
    if missing:
        raise AssertionError(f"missing metric keys: {sorted(missing)}")


if __name__ == "__main__":
    test_kd_schedule_static_smoke()
    test_kd_schedule_linear_warmup_smoke()
    test_budget_loss_gate_mean_smoke()
    test_budget_loss_gate_mean_packet_rms_smoke()
    test_loss_stack_modes_smoke()
    test_topk_kd_loss_skip_invalid_indices_smoke()
    test_topk_kd_loss_clamp_invalid_indices_smoke()
    test_loss_metric_contract_smoke()
    print("test_loss_forward.py synthetic smoke: ok")
