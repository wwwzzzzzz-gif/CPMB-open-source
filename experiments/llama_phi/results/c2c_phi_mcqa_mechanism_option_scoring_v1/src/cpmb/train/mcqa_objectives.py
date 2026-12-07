from __future__ import annotations

import torch
import torch.nn.functional as F


OPTION_LABELS = ["A", "B", "C", "D"]
OPTION_TO_INDEX = {label: index for index, label in enumerate(OPTION_LABELS)}


def option_indices_from_answers(answers: list[str], device: torch.device) -> torch.Tensor:
    indices = []
    for answer in answers:
        normalized = answer.strip().upper()
        if normalized not in OPTION_TO_INDEX:
            raise ValueError(f"Unsupported MCQA answer label: {answer!r}")
        indices.append(OPTION_TO_INDEX[normalized])
    return torch.tensor(indices, device=device, dtype=torch.long)


def compute_option_ce_loss(
    option_scores: torch.Tensor,
    gold_indices: torch.Tensor,
    sample_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    option_logprobs = F.log_softmax(option_scores, dim=-1)
    per_sample_loss = F.nll_loss(
        option_logprobs,
        gold_indices,
        reduction="none",
    )
    if sample_weights is None:
        return per_sample_loss.mean()
    weights = sample_weights.to(device=option_scores.device, dtype=option_scores.dtype)
    return (per_sample_loss * weights).sum() / weights.clamp_min(1e-8).sum()


def compute_option_kd_loss(
    student_option_logprobs: torch.Tensor,
    teacher_option_logits: torch.Tensor,
    temperature: float,
    sample_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    if temperature <= 0:
        raise ValueError("temperature must be positive.")
    student_log_probs = F.log_softmax(student_option_logprobs / temperature, dim=-1)
    teacher_probs = F.softmax(teacher_option_logits / temperature, dim=-1)
    per_sample_loss = F.kl_div(
        student_log_probs,
        teacher_probs,
        reduction="none",
    ).sum(dim=-1) * (temperature**2)
    if sample_weights is None:
        return per_sample_loss.mean()
    weights = sample_weights.to(device=student_option_logprobs.device, dtype=student_option_logprobs.dtype)
    return (per_sample_loss * weights).sum() / weights.clamp_min(1e-8).sum()


def compute_packet_contrastive_loss(
    correct_option_logprobs: torch.Tensor,
    wrong_option_logprobs: torch.Tensor,
    gold_indices: torch.Tensor,
    margin: float,
) -> torch.Tensor:
    batch_indices = torch.arange(
        correct_option_logprobs.shape[0],
        device=correct_option_logprobs.device,
        dtype=torch.long,
    )
    correct_gold_scores = correct_option_logprobs[batch_indices, gold_indices]
    wrong_gold_scores = wrong_option_logprobs[batch_indices, gold_indices]
    return torch.relu(margin - correct_gold_scores + wrong_gold_scores).mean()
