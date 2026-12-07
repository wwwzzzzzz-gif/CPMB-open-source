from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from cpmb.utils.config import ensure_project_dirs, get_project_paths


def _stringify_paths(data: dict[str, Any]) -> dict[str, Any]:
    normalized: dict[str, Any] = {}
    for key, value in data.items():
        if isinstance(value, Path):
            normalized[key] = str(value)
        else:
            normalized[key] = value
    return normalized


@dataclass(frozen=True)
class TrainExperimentConfig:
    experiment_name: str
    seed: int
    sender_model_name_or_path: str
    receiver_model_name_or_path: str
    train_input_path: Path
    validation_input_path: Path
    train_packet_cache_dir: Path | None
    validation_packet_cache_dir: Path | None
    train_teacher_cache_dir: Path | None
    validation_teacher_cache_dir: Path | None
    output_dir: Path
    validation_results_dir: Path
    device: str
    use_sender_cache_only: bool
    epochs: int
    batch_size: int
    gradient_accumulation_steps: int
    learning_rate: float
    weight_decay: float
    sender_path: str
    reader_path: str
    sender_layer_indices: list[int]
    receiver_inject_layer_indices: list[int]
    packet_length: int
    packet_proj_dim: int
    t_sel: int
    t_cand: int
    candidate_pool_mode: str
    candidate_pool_start_ratio: float
    candidate_pool_end_ratio: float
    selection_window_size: int
    selection_per_window_quota: int
    redundancy_radius: int
    tau_red: float
    lambda_v: float
    lambda_q: float
    lambda_r: float
    eta_v: float
    eta_k: float
    eta_d: float
    sender_projection_rank: int
    packet_pooling_mode: str
    sender_ablation_mode: str
    sender_ablation_seed: int
    receiver_projection_rank: int
    receiver_use_token_gate: bool
    receiver_ablation_mode: str
    receiver_gate_mode: str
    receiver_kv_mapping: str
    receiver_adapter_sharing: str
    max_sender_input_length: int
    max_receiver_input_length: int
    max_train_samples: int | None
    max_validation_samples: int | None
    max_eval_new_tokens: int
    checkpoint_every_steps: int
    log_every_steps: int
    validate_every_steps: int
    max_steps: int | None
    resume_from_checkpoint: Path | None
    save_optimizer_state: bool
    keep_last_n_checkpoints: int
    ce_weight: float
    kd_weight: float
    kd_temperature: float
    kd_schedule_type: str
    kd_lambda_start: float
    kd_lambda_end: float
    kd_warmup_steps: int
    kd_invalid_index_policy: str
    budget_weight: float
    budget_mode: str
    budget_gate_target: float
    budget_packet_rms_target: float
    budget_aware_training: bool
    budget_mask_min_slots: int
    budget_slot_dropout_prob: float

    def to_dict(self) -> dict[str, Any]:
        return _stringify_paths(asdict(self))


@dataclass(frozen=True)
class EvalExperimentConfig:
    experiment_name: str
    seed: int
    sender_model_name_or_path: str
    receiver_model_name_or_path: str
    test_input_path: Path
    test_packet_cache_dir: Path | None
    test_teacher_cache_dir: Path | None
    checkpoint_path: Path | None
    output_path: Path
    summary_output_path: Path
    device: str
    use_sender_cache_only: bool
    max_samples: int | None
    sender_path: str
    reader_path: str
    sender_layer_indices: list[int]
    receiver_inject_layer_indices: list[int]
    packet_length: int
    packet_proj_dim: int
    t_sel: int
    t_cand: int
    candidate_pool_mode: str
    candidate_pool_start_ratio: float
    candidate_pool_end_ratio: float
    selection_window_size: int
    selection_per_window_quota: int
    redundancy_radius: int
    tau_red: float
    lambda_v: float
    lambda_q: float
    lambda_r: float
    eta_v: float
    eta_k: float
    eta_d: float
    sender_projection_rank: int
    packet_pooling_mode: str
    sender_ablation_mode: str
    sender_ablation_seed: int
    receiver_projection_rank: int
    receiver_use_token_gate: bool
    receiver_ablation_mode: str
    receiver_gate_mode: str
    receiver_kv_mapping: str
    receiver_adapter_sharing: str
    max_sender_input_length: int
    max_receiver_input_length: int
    max_new_tokens: int
    kd_weight: float
    kd_schedule_type: str
    kd_lambda_start: float
    kd_lambda_end: float
    kd_warmup_steps: int
    kd_invalid_index_policy: str
    budget_weight: float
    budget_mode: str
    budget_gate_target: float
    budget_packet_rms_target: float
    packet_perturbation_mode: str
    shuffle_seed: int
    random_packet_std: float
    random_packet_mode: str
    mismatch_offset: int
    communication_budget_mode: str
    budget_mask_mode: str
    eval_packet_slots: int | None
    eval_packet_dim: int | None
    budget_bytes_per_element: int
    text_baseline_score: float | None
    full_budget_score: float | None
    no_comm_score: float | None
    full_kv_num_layers: int
    full_kv_num_kv_heads: int
    full_kv_head_dim: int
    dataset_name: str | None
    split: str | None

    def to_dict(self) -> dict[str, Any]:
        return _stringify_paths(asdict(self))


@dataclass(frozen=True)
class SenderCacheBuildConfig:
    sender_model_name_or_path: str
    input_path: Path
    output_dir: Path
    device: str
    sender_layer_indices: list[int]
    max_sender_input_length: int
    max_samples: int | None
    overwrite: bool

    def to_dict(self) -> dict[str, Any]:
        return _stringify_paths(asdict(self))


@dataclass(frozen=True)
class TeacherCacheBuildConfig:
    teacher_model_name_or_path: str
    input_path: Path
    output_dir: Path
    device: str
    teacher_max_input_length: int
    top_k: int
    teacher_temperature: float
    max_samples: int | None
    overwrite: bool

    def to_dict(self) -> dict[str, Any]:
        return _stringify_paths(asdict(self))


@dataclass(frozen=True)
class BaselineEvalConfig:
    experiment_name: str
    seed: int
    baseline_kind: str
    model_name_or_path: str
    input_path: Path
    output_path: Path
    summary_output_path: Path
    device: str
    baseline_max_input_length: int
    max_new_tokens: int
    max_samples: int | None

    def to_dict(self) -> dict[str, Any]:
        return _stringify_paths(asdict(self))


@dataclass(frozen=True)
class LlamaMistralV03ExperimentPreset:
    experiment_name: str
    seed: int
    sender_model_name_or_path: str
    receiver_model_name_or_path: str
    teacher_model_name_or_path: str
    train_input_path: Path
    validation_input_path: Path
    test_input_path: Path
    train_sender_cache_dir: Path
    validation_sender_cache_dir: Path
    test_sender_cache_dir: Path
    train_teacher_cache_dir: Path
    validation_teacher_cache_dir: Path
    test_teacher_cache_dir: Path
    checkpoints_dir: Path
    validation_results_dir: Path
    test_results_dir: Path
    student_max_sender_input_length: int
    teacher_max_input_length: int
    baseline_max_input_length: int
    max_receiver_input_length: int
    sender_path: str
    reader_path: str
    sender_layer_indices: list[int]
    receiver_inject_layer_indices: list[int]
    packet_length: int
    packet_proj_dim: int
    t_sel: int
    t_cand: int
    candidate_pool_mode: str
    candidate_pool_start_ratio: float
    candidate_pool_end_ratio: float
    selection_window_size: int
    selection_per_window_quota: int
    redundancy_radius: int
    tau_red: float
    lambda_v: float
    lambda_q: float
    lambda_r: float
    eta_v: float
    eta_k: float
    eta_d: float
    sender_projection_rank: int
    packet_pooling_mode: str
    sender_ablation_mode: str
    sender_ablation_seed: int
    receiver_projection_rank: int
    receiver_use_token_gate: bool
    receiver_ablation_mode: str
    receiver_gate_mode: str
    receiver_kv_mapping: str
    receiver_adapter_sharing: str
    kd_top_k: int
    kd_temperature: float
    ce_weight: float
    kd_weight: float
    kd_schedule_type: str
    kd_lambda_start: float
    kd_lambda_end: float
    kd_warmup_steps: int
    kd_invalid_index_policy: str
    budget_weight: float
    budget_mode: str
    budget_gate_target: float
    budget_packet_rms_target: float
    batch_size: int
    gradient_accumulation_steps: int
    epochs: int
    validate_every_steps: int
    checkpoint_every_steps: int
    log_every_steps: int
    max_eval_new_tokens: int

    def to_dict(self) -> dict[str, Any]:
        return _stringify_paths(asdict(self))


def resolve_default_train_cache_dir() -> Path:
    paths = ensure_project_dirs()
    return paths.cache.sender_states / "qasper_train"


def resolve_default_validation_cache_dir() -> Path:
    paths = ensure_project_dirs()
    return paths.cache.sender_states / "qasper_validation"


def resolve_default_test_cache_dir() -> Path:
    paths = ensure_project_dirs()
    return paths.cache.sender_states / "qasper_test"


def resolve_default_train_teacher_cache_dir() -> Path:
    paths = ensure_project_dirs()
    return paths.cache.teacher_logits / "qasper_train"


def resolve_default_validation_teacher_cache_dir() -> Path:
    paths = ensure_project_dirs()
    return paths.cache.teacher_logits / "qasper_validation"


def resolve_default_test_teacher_cache_dir() -> Path:
    paths = ensure_project_dirs()
    return paths.cache.teacher_logits / "qasper_test"


def resolve_default_validation_results_dir(experiment_name: str) -> Path:
    paths = ensure_project_dirs()
    return paths.artifacts_root / "results" / "validation" / experiment_name


def resolve_default_test_results_dir(experiment_name: str) -> Path:
    paths = ensure_project_dirs()
    return paths.artifacts_root / "results" / "test" / experiment_name


def resolve_default_truncated_dataset_path(
    split: str,
    truncated_suffix: str,
) -> Path:
    paths = get_project_paths()
    return paths.data.truncated / "qasper" / f"qasper_{split}_{truncated_suffix}.jsonl"


def resolve_llama_mistral_v03_preset(
    sender_model_name_or_path: str,
    receiver_model_name_or_path: str,
    teacher_model_name_or_path: str | None = None,
    experiment_name: str = "llama_mistral_v03",
) -> LlamaMistralV03ExperimentPreset:
    paths = ensure_project_dirs()
    teacher_model = teacher_model_name_or_path or receiver_model_name_or_path
    return LlamaMistralV03ExperimentPreset(
        experiment_name=experiment_name,
        seed=42,
        sender_model_name_or_path=sender_model_name_or_path,
        receiver_model_name_or_path=receiver_model_name_or_path,
        teacher_model_name_or_path=teacher_model,
        train_input_path=resolve_default_truncated_dataset_path("train", "trunc16384"),
        validation_input_path=resolve_default_truncated_dataset_path("validation", "trunc16384"),
        test_input_path=resolve_default_truncated_dataset_path("test", "trunc16384"),
        train_sender_cache_dir=paths.cache.sender_states / "llama_mistral_v03" / "qasper_train",
        validation_sender_cache_dir=paths.cache.sender_states / "llama_mistral_v03" / "qasper_validation",
        test_sender_cache_dir=paths.cache.sender_states / "llama_mistral_v03" / "qasper_test",
        train_teacher_cache_dir=paths.cache.teacher_logits / "llama_mistral_v03" / "qasper_train",
        validation_teacher_cache_dir=paths.cache.teacher_logits / "llama_mistral_v03" / "qasper_validation",
        test_teacher_cache_dir=paths.cache.teacher_logits / "llama_mistral_v03" / "qasper_test",
        checkpoints_dir=paths.checkpoints.train / experiment_name,
        validation_results_dir=paths.artifacts_root / "results" / "validation" / experiment_name,
        test_results_dir=paths.artifacts_root / "results" / "test" / experiment_name,
        student_max_sender_input_length=16384,
        teacher_max_input_length=16384,
        baseline_max_input_length=16384,
        max_receiver_input_length=4096,
        sender_path="final_v2",
        reader_path="final_v2",
        sender_layer_indices=[12, 16, 20, 24],
        receiver_inject_layer_indices=[10, 18, 26],
        packet_length=32,
        packet_proj_dim=256,
        t_sel=192,
        t_cand=288,
        candidate_pool_mode="auto_band",
        candidate_pool_start_ratio=0.35,
        candidate_pool_end_ratio=0.80,
        selection_window_size=256,
        selection_per_window_quota=1,
        redundancy_radius=6,
        tau_red=0.90,
        lambda_v=0.55,
        lambda_q=0.30,
        lambda_r=0.15,
        eta_v=0.45,
        eta_k=0.20,
        eta_d=0.35,
        sender_projection_rank=64,
        packet_pooling_mode="low_rank_v1",
        sender_ablation_mode="full",
        sender_ablation_seed=42,
        receiver_projection_rank=64,
        receiver_use_token_gate=True,
        receiver_ablation_mode="full",
        receiver_gate_mode="learned",
        receiver_kv_mapping="separate",
        receiver_adapter_sharing="per_layer",
        kd_top_k=64,
        kd_temperature=2.0,
        ce_weight=1.0,
        kd_weight=0.2,
        kd_schedule_type="static",
        kd_lambda_start=0.2,
        kd_lambda_end=0.2,
        kd_warmup_steps=0,
        kd_invalid_index_policy="skip",
        budget_weight=0.0,
        budget_mode="off",
        budget_gate_target=0.30,
        budget_packet_rms_target=1.0,
        batch_size=1,
        gradient_accumulation_steps=16,
        epochs=3,
        validate_every_steps=500,
        checkpoint_every_steps=500,
        log_every_steps=10,
        max_eval_new_tokens=64,
    )
