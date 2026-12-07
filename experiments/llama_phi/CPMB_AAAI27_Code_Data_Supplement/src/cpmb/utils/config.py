from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class DataPaths:
    raw: Path
    processed: Path
    splits: Path
    truncated: Path


@dataclass(frozen=True)
class CachePaths:
    teacher_logits: Path
    sender_states: Path


@dataclass(frozen=True)
class CheckpointPaths:
    train: Path


@dataclass(frozen=True)
class LogPaths:
    train: Path


@dataclass(frozen=True)
class ProjectPaths:
    project_root: Path
    artifacts_root: Path
    data: DataPaths
    cache: CachePaths
    checkpoints: CheckpointPaths
    logs: LogPaths


def find_project_root(start: str | Path | None = None) -> Path:
    """Locate the CPMB repository root by walking upward from `start`."""

    start_path = Path(start).resolve() if start is not None else Path(__file__).resolve()
    search_roots = [start_path] + list(start_path.parents)

    for candidate in search_roots:
        if (
            (candidate / "artifacts").is_dir()
            and (candidate / "cpmb").is_dir()
            and (candidate / "environment").is_dir()
        ):
            return candidate

    raise FileNotFoundError(
        f"Could not locate CPMB project root from start path: {start_path}"
    )


def get_project_paths(start: str | Path | None = None) -> ProjectPaths:
    """Build a typed view of the repository's main artifact directories."""

    project_root = find_project_root(start)
    artifacts_root = project_root / "artifacts"

    return ProjectPaths(
        project_root=project_root,
        artifacts_root=artifacts_root,
        data=DataPaths(
            raw=artifacts_root / "data" / "raw",
            processed=artifacts_root / "data" / "processed",
            splits=artifacts_root / "data" / "splits",
            truncated=artifacts_root / "data" / "truncated",
        ),
        cache=CachePaths(
            teacher_logits=artifacts_root / "cache" / "teacher_logits",
            sender_states=artifacts_root / "cache" / "sender_states",
        ),
        checkpoints=CheckpointPaths(
            train=artifacts_root / "checkpoints" / "train",
        ),
        logs=LogPaths(
            train=artifacts_root / "logs" / "train",
        ),
    )


def ensure_project_dirs(paths: ProjectPaths | None = None) -> ProjectPaths:
    """Create the core artifact directories if they do not already exist."""

    resolved_paths = paths or get_project_paths()
    dirs_to_create = (
        resolved_paths.data.raw,
        resolved_paths.data.processed,
        resolved_paths.data.splits,
        resolved_paths.data.truncated,
        resolved_paths.cache.teacher_logits,
        resolved_paths.cache.sender_states,
        resolved_paths.checkpoints.train,
        resolved_paths.logs.train,
    )

    for directory in dirs_to_create:
        directory.mkdir(parents=True, exist_ok=True)

    return resolved_paths


def load_yaml_config(config_path: str | Path) -> dict[str, Any]:
    """Load a YAML config file into a plain Python dictionary."""

    try:
        import yaml
    except ImportError as exc:
        raise ImportError(
            "PyYAML is required to load YAML config files. Install dependencies first."
        ) from exc

    path = Path(config_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Config file does not exist: {path}")

    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}

    if not isinstance(data, dict):
        raise ValueError(f"Expected a YAML mapping at {path}, got: {type(data)!r}")

    return data
