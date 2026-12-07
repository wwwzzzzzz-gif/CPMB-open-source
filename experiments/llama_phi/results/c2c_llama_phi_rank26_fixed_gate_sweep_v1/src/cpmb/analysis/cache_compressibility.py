from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import torch
except ImportError as exc:  # pragma: no cover - handled at CLI startup.
    torch = None  # type: ignore[assignment]
    TORCH_IMPORT_ERROR = exc
else:
    TORCH_IMPORT_ERROR = None


CACHE_EXTENSIONS = (".pt", ".pth", ".bin", ".safetensors", ".jsonl")
DEFAULT_OUTPUT_DIR = Path("outputs/analysis/cache_compressibility_v01/openbookqa")


@dataclass(frozen=True)
class MatrixKey:
    layer: str
    cache_type: str
    token_mode: str
    aggregate: bool = False

    def as_tuple(self) -> tuple[str, str, str, bool]:
        return self.layer, self.cache_type, self.token_mode, self.aggregate


def require_torch() -> Any:
    if torch is None:
        raise ImportError(
            "cache_compressibility requires torch. Activate the CPMB environment "
            "used for cache building/training before running this analysis."
        ) from TORCH_IMPORT_ERROR
    return torch


def parse_csv_list(raw_value: str | None) -> list[str]:
    if not raw_value:
        return []
    return [item.strip() for item in raw_value.split(",") if item.strip()]


def parse_layers(raw_value: str | None) -> list[int]:
    values = parse_csv_list(raw_value)
    return [int(value) for value in values]


def parse_bool(raw_value: str | bool) -> bool:
    if isinstance(raw_value, bool):
        return raw_value
    normalized = raw_value.strip().lower()
    if normalized in {"1", "true", "yes", "y"}:
        return True
    if normalized in {"0", "false", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected a boolean value, got: {raw_value}")


def read_jsonl_ids(path: Path, max_samples: int | None) -> list[str]:
    if not path.is_file():
        return []
    sample_ids: list[str] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if max_samples is not None and len(sample_ids) >= max_samples:
                break
            line = line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            sample_id = payload.get("id") or payload.get("sample_id") or payload.get("qid")
            if sample_id is not None:
                sample_ids.append(str(sample_id))
    return sample_ids


def discover_cache_files(
    cache_dir: Path,
    data_file: Path | None,
    max_samples: int | None,
) -> list[Path]:
    if cache_dir.is_file():
        return [cache_dir]
    if not cache_dir.is_dir():
        raise FileNotFoundError(f"Sender cache path does not exist: {cache_dir}")

    selected_paths: list[Path] = []
    if data_file is not None:
        for sample_id in read_jsonl_ids(data_file, max_samples):
            for extension in CACHE_EXTENSIONS:
                candidate = cache_dir / f"{sample_id}{extension}"
                if candidate.is_file():
                    selected_paths.append(candidate)
                    break
            if max_samples is not None and len(selected_paths) >= max_samples:
                break
    if selected_paths:
        return selected_paths

    paths = [
        path
        for extension in CACHE_EXTENSIONS
        for path in cache_dir.glob(f"*{extension}")
        if path.is_file()
    ]
    paths = sorted(paths)
    if max_samples is not None:
        paths = paths[:max_samples]
    if not paths:
        raise FileNotFoundError(
            f"No supported cache files ({', '.join(CACHE_EXTENSIONS)}) found in: {cache_dir}"
        )
    return paths


def load_cache_payload(path: Path) -> Any:
    require_torch()
    suffix = path.suffix.lower()
    if suffix in {".pt", ".pth", ".bin"}:
        try:
            return torch.load(path, map_location="cpu", weights_only=False)
        except TypeError:
            return torch.load(path, map_location="cpu")
    if suffix == ".safetensors":
        try:
            from safetensors.torch import load_file
        except ImportError as exc:
            raise ImportError(
                "safetensors cache files require the safetensors package."
            ) from exc
        return load_file(str(path), device="cpu")
    if suffix == ".jsonl":
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    return json.loads(line)
        raise ValueError(f"JSONL cache file is empty: {path}")
    raise ValueError(f"Unsupported cache extension for {path}")


def describe_schema(value: Any, depth: int = 0, max_depth: int = 3) -> Any:
    require_torch()
    if torch.is_tensor(value):
        return {
            "type": "Tensor",
            "shape": list(value.shape),
            "dtype": str(value.dtype),
        }
    if isinstance(value, dict):
        if depth >= max_depth:
            return {"type": "dict", "keys": [str(key) for key in list(value.keys())[:20]]}
        return {
            "type": "dict",
            "keys": [str(key) for key in list(value.keys())[:20]],
            "items": {
                str(key): describe_schema(item, depth + 1, max_depth)
                for key, item in list(value.items())[:12]
            },
        }
    if isinstance(value, (list, tuple)):
        if depth >= max_depth:
            return {"type": type(value).__name__, "len": len(value)}
        return {
            "type": type(value).__name__,
            "len": len(value),
            "items": [describe_schema(item, depth + 1, max_depth) for item in value[:4]],
        }
    return {"type": type(value).__name__, "repr": repr(value)[:160]}


def maybe_tensor(value: Any) -> Any | None:
    require_torch()
    if torch.is_tensor(value):
        return value.detach().cpu()
    if isinstance(value, (list, tuple)):
        try:
            tensor = torch.as_tensor(value)
        except (TypeError, ValueError):
            return None
        if tensor.ndim > 0 and tensor.dtype.is_floating_point:
            return tensor.detach().cpu()
    return None


def normalize_token_matrix(value: Any, source: str) -> Any:
    require_torch()
    tensor = maybe_tensor(value)
    if tensor is None:
        raise TypeError(f"{source} is not a torch tensor; got {type(value)!r}")
    tensor = tensor.detach().cpu()
    if tensor.ndim == 2:
        matrix = tensor
    elif tensor.ndim == 3:
        # Common KV layout after removing batch: [heads, seq, head_dim].
        matrix = tensor.permute(1, 0, 2).contiguous().reshape(tensor.shape[1], -1)
    elif tensor.ndim == 4:
        # Common raw KV layout: [batch, heads, seq, head_dim].
        matrix = tensor.permute(0, 2, 1, 3).contiguous().reshape(-1, tensor.shape[1] * tensor.shape[3])
    else:
        raise ValueError(
            f"Unsupported tensor rank for {source}: shape={tuple(tensor.shape)}. "
            "Expected [seq, hidden], [heads, seq, head_dim], or "
            "[batch, heads, seq, head_dim]."
        )
    if matrix.numel() == 0:
        raise ValueError(f"{source} normalized to an empty matrix.")
    return matrix.to(dtype=torch.float32)


def parse_layer_key(value: Any, fallback: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return fallback


def normalize_layer_map(layer_map: Any, cache_type: str) -> dict[int, Any]:
    if not isinstance(layer_map, dict):
        raise TypeError(f"{cache_type} layer map must be a dict, got {type(layer_map)!r}")
    normalized: dict[int, Any] = {}
    for fallback, (layer_key, tensor) in enumerate(layer_map.items()):
        layer_id = parse_layer_key(layer_key, fallback)
        normalized[layer_id] = normalize_token_matrix(
            tensor,
            source=f"{cache_type}[{layer_key}]",
        )
    return normalized


def merge_layer_entry(target: dict[int, dict[str, Any]], layer: int, cache_type: str, matrix: Any) -> None:
    target.setdefault(layer, {})[cache_type] = matrix


def normalize_from_past_key_values(value: Any) -> dict[int, dict[str, Any]]:
    require_torch()
    result: dict[int, dict[str, Any]] = {}
    tensor = maybe_tensor(value)
    if tensor is not None:
        if tensor.ndim == 5 and tensor.shape[1] >= 2:
            for layer_id in range(int(tensor.shape[0])):
                merge_layer_entry(result, layer_id, "key", normalize_token_matrix(tensor[layer_id, 0], f"past_key_values[{layer_id}].key"))
                merge_layer_entry(result, layer_id, "value", normalize_token_matrix(tensor[layer_id, 1], f"past_key_values[{layer_id}].value"))
            return result
        raise ValueError(
            "Tensor past_key_values must have shape [num_layers, 2, heads, seq, head_dim]; "
            f"got {tuple(tensor.shape)}"
        )

    if not isinstance(value, (list, tuple)):
        raise TypeError(f"past_key_values must be tensor/list/tuple, got {type(value)!r}")
    for layer_id, layer_cache in enumerate(value):
        if not isinstance(layer_cache, (list, tuple)) or len(layer_cache) < 2:
            raise TypeError(
                f"past_key_values layer {layer_id} must be a (key, value) pair; "
                f"got {type(layer_cache)!r}"
            )
        merge_layer_entry(result, layer_id, "key", normalize_token_matrix(layer_cache[0], f"past_key_values[{layer_id}].key"))
        merge_layer_entry(result, layer_id, "value", normalize_token_matrix(layer_cache[1], f"past_key_values[{layer_id}].value"))
    return result


def normalize_cache_payload(payload: Any) -> dict[int, dict[str, Any]]:
    if isinstance(payload, dict):
        if "sender_states" in payload:
            return normalize_cache_payload(payload["sender_states"])
        if "past_key_values" in payload:
            return normalize_from_past_key_values(payload["past_key_values"])

        value_map = None
        key_map = None
        for name in ("layer_values", "values", "value", "v_cache"):
            if name in payload:
                value_map = payload[name]
                break
        for name in ("layer_keys", "keys", "key", "k_cache"):
            if name in payload:
                key_map = payload[name]
                break
        if value_map is not None or key_map is not None:
            result: dict[int, dict[str, Any]] = {}
            if isinstance(value_map, dict):
                for layer, matrix in normalize_layer_map(value_map, "value").items():
                    merge_layer_entry(result, layer, "value", matrix)
            elif value_map is not None:
                merge_layer_entry(result, 0, "value", normalize_token_matrix(value_map, "value"))
            if isinstance(key_map, dict):
                for layer, matrix in normalize_layer_map(key_map, "key").items():
                    merge_layer_entry(result, layer, "key", matrix)
            elif key_map is not None:
                merge_layer_entry(result, 0, "key", normalize_token_matrix(key_map, "key"))
            return result

        layer_like: dict[int, dict[str, Any]] = {}
        for fallback, (raw_layer, entry) in enumerate(payload.items()):
            if not isinstance(entry, dict):
                continue
            layer = parse_layer_key(raw_layer, fallback)
            if "value" in entry or "key" in entry:
                if "value" in entry:
                    merge_layer_entry(layer_like, layer, "value", normalize_token_matrix(entry["value"], f"{raw_layer}.value"))
                if "key" in entry:
                    merge_layer_entry(layer_like, layer, "key", normalize_token_matrix(entry["key"], f"{raw_layer}.key"))
        if layer_like:
            return layer_like

    if isinstance(payload, (list, tuple)):
        return normalize_from_past_key_values(payload)

    raise ValueError(
        "Unsupported sender cache schema. Use --inspect-only to print the sample structure."
    )


def inspect_cache(cache_dir: Path, data_file: Path | None, max_samples: int | None) -> None:
    files = discover_cache_files(cache_dir, data_file, max_samples=1 if max_samples is None else min(max_samples, 1))
    first = files[0]
    payload = load_cache_payload(first)
    print(f"[cache_compressibility] inspect path: {first}")
    print(json.dumps(describe_schema(payload), ensure_ascii=False, indent=2))
    try:
        normalized = normalize_cache_payload(payload)
    except Exception as exc:
        print(f"[cache_compressibility] normalized schema: FAILED: {exc}", file=sys.stderr)
        return
    normalized_schema = {
        str(layer): {
            cache_type: list(matrix.shape)
            for cache_type, matrix in entries.items()
        }
        for layer, entries in normalized.items()
    }
    print("[cache_compressibility] normalized layer schema:")
    print(json.dumps(normalized_schema, ensure_ascii=False, indent=2))


def select_tokens(matrix: Any, mode: str, max_tokens: int | None, generator: Any) -> Any:
    require_torch()
    num_tokens = int(matrix.shape[0])
    if num_tokens == 0:
        return matrix
    if mode == "all":
        return matrix
    limit = num_tokens if max_tokens is None else min(num_tokens, max_tokens)
    if mode == "first":
        return matrix[:limit]
    if mode == "last":
        return matrix[-limit:]
    if mode == "random":
        indices = torch.randperm(num_tokens, generator=generator)[:limit]
        indices, _ = torch.sort(indices)
        return matrix[indices]
    raise ValueError(f"Unsupported token mode: {mode}")


def collect_feature_matrices(args: argparse.Namespace) -> dict[MatrixKey, list[Any]]:
    require_torch()
    files = discover_cache_files(args.sender_cache_dir, args.data_file, args.max_samples)
    requested_layers = parse_layers(args.layers)
    cache_types = parse_csv_list(args.cache_types)
    token_modes = parse_csv_list(args.token_modes)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(args.seed)
    random.seed(args.seed)

    matrices: dict[MatrixKey, list[Any]] = {}
    skipped = 0
    for index, path in enumerate(files, start=1):
        try:
            payload = load_cache_payload(path)
            normalized = normalize_cache_payload(payload)
        except Exception as exc:
            skipped += 1
            print(f"[cache_compressibility] skip unreadable cache {path}: {exc}", file=sys.stderr)
            if skipped <= 3:
                try:
                    print(json.dumps(describe_schema(load_cache_payload(path)), ensure_ascii=False, indent=2), file=sys.stderr)
                except Exception:
                    pass
            continue
        layer_ids = requested_layers or sorted(normalized.keys())
        for layer in layer_ids:
            if layer not in normalized:
                continue
            for cache_type in cache_types:
                matrix = normalized[layer].get(cache_type)
                if matrix is None:
                    continue
                for token_mode in token_modes:
                    selected = select_tokens(matrix, token_mode, args.max_tokens_per_sample, generator)
                    matrices.setdefault(MatrixKey(str(layer), cache_type, token_mode), []).append(selected)
        if index % 50 == 0:
            print(f"[cache_compressibility] loaded {index}/{len(files)} cache files")

    if not matrices:
        raise RuntimeError(
            "No feature matrices were collected. Check --layers, --cache-types, "
            "--token-modes, and the sender cache schema with --inspect-only."
        )

    if args.aggregate_mode == "stack_layers_as_samples":
        aggregate_layer = ",".join(str(layer) for layer in requested_layers) if requested_layers else "all"
        for cache_type in cache_types:
            for token_mode in token_modes:
                aggregate_parts: list[Any] = []
                for layer in requested_layers or sorted({int(key.layer) for key in matrices if key.layer.isdigit()}):
                    aggregate_parts.extend(matrices.get(MatrixKey(str(layer), cache_type, token_mode), []))
                if aggregate_parts:
                    matrices[MatrixKey(aggregate_layer, cache_type, token_mode, aggregate=True)] = aggregate_parts

    print(
        "[cache_compressibility] collected matrices: "
        + json.dumps(
            {
                "|".join(map(str, key.as_tuple())): len(parts)
                for key, parts in matrices.items()
            },
            ensure_ascii=False,
        )
    )
    return matrices


def compute_svd_metrics(key: MatrixKey, parts: list[Any], center: bool) -> dict[str, Any]:
    require_torch()
    x = torch.cat(parts, dim=0).to(dtype=torch.float32, device="cpu")
    if x.ndim != 2:
        raise ValueError(f"Expected a 2D feature matrix, got shape={tuple(x.shape)}")
    num_tokens = int(x.shape[0])
    hidden_dim = int(x.shape[1])
    if num_tokens < 2:
        raise ValueError(f"Need at least two tokens for covariance SVD, got {num_tokens}")
    if center:
        x = x - x.mean(dim=0, keepdim=True)
    covariance = x.T.matmul(x) / max(num_tokens - 1, 1)
    eigvals = torch.linalg.eigvalsh(covariance).flip(0).clamp_min(0.0)
    positive = eigvals[eigvals > 0]
    if int(positive.numel()) == 0:
        energy = torch.zeros_like(eigvals)
        cumulative = energy
        effective_rank = 0.0
    else:
        total = positive.sum()
        energy_positive = positive / total
        energy = torch.zeros_like(eigvals)
        energy[: int(energy_positive.numel())] = energy_positive
        cumulative = torch.cumsum(energy, dim=0)
        entropy = -(energy_positive * torch.log(energy_positive.clamp_min(1e-12))).sum()
        effective_rank = float(torch.exp(entropy).item())

    def rank_at(threshold: float) -> int:
        if cumulative.numel() == 0 or float(cumulative[-1].item()) <= 0:
            return 0
        hits = torch.nonzero(cumulative >= threshold, as_tuple=False)
        return int(hits[0].item()) + 1 if int(hits.numel()) else int(cumulative.numel())

    singular_values = torch.sqrt(eigvals * max(num_tokens - 1, 1))
    return {
        "layer": key.layer,
        "cache_type": key.cache_type,
        "token_mode": key.token_mode,
        "aggregate": key.aggregate,
        "num_tokens": num_tokens,
        "hidden_dim": hidden_dim,
        "centered": center,
        "r80": rank_at(0.80),
        "r90": rank_at(0.90),
        "r95": rank_at(0.95),
        "effective_rank": effective_rank,
        "singular_values": [float(value) for value in singular_values.tolist()],
        "explained_energy": [float(value) for value in energy.tolist()],
        "cumulative_energy": [float(value) for value in cumulative.tolist()],
    }


def write_metrics(output_dir: Path, metrics: list[dict[str, Any]], config: dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {"config": config, "metrics": metrics}
    (output_dir / "svd_metrics.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    columns = [
        "layer",
        "cache_type",
        "token_mode",
        "aggregate",
        "num_tokens",
        "hidden_dim",
        "centered",
        "r80",
        "r90",
        "r95",
        "effective_rank",
    ]
    with (output_dir / "svd_metrics.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in metrics:
            writer.writerow({column: row.get(column, "") for column in columns})


def metric_label(row: dict[str, Any]) -> str:
    prefix = "aggregate" if row.get("aggregate") else f"layer {row.get('layer')}"
    return f"{prefix} {row.get('cache_type')} {row.get('token_mode')}"


def plot_cumulative(metrics: list[dict[str, Any]], output_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    preferred = [
        ("value", "all", True),
        ("key", "all", True),
        ("value", "random", True),
        ("value", "last", True),
    ]
    rows: list[dict[str, Any]] = []
    for cache_type, token_mode, aggregate in preferred:
        match = next(
            (
                row
                for row in metrics
                if row["cache_type"] == cache_type
                and row["token_mode"] == token_mode
                and bool(row["aggregate"]) == aggregate
            ),
            None,
        )
        if match is not None:
            rows.append(match)
    if not rows:
        rows = metrics[: min(6, len(metrics))]

    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    for row in rows:
        cumulative = row.get("cumulative_energy", [])
        if not cumulative:
            continue
        ranks = list(range(1, len(cumulative) + 1))
        ax.plot(ranks, cumulative, label=metric_label(row), linewidth=1.8)
    ax.set_xlabel("Rank")
    ax.set_ylabel("Cumulative Explained Energy")
    ax.set_title("Sender Cache SVD Cumulative Energy")
    ax.set_ylim(0.0, 1.02)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output_dir / "fig_svd_cumulative.png", dpi=240)
    fig.savefig(output_dir / "fig_svd_cumulative.pdf")
    plt.close(fig)


def plot_by_layer(metrics: list[dict[str, Any]], output_dir: Path, field: str, filename: str, ylabel: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [
        row
        for row in metrics
        if not row.get("aggregate")
        and row.get("token_mode") == "all"
        and str(row.get("layer", "")).lstrip("-").isdigit()
        and row.get("cache_type") in {"value", "key"}
    ]
    if not rows:
        return
    by_type: dict[str, list[tuple[int, float]]] = {"value": [], "key": []}
    for row in rows:
        by_type[str(row["cache_type"])].append((int(row["layer"]), float(row[field])))

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for cache_type, values in by_type.items():
        if not values:
            continue
        values = sorted(values)
        ax.plot(
            [item[0] for item in values],
            [item[1] for item in values],
            marker="o",
            linewidth=1.8,
            label=f"{cache_type}-cache",
        )
    ax.set_xlabel("Sender Layer")
    ax.set_ylabel(ylabel)
    ax.set_title(f"{ylabel} by Sender Layer")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / f"{filename}.png", dpi=240)
    fig.savefig(output_dir / f"{filename}.pdf")
    plt.close(fig)


def write_plots(output_dir: Path, metrics: list[dict[str, Any]]) -> None:
    try:
        plot_cumulative(metrics, output_dir)
        plot_by_layer(
            metrics,
            output_dir,
            field="effective_rank",
            filename="fig_effective_rank_by_layer",
            ylabel="Effective Rank",
        )
        plot_by_layer(
            metrics,
            output_dir,
            field="r90",
            filename="fig_r90_by_layer",
            ylabel="r90",
        )
    except ImportError as exc:
        message = (
            "matplotlib is not installed; CSV/JSON metrics were written, "
            f"but figures were not generated: {exc}"
        )
        print(f"[cache_compressibility] {message}", file=sys.stderr)
        (output_dir / "README_missing_figures.txt").write_text(message + "\n", encoding="utf-8")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Analyze sender cache SVD compressibility.")
    parser.add_argument("--dataset", default="openbookqa")
    parser.add_argument("--split", default="validation")
    parser.add_argument("--data-file", type=Path, default=Path("artifacts/data/processed/openbookqa/additional/openbookqa_validation.jsonl"))
    parser.add_argument("--sender-cache-dir", type=Path, default=Path("artifacts/cache/sender_states/openbookqa_mcqa_v01/openbookqa_validation"))
    parser.add_argument("--layers", default="12,16,20,24")
    parser.add_argument("--cache-types", default="value,key")
    parser.add_argument("--token-modes", default="all,first,random,last")
    parser.add_argument("--max-samples", type=int, default=500)
    parser.add_argument("--max-tokens-per-sample", type=int, default=128)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--center", type=parse_bool, default=True)
    parser.add_argument("--aggregate-mode", choices=("none", "stack_layers_as_samples"), default="stack_layers_as_samples")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--inspect-only", action="store_true")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    try:
        require_torch()
    except ImportError as exc:
        print(f"[cache_compressibility] {exc}", file=sys.stderr)
        raise SystemExit(2) from None
    args.data_file = args.data_file.expanduser().resolve() if args.data_file is not None else None
    args.sender_cache_dir = args.sender_cache_dir.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()
    if args.max_samples is not None and args.max_samples <= 0:
        raise ValueError("--max-samples must be positive when provided.")
    if args.max_tokens_per_sample is not None and args.max_tokens_per_sample <= 0:
        raise ValueError("--max-tokens-per-sample must be positive when provided.")

    if args.inspect_only:
        inspect_cache(args.sender_cache_dir, args.data_file, args.max_samples)
        return

    matrices = collect_feature_matrices(args)
    metrics = [
        compute_svd_metrics(key, parts, center=args.center)
        for key, parts in sorted(matrices.items(), key=lambda item: item[0].as_tuple())
    ]
    config = {
        "dataset": args.dataset,
        "split": args.split,
        "data_file": str(args.data_file) if args.data_file is not None else None,
        "sender_cache_dir": str(args.sender_cache_dir),
        "layers": parse_layers(args.layers),
        "cache_types": parse_csv_list(args.cache_types),
        "token_modes": parse_csv_list(args.token_modes),
        "max_samples": args.max_samples,
        "max_tokens_per_sample": args.max_tokens_per_sample,
        "center": args.center,
        "aggregate_mode": args.aggregate_mode,
        "seed": args.seed,
    }
    write_metrics(args.output_dir, metrics, config)
    write_plots(args.output_dir, metrics)
    print(f"[cache_compressibility] wrote {args.output_dir / 'svd_metrics.json'}")
    print(f"[cache_compressibility] wrote {args.output_dir / 'svd_metrics.csv'}")


if __name__ == "__main__":
    main()
