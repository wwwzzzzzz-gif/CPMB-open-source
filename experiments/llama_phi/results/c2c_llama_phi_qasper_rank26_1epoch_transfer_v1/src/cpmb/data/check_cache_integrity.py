from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

try:
    from cpmb.data.packet_cache import SenderStateCache
    from cpmb.data.teacher_cache import TeacherTopKCache
except ImportError:
    sys.path.append(str(Path(__file__).resolve().parents[2]))
    from cpmb.data.packet_cache import SenderStateCache
    from cpmb.data.teacher_cache import TeacherTopKCache


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Lightweight cache readability checker for sender/teacher caches."
    )
    parser.add_argument("--cache_type", choices=("sender", "teacher"), required=True)
    parser.add_argument("--cache_dir", type=Path, required=True)
    parser.add_argument(
        "--max_files",
        type=int,
        default=None,
        help="Only check the first N cache files.",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    cache_dir = args.cache_dir.expanduser().resolve()
    if not cache_dir.is_dir():
        raise FileNotFoundError(f"Cache directory does not exist: {cache_dir}")
    if args.max_files is not None and args.max_files <= 0:
        raise ValueError("--max_files must be positive when provided.")

    cache_paths = sorted(cache_dir.glob("*.pt"))
    if args.max_files is not None:
        cache_paths = cache_paths[: args.max_files]
    if not cache_paths:
        raise FileNotFoundError(f"No cache files found in: {cache_dir}")

    if args.cache_type == "sender":
        cache = SenderStateCache(cache_dir)
    else:
        cache = TeacherTopKCache(cache_dir)

    checked = 0
    broken: list[dict[str, str]] = []
    for cache_path in cache_paths:
        sample_id = cache_path.stem
        try:
            record = cache.load(sample_id)
            if getattr(record, "sample_id", None) != sample_id:
                raise ValueError(
                    f"sample_id mismatch: expected={sample_id}, got={getattr(record, 'sample_id', None)}"
                )
            checked += 1
        except Exception as exc:  # noqa: BLE001
            broken.append({"sample_id": sample_id, "path": str(cache_path), "error": str(exc)})

    summary = {
        "cache_type": args.cache_type,
        "cache_dir": str(cache_dir),
        "checked": checked,
        "broken": len(broken),
        "broken_files": broken[:20],
    }
    print(f"[check_cache_integrity] {json.dumps(summary, ensure_ascii=False)}")
    if broken:
        raise RuntimeError(
            f"Found {len(broken)} unreadable cache files in {cache_dir}. "
            "See summary for the first failures."
        )


if __name__ == "__main__":
    main()
