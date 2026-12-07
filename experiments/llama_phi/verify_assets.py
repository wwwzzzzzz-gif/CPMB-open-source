import hashlib
import json
from pathlib import Path
from safetensors import safe_open

base = Path("/root/autodl-tmp")
models = base / "models"
expected_llama = (4976698672, 4999802720, 4915916176, 1168138808)
expected_splits = {"train": 2590, "validation": 1005, "test": 1451}
root = Path(__file__).resolve().parent
for name, width in (("Llama-3.1-8B-Instruct", 4096), ("Phi-3.5-mini-instruct", 3072)):
    model = models / name
    config = json.loads((model / "config.json").read_text())
    assert config["hidden_size"] == width and config["num_hidden_layers"] == 32
    assert (model / "tokenizer.json").stat().st_size > 0
    table = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    by_shard = {}
    for tensor, filename in table.items():
        by_shard.setdefault(filename, set()).add(tensor)
    for i, (filename, tensors) in enumerate(sorted(by_shard.items())):
        path = model / filename
        if name.startswith("Llama"):
            assert path.stat().st_size == expected_llama[i], path
        with safe_open(path, framework="np") as f:
            assert set(f.keys()) == tensors, path
    print(name, "all indexed shards present and readable")
for split, n in expected_splits.items():
    path = root / f"qasper/truncated/qasper_{split}_trunc16384.jsonl"
    data = path.read_bytes()
    ids = [json.loads(l)["id"] for l in data.splitlines()]
    assert len(ids) == len(set(ids)) == n
    sha = hashlib.sha256(data).hexdigest()
    if split == "test":
        manifest = json.loads((root / "qasper/reference_test_manifest.json").read_text())
        assert manifest["source_sha256"] == sha and manifest["ordered_sample_ids"] == ids
    print(split, n, sha)
