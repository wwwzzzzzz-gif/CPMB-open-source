from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


PROTOCOL_NAME = "fixed_budget_text_qwen_llama_v02"
MODEL_PAIR = "Qwen2.5-7B-Instruct->Llama-3.1-8B-Instruct"
SENDER_MODEL = "models/Qwen2.5-7B-Instruct"
RECEIVER_MODEL = "models/Llama-3.1-8B-Instruct"
RECEIVER_TOKENIZER = RECEIVER_MODEL
SOURCE_EXPERIMENT_COMMIT = "e308e6b9186e7f320dfedb2bbcd20cace96c6a74"
DATA_ROOT = Path("CPMB-main-table/artifacts/data/processed")


@dataclass(frozen=True)
class DatasetProtocol:
    key: str
    task: str
    split: str
    expected_count: int
    metric: str
    token_budget: int
    data_path: str
    expected_data_sha256: str
    expected_ordered_ids_sha256: str
    sender_field: str
    prompt_version: str
    scorer_version: str
    max_input_length: int
    max_new_tokens: int
    wrong_variant_path: str = ""
    transfer_source: str = ""


DATASETS: dict[str, DatasetProtocol] = {
    "openbookqa": DatasetProtocol(
        "openbookqa", "mcqa", "test", 500, "accuracy", 32,
        str(DATA_ROOT / "openbookqa/additional/openbookqa_test.jsonl"),
        "8419945f234e6e7ce6a62ffbdaf51182f31fc728a2d12a47411f99744cc162a4",
        "291a3281a7d8ab983e27b611cfecef32e74bb564bc0986b253fd52ed1f5e769f",
        "sender_input:supporting_fact", "qwen_llama_mcqa_text_comm_v01",
        "causal_lm_variable_option_logprob_v02", 1024, 1,
    ),
    "arc_challenge": DatasetProtocol(
        "arc_challenge", "mcqa", "test", 1172, "accuracy", 64,
        str(DATA_ROOT / "arc_challenge/deepseek_fact/arc_challenge_test.jsonl"),
        "2f9b973cc5cf784df824b51ccf519d04503431c0605ef3055c01057c823e279a",
        "e27b72037814d2c6c1e5e9eba2706103cd4b35834bb3fac12b9254c5890da01a",
        "sender_input:deepseek_fact1", "qwen_llama_mcqa_text_comm_v01",
        "causal_lm_variable_option_logprob_v02", 1024, 1,
        str(DATA_ROOT / "arc_challenge/deepseek_fact_4choice/arc_challenge_test.jsonl"),
    ),
    "mmlu_redux_aux": DatasetProtocol(
        "mmlu_redux_aux", "mcqa", "test", 1079, "accuracy", 64,
        str(DATA_ROOT / "mmlu_redux/deepseek_fact/mmlu_redux_test.jsonl"),
        "c53243e13df7a5685f3557b2b354623483bb016af68bbfc2857a0261574795f7",
        "26d511288881955868d76f36325d9f2d0fc6d9b09bf2741d909820bc5119a9be",
        "sender_input:label_blind_deepseek_fact1", "qwen_llama_mcqa_text_comm_v01",
        "causal_lm_variable_option_logprob_v02", 1024, 1,
    ),
    "qasper": DatasetProtocol(
        "qasper", "longqa", "test", 1451, "answer_only_f1", 32,
        str(DATA_ROOT / "qasper/qasper_test.jsonl"),
        "990b62c436faea4d8d66efdc542537ef79502432607c95c510ad920ffdc828c9",
        "90a7838a846ce788e6455102a07ca8fb93b624e2c4d077cdd12f984a5dbf481a",
        "context", "qwen_llama_concise_longqa_text_comm_v02",
        "longqa_answer_only_normalized_f1_v01", 4096, 32,
    ),
    "2wiki": DatasetProtocol(
        "2wiki", "longqa", "frozen_test", 200, "answer_only_f1", 32,
        str(DATA_ROOT / "main_table_longqa/2wiki_frozen200.jsonl"),
        "", "", "context", "qwen_llama_concise_longqa_text_comm_v02",
        "longqa_answer_only_normalized_f1_v01", 4096, 32,
        str(DATA_ROOT / "main_table_longqa/2wiki_dev_random1000_seed42.jsonl"),
        "qasper_trained_transfer",
    ),
    "hotpotqa": DatasetProtocol(
        "hotpotqa", "longqa", "test", 200, "answer_only_f1", 32,
        str(DATA_ROOT / "main_table_longqa/longbench_hotpotqa_test.jsonl"),
        "b1608f461cb7e1de8cc13f813193d27aaba7174a9f065d0bdb7313af63410f4f",
        "515e7f58e7315b224e0bbb430137dedb98707ac8d8b1068bae8c472685d44b5b",
        "context", "qwen_llama_concise_longqa_text_comm_v02",
        "longqa_answer_only_normalized_f1_v01", 4096, 32,
        transfer_source="qasper_trained_transfer",
    ),
    "musique": DatasetProtocol(
        "musique", "longqa", "test", 200, "answer_only_f1", 32,
        str(DATA_ROOT / "main_table_longqa/longbench_musique_test.jsonl"),
        "8d9b91141fcce9aa8c7c44dbdec51e3e06953b30a1b3fac1b7a1bd18fbc00a4a",
        "de81d1ef0c34f0eec68ab93ff092f8229c00211f8cde3a9fb8e6a9d8688a803c",
        "context", "qwen_llama_concise_longqa_text_comm_v02",
        "longqa_answer_only_normalized_f1_v01", 4096, 32,
        transfer_source="qasper_trained_transfer",
    ),
    "musique_mixed500": DatasetProtocol(
        "musique_mixed500", "longqa",
        "exploratory_validation_plus_lbtest_mixed500", 500,
        "answer_only_f1", 32,
        str(DATA_ROOT / "main_table_longqa/musique_validation_lbtest_mixed500_seed20260726.jsonl"),
        "", "", "context", "qwen_llama_concise_longqa_text_comm_v02",
        "longqa_answer_only_normalized_f1_v01", 4096, 32,
        transfer_source="exploratory_mixed_split",
    ),
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            payload = json.loads(line)
            if not isinstance(payload, dict):
                raise ValueError(f"non-object record at {path}:{line_number}")
            records.append(payload)
    return records


def record_id(record: dict[str, Any], index: int) -> str:
    return str(record.get("id") or record.get("sample_id") or f"line_{index + 1}")


def ordered_ids_sha256(records: list[dict[str, Any]]) -> str:
    payload = "\n".join(record_id(record, index) for index, record in enumerate(records))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def tokenizer_identity(path: str | Path) -> dict[str, Any]:
    root = Path(path).expanduser().resolve()
    names = (
        "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
        "generation_config.json", "config.json",
    )
    digest = hashlib.sha256()
    files: list[str] = []
    for name in names:
        candidate = root / name
        if not candidate.is_file():
            continue
        content = candidate.read_bytes()
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(content)
        files.append(name)
    return {"path": str(root), "sha256": digest.hexdigest(), "files": files}


def frozen_identity(protocol: DatasetProtocol) -> dict[str, str]:
    if protocol.expected_data_sha256 and protocol.expected_ordered_ids_sha256:
        return {
            "data_sha256": protocol.expected_data_sha256,
            "ordered_ids_sha256": protocol.expected_ordered_ids_sha256,
            "source": "protocol_registry",
        }
    sidecar = Path(protocol.data_path).with_suffix(".manifest.json")
    if not sidecar.is_file():
        return {"data_sha256": "", "ordered_ids_sha256": "", "source": "missing"}
    payload = json.loads(sidecar.read_text(encoding="utf-8"))
    if int(payload.get("expected_sample_count", -1)) != protocol.expected_count:
        return {"data_sha256": "", "ordered_ids_sha256": "", "source": "invalid_sidecar"}
    return {
        "data_sha256": str(payload.get("data_sha256") or ""),
        "ordered_ids_sha256": str(payload.get("ordered_ids_sha256") or ""),
        "source": str(sidecar),
    }


def audit_dataset(protocol: DatasetProtocol) -> dict[str, Any]:
    path = Path(protocol.data_path)
    if not path.is_file():
        wrong_count = None
        if protocol.wrong_variant_path and Path(protocol.wrong_variant_path).is_file():
            wrong_count = len(load_jsonl(Path(protocol.wrong_variant_path)))
        return {
            "valid": False,
            "status": "blocked_wrong_manifest" if wrong_count is not None else "missing_data",
            "expected_count": protocol.expected_count,
            "actual_count": 0,
            "wrong_variant_path": protocol.wrong_variant_path or None,
            "wrong_variant_count": wrong_count,
            "blockers": ["formal dataset file is missing"],
        }
    records = load_jsonl(path)
    actual_sha = sha256_file(path)
    actual_ids_sha = ordered_ids_sha256(records)
    expected_identity = frozen_identity(protocol)
    expected_data_sha = expected_identity["data_sha256"]
    expected_ids_sha = expected_identity["ordered_ids_sha256"]
    blockers = []
    if len(records) != protocol.expected_count:
        blockers.append(f"count expected={protocol.expected_count} actual={len(records)}")
    if not expected_data_sha or not expected_ids_sha:
        blockers.append("frozen SHA/ordered-ID identity is not configured")
    elif actual_sha != expected_data_sha:
        blockers.append("data SHA mismatch")
    elif actual_ids_sha != expected_ids_sha:
        blockers.append("ordered ID SHA mismatch")
    return {
        "valid": not blockers,
        "status": "ready" if not blockers else "blocked_wrong_dataset_variant",
        "expected_count": protocol.expected_count,
        "actual_count": len(records),
        "data_sha256": actual_sha,
        "ordered_ids_sha256": actual_ids_sha,
        "frozen_identity": expected_identity,
        "blockers": blockers,
    }


def sender_message(record: dict[str, Any], protocol: DatasetProtocol) -> str:
    if protocol.task == "mcqa":
        value = record.get("sender_input")
        if not value:
            fact = record.get("fact1") or record.get("fact") or record.get("context")
            value = f"Fact:\n{str(fact or '').strip()}"
        return str(value).strip()
    return str(record.get("context") or record.get("document") or "").strip()


def receiver_query(record: dict[str, Any], protocol: DatasetProtocol) -> str:
    if protocol.task == "mcqa":
        question = str(record.get("question") or "").strip()
        choices = record.get("choices") if isinstance(record.get("choices"), list) else []
        choice_text = "\n".join(
            str(choice.get("text") or "").strip()
            for choice in choices
            if isinstance(choice, dict)
        )
        return f"{question}\n{choice_text}".strip()
    return str(record.get("question") or "").strip()


def receiver_text(record: dict[str, Any], protocol: DatasetProtocol) -> str:
    if protocol.task == "mcqa":
        value = str(record.get("receiver_input") or "").strip()
        if value:
            return value
        choices = record.get("choices") if isinstance(record.get("choices"), list) else []
        lines = [
            f"{chr(65 + index)}. {str(choice.get('text') or '').strip()}"
            for index, choice in enumerate(choices)
            if isinstance(choice, dict)
        ]
        return f"Question:\n{str(record.get('question') or '').strip()}\n\nChoices:\n" + "\n".join(lines)
    return str(record.get("question") or "").strip()


def protocol_metadata(reconstruction_commit: str) -> dict[str, Any]:
    return {
        "protocol_name": PROTOCOL_NAME,
        "implementation_origin": "clean_room_reconstruction",
        "reconstructed_from_written_protocol": True,
        "legacy_code_available": False,
        "test_score_used_for_design": False,
        "model_pair": MODEL_PAIR,
        "sender_model": SENDER_MODEL,
        "receiver_model": RECEIVER_MODEL,
        "receiver_tokenizer": tokenizer_identity(RECEIVER_TOKENIZER),
        "bm25": {"k1": 1.2, "b": 0.75, "tokenization": "lowercase_unicode_word"},
        "source_experiment_commit": SOURCE_EXPERIMENT_COMMIT,
        "reconstruction_commit": reconstruction_commit,
    }


def dataset_manifest(protocol: DatasetProtocol, reconstruction_commit: str) -> dict[str, Any]:
    audit = audit_dataset(protocol)
    return {
        **asdict(protocol),
        "protocol_name": PROTOCOL_NAME,
        "model_pair": MODEL_PAIR,
        "receiver_model": RECEIVER_MODEL,
        "receiver_tokenizer": tokenizer_identity(RECEIVER_TOKENIZER),
        "bm25": {"k1": 1.2, "b": 0.75},
        "generation": {
            "do_sample": False,
            "temperature": None,
            "seed": 42,
            "max_input_length": protocol.max_input_length,
            "max_new_tokens": protocol.max_new_tokens,
        },
        "source_experiment_commit": SOURCE_EXPERIMENT_COMMIT,
        "reconstruction_commit": reconstruction_commit,
        "frozen_identity": frozen_identity(protocol),
        "audit": audit,
    }
