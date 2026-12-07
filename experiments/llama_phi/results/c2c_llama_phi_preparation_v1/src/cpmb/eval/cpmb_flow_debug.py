from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

try:
    from cpmb.data.dataset_loader import load_jsonl_dataset
    from cpmb.data.input_builders import build_gold_answer_text, build_sender_source_text
    from cpmb.eval.model_wrappers import (
        generate_text,
        get_token_length,
        load_causal_lm,
        load_tokenizer,
        resolve_device,
    )
    from cpmb.modules.receiver_packet_adapter import adapt_packet_for_receiver
    from cpmb.modules.sender_packet_builder import build_packet_from_sample
    from cpmb.utils.config import get_project_paths
except ImportError:
    sys.path.append(str(Path(__file__).resolve().parents[2]))
    from cpmb.data.dataset_loader import load_jsonl_dataset
    from cpmb.data.input_builders import build_gold_answer_text, build_sender_source_text
    from cpmb.eval.model_wrappers import (
        generate_text,
        get_token_length,
        load_causal_lm,
        load_tokenizer,
        resolve_device,
    )
    from cpmb.modules.receiver_packet_adapter import adapt_packet_for_receiver
    from cpmb.modules.sender_packet_builder import build_packet_from_sample
    from cpmb.utils.config import get_project_paths


DEFAULT_SENDER_MODEL_NAME = "meta-llama/Llama-3.1-8B-Instruct"


def resolve_default_input_path() -> Path:
    paths = get_project_paths()
    candidates = (
        paths.data.truncated / "qasper" / "qasper_validation_trunc4096.jsonl",
        paths.data.truncated / "qasper" / "qasper_train_trunc4096.jsonl",
        paths.data.splits / "qasper_train_small.jsonl",
        paths.data.processed / "qasper" / "qasper_train.jsonl",
    )

    for candidate in candidates:
        if candidate.is_file():
            return candidate

    return candidates[0]


def resolve_default_output_path() -> Path:
    paths = get_project_paths()
    return (
        paths.project_root
        / "artifacts"
        / "results"
        / "ablations"
        / "cpmb_flow_debug.jsonl"
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the CPMB Vcache packet debug pipeline."
    )
    parser.add_argument(
        "--input_path",
        type=Path,
        default=resolve_default_input_path(),
        help="Input dataset path.",
    )
    parser.add_argument(
        "--sender_model_name_or_path",
        type=str,
        default=DEFAULT_SENDER_MODEL_NAME,
        help="Sender Llama model name or local checkpoint path.",
    )
    parser.add_argument(
        "--receiver_model_name_or_path",
        type=str,
        default="",
        help="Optional receiver model path for debug-only text generation.",
    )
    parser.add_argument(
        "--preview_count",
        type=int,
        default=2,
        help="Number of leading samples to process.",
    )
    parser.add_argument(
        "--packet_length",
        type=int,
        default=32,
        help="Fixed number of packet tokens after Vcache compression.",
    )
    parser.add_argument(
        "--selected_layer_index",
        type=int,
        default=-1,
        help="Sender Vcache layer index to extract. Default uses the last layer.",
    )
    parser.add_argument(
        "--max_sender_input_length",
        type=int,
        default=4096,
        help="Maximum sender input token length before Vcache extraction.",
    )
    parser.add_argument(
        "--max_receiver_input_length",
        type=int,
        default=4096,
        help="Maximum receiver prompt token length when debug generation is enabled.",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=128,
        help="Maximum number of new tokens to generate for debug receiver runs.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Execution device: auto, cpu, or cuda.",
    )
    parser.add_argument(
        "--output_path",
        type=Path,
        default=resolve_default_output_path(),
        help="Output JSONL file path.",
    )
    parser.add_argument(
        "--check_only",
        action="store_true",
        help="Skip optional receiver generation even if a receiver model is provided.",
    )
    return parser


def preview_text(text: str, limit: int = 240) -> str:
    return text[:limit].replace("\n", " ")


def normalize_for_match(text: str) -> str:
    return " ".join(text.strip().split())


def main() -> None:
    args = build_arg_parser().parse_args()
    input_path = args.input_path.expanduser().resolve()
    output_path = args.output_path.expanduser().resolve()

    if not input_path.is_file():
        raise FileNotFoundError(f"Input file does not exist: {input_path}")
    if args.preview_count <= 0:
        raise ValueError("--preview_count must be a positive integer.")
    if args.packet_length <= 0:
        raise ValueError("--packet_length must be a positive integer.")
    if args.max_sender_input_length <= 0:
        raise ValueError("--max_sender_input_length must be a positive integer.")
    if args.max_receiver_input_length <= 0:
        raise ValueError("--max_receiver_input_length must be a positive integer.")
    if args.max_new_tokens <= 0:
        raise ValueError("--max_new_tokens must be a positive integer.")

    samples = load_jsonl_dataset(input_path)[: args.preview_count]
    if not samples:
        raise ValueError(f"No samples loaded from {input_path}")

    resolved_device = resolve_device(args.device)
    loaded_sender_model = load_causal_lm(
        model_name_or_path=args.sender_model_name_or_path,
        device=resolved_device,
    )

    receiver_tokenizer = None
    loaded_receiver_model = None
    if args.receiver_model_name_or_path:
        if args.check_only:
            receiver_tokenizer = load_tokenizer(args.receiver_model_name_or_path)
        else:
            loaded_receiver_model = load_causal_lm(
                model_name_or_path=args.receiver_model_name_or_path,
                device=resolved_device,
            )
            receiver_tokenizer = loaded_receiver_model.tokenizer

    print(f"[cpmb_flow_debug] input: {input_path}")
    print(f"[cpmb_flow_debug] sender_model: {args.sender_model_name_or_path}")
    print(
        f"[cpmb_flow_debug] receiver_model: "
        f"{args.receiver_model_name_or_path or '<not_provided>'}"
    )
    print(f"[cpmb_flow_debug] device: {resolved_device}")
    print(f"[cpmb_flow_debug] preview_count: {len(samples)}")
    print(f"[cpmb_flow_debug] packet_length: {args.packet_length}")
    print(f"[cpmb_flow_debug] selected_layer_index: {args.selected_layer_index}")
    print(f"[cpmb_flow_debug] max_sender_input_length: {args.max_sender_input_length}")
    print(
        f"[cpmb_flow_debug] max_receiver_input_length: "
        f"{args.max_receiver_input_length}"
    )
    print(f"[cpmb_flow_debug] check_only: {args.check_only}")
    if not args.receiver_model_name_or_path:
        print(
            "[cpmb_flow_debug] receiver generation disabled because "
            "--receiver_model_name_or_path was not provided."
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for index, sample in enumerate(samples, start=1):
            sender_source_text = build_sender_source_text(sample)
            packet = build_packet_from_sample(
                sample=sample,
                loaded_sender_model=loaded_sender_model,
                packet_length=args.packet_length,
                max_input_length=args.max_sender_input_length,
                selected_layer_index=args.selected_layer_index,
                source_model_name_or_path=args.sender_model_name_or_path,
            )
            receiver_view = adapt_packet_for_receiver(sample=sample, packet=packet)

            receiver_prompt_token_length = None
            if receiver_tokenizer is not None:
                receiver_prompt_token_length = get_token_length(
                    receiver_tokenizer,
                    receiver_view.receiver_prompt_text,
                )
                if receiver_prompt_token_length > args.max_receiver_input_length:
                    raise RuntimeError(
                        "Receiver debug prompt exceeds max_receiver_input_length. "
                        f"prompt_length={receiver_prompt_token_length}, "
                        f"max_receiver_input_length={args.max_receiver_input_length}"
                    )

            if loaded_receiver_model is not None and not args.check_only:
                prediction = generate_text(
                    loaded_model=loaded_receiver_model,
                    prompt=receiver_view.receiver_prompt_text,
                    max_input_length=args.max_receiver_input_length,
                    max_new_tokens=args.max_new_tokens,
                )
            else:
                prediction = ""

            gold_answer = build_gold_answer_text(sample)
            exact_match = (
                normalize_for_match(prediction) == normalize_for_match(gold_answer)
                if prediction
                else None
            )

            print(f"[cpmb_flow_debug] sample[{index}] id={sample.id}")
            print(
                f"[cpmb_flow_debug] sample[{index}] sender_source_preview="
                f"{preview_text(sender_source_text)}"
            )
            print(
                f"[cpmb_flow_debug] sample[{index}] packet_shape="
                f"{packet.payload_shape}"
            )
            print(
                f"[cpmb_flow_debug] sample[{index}] packet_length="
                f"{packet.num_packet_tokens}"
            )
            print(
                f"[cpmb_flow_debug] sample[{index}] packet_dim={packet.packet_dim}"
            )
            print(
                f"[cpmb_flow_debug] sample[{index}] sender_input_token_length="
                f"{packet.metadata.get('sender_input_token_length')}"
            )
            print(
                f"[cpmb_flow_debug] sample[{index}] vcache_sequence_length="
                f"{packet.metadata.get('sender_vcache_sequence_length')}"
            )
            print(
                f"[cpmb_flow_debug] sample[{index}] compression_strategy="
                f"{packet.metadata.get('compression_strategy')}"
            )
            print(
                f"[cpmb_flow_debug] sample[{index}] receiver_prompt_preview="
                f"{preview_text(receiver_view.receiver_prompt_text)}"
            )
            print(
                f"[cpmb_flow_debug] sample[{index}] receiver_prompt_token_length="
                f"{receiver_prompt_token_length}"
            )
            print(
                f"[cpmb_flow_debug] sample[{index}] prediction="
                f"{preview_text(prediction)}"
            )
            print(
                f"[cpmb_flow_debug] sample[{index}] gold_answer="
                f"{preview_text(gold_answer)}"
            )
            print(
                f"[cpmb_flow_debug] sample[{index}] exact_match={exact_match}"
            )

            record = {
                "id": sample.id,
                "sender_text_preview": packet.sender_text_preview,
                "receiver_prompt_preview": receiver_view.receiver_prompt_text[:400],
                "prediction": prediction,
                "gold_answer": gold_answer,
                "exact_match": exact_match,
                "packet_length": packet.num_packet_tokens,
                "packet_dim": packet.packet_dim,
                "packet_shape": packet.payload_shape,
                "packet_mean": receiver_view.packet_mean,
                "sender_input_token_length": packet.metadata.get(
                    "sender_input_token_length"
                ),
                "sender_vcache_sequence_length": packet.metadata.get(
                    "sender_vcache_sequence_length"
                ),
                "sender_vcache_selected_layer": packet.metadata.get(
                    "sender_vcache_selected_layer"
                ),
                "compression_strategy": packet.metadata.get("compression_strategy"),
                "receiver_prompt_token_length": receiver_prompt_token_length,
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"[cpmb_flow_debug] results written to: {output_path}")


if __name__ == "__main__":
    main()
