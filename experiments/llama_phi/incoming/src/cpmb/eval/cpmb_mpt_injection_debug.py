from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

try:
    from cpmb.data.dataset_loader import load_jsonl_dataset
    from cpmb.data.input_builders import build_gold_answer_text, build_sender_source_text
    from cpmb.eval.model_wrappers import load_causal_lm, resolve_device
    from cpmb.models.receiver_mpt_injector import ReceiverMPTInjector
    from cpmb.modules.receiver_packet_adapter import (
        build_receiver_injection_view,
    )
    from cpmb.modules.sender_packet_builder import build_packet_from_sample
    from cpmb.utils.config import get_project_paths
except ImportError:
    sys.path.append(str(Path(__file__).resolve().parents[2]))
    from cpmb.data.dataset_loader import load_jsonl_dataset
    from cpmb.data.input_builders import build_gold_answer_text, build_sender_source_text
    from cpmb.eval.model_wrappers import load_causal_lm, resolve_device
    from cpmb.models.receiver_mpt_injector import ReceiverMPTInjector
    from cpmb.modules.receiver_packet_adapter import (
        build_receiver_injection_view,
    )
    from cpmb.modules.sender_packet_builder import build_packet_from_sample
    from cpmb.utils.config import get_project_paths


DEFAULT_SENDER_MODEL_NAME = "meta-llama/Llama-3.1-8B-Instruct"
DEFAULT_RECEIVER_MODEL_NAME = "REPLACE_WITH_MPT_MODEL_NAME"


def resolve_default_input_path() -> Path:
    paths = get_project_paths()
    candidates = (
        paths.data.truncated / "qasper" / "qasper_validation_trunc4096.jsonl",
        paths.data.truncated / "qasper" / "qasper_train_trunc4096.jsonl",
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
        / "cpmb_mpt_injection_debug.jsonl"
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the minimal CPMB MPT single-layer injection debug flow."
    )
    parser.add_argument(
        "--input_path",
        type=Path,
        default=resolve_default_input_path(),
        help="Input truncated JSONL dataset path.",
    )
    parser.add_argument(
        "--preview_count",
        type=int,
        default=2,
        help="Only process the first N samples for debugging.",
    )
    parser.add_argument(
        "--packet_length",
        type=int,
        default=32,
        help="Fixed packet length after sender-side Vcache compression.",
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
        default=DEFAULT_RECEIVER_MODEL_NAME,
        help="Receiver MPT model name or local checkpoint path.",
    )
    parser.add_argument(
        "--inject_layer_index",
        type=int,
        default=-1,
        help="Receiver layer index for the single-layer packet injection.",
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
        help="Maximum receiver prompt token length before injection.",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=128,
        help="Maximum number of new tokens to generate.",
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
        help="Output JSONL path for debug results.",
    )
    parser.add_argument(
        "--check_only",
        action="store_true",
        help="Run sender packet build and receiver forward injection, but skip generation.",
    )
    return parser


def preview_text(text: str, limit: int = 240) -> str:
    return text[:limit].replace("\n", " ")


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
    if args.receiver_model_name_or_path == DEFAULT_RECEIVER_MODEL_NAME:
        raise ValueError(
            "--receiver_model_name_or_path is required. "
            "Pass an explicit MPT checkpoint name or local path."
        )

    samples = load_jsonl_dataset(input_path)[: args.preview_count]
    if not samples:
        raise ValueError(f"No samples loaded from {input_path}")

    resolved_device = resolve_device(args.device)
    loaded_sender_model = load_causal_lm(
        model_name_or_path=args.sender_model_name_or_path,
        device=resolved_device,
    )
    loaded_receiver_model = load_causal_lm(
        model_name_or_path=args.receiver_model_name_or_path,
        device=resolved_device,
    )
    injector = ReceiverMPTInjector(
        loaded_receiver_model=loaded_receiver_model,
        model_name_or_path=args.receiver_model_name_or_path,
        inject_layer_index=args.inject_layer_index,
    )

    print(f"[cpmb_mpt_injection_debug] input: {input_path}")
    print(f"[cpmb_mpt_injection_debug] sender_model: {args.sender_model_name_or_path}")
    print(
        f"[cpmb_mpt_injection_debug] receiver_model: "
        f"{args.receiver_model_name_or_path}"
    )
    print(f"[cpmb_mpt_injection_debug] device: {resolved_device}")
    print(f"[cpmb_mpt_injection_debug] preview_count: {len(samples)}")
    print(f"[cpmb_mpt_injection_debug] packet_length: {args.packet_length}")
    print(
        f"[cpmb_mpt_injection_debug] inject_layer_index: "
        f"{injector.model_spec.resolved_inject_layer_index}"
    )
    print(
        f"[cpmb_mpt_injection_debug] receiver_hidden_size: "
        f"{injector.model_spec.hidden_size}"
    )
    print(f"[cpmb_mpt_injection_debug] check_only: {args.check_only}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for index, sample in enumerate(samples, start=1):
            sender_source_text = build_sender_source_text(sample)
            packet = build_packet_from_sample(
                sample=sample,
                loaded_sender_model=loaded_sender_model,
                packet_length=args.packet_length,
                max_input_length=args.max_sender_input_length,
                source_model_name_or_path=args.sender_model_name_or_path,
            )
            run_result = injector.run_injection_for_question(
                question=sample.question,
                packet=packet,
                max_input_length=args.max_receiver_input_length,
                max_new_tokens=args.max_new_tokens,
                generate=not args.check_only,
            )
            injection_view = build_receiver_injection_view(
                sample=sample,
                packet=packet,
                receiver_hidden_size=run_result.receiver_hidden_size,
                inject_layer_index=run_result.inject_layer_index,
                projected_packet_shape=run_result.projected_packet_shape,
                projector_method=run_result.projector_method,
                injection_strategy=run_result.injection_strategy,
            )
            gold_answer = build_gold_answer_text(sample)

            print(f"[cpmb_mpt_injection_debug] sample[{index}] id={sample.id}")
            print(
                f"[cpmb_mpt_injection_debug] sample[{index}] sender_input_token_length="
                f"{packet.metadata.get('sender_input_token_length')}"
            )
            print(
                f"[cpmb_mpt_injection_debug] sample[{index}] sender_source_preview="
                f"{preview_text(sender_source_text)}"
            )
            print(
                f"[cpmb_mpt_injection_debug] sample[{index}] packet_length="
                f"{packet.num_packet_tokens}"
            )
            print(
                f"[cpmb_mpt_injection_debug] sample[{index}] packet_dim="
                f"{packet.packet_dim}"
            )
            print(
                f"[cpmb_mpt_injection_debug] sample[{index}] receiver_hidden_size="
                f"{run_result.receiver_hidden_size}"
            )
            print(
                f"[cpmb_mpt_injection_debug] sample[{index}] inject_layer_index="
                f"{run_result.inject_layer_index}"
            )
            print(
                f"[cpmb_mpt_injection_debug] sample[{index}] projected_packet_shape="
                f"{run_result.projected_packet_shape}"
            )
            print(
                f"[cpmb_mpt_injection_debug] sample[{index}] projector_method="
                f"{run_result.projector_method}/{run_result.projector_resize_mode}"
            )
            print(
                f"[cpmb_mpt_injection_debug] sample[{index}] injection_success="
                f"{run_result.injection_success}"
            )
            print(
                f"[cpmb_mpt_injection_debug] sample[{index}] prompt_token_length="
                f"{run_result.prompt_token_length}"
            )
            print(
                f"[cpmb_mpt_injection_debug] sample[{index}] forward_logits_shape="
                f"{run_result.forward_logits_shape}"
            )
            print(
                f"[cpmb_mpt_injection_debug] sample[{index}] prediction="
                f"{preview_text(run_result.prediction)}"
            )
            print(
                f"[cpmb_mpt_injection_debug] sample[{index}] gold_answer="
                f"{preview_text(gold_answer)}"
            )

            record = {
                "id": sample.id,
                "packet_length": packet.num_packet_tokens,
                "packet_dim": packet.packet_dim,
                "receiver_hidden_size": run_result.receiver_hidden_size,
                "inject_layer_index": run_result.inject_layer_index,
                "projected_packet_shape": run_result.projected_packet_shape,
                "injection_success": run_result.injection_success,
                "prediction": run_result.prediction,
                "gold_answer": gold_answer,
                "sender_input_token_length": packet.metadata.get(
                    "sender_input_token_length"
                ),
                "projector_method": run_result.projector_method,
                "projector_resize_mode": run_result.projector_resize_mode,
                "injection_strategy": run_result.injection_strategy,
                "prompt_token_length": run_result.prompt_token_length,
                "forward_logits_shape": run_result.forward_logits_shape,
                "projected_packet_preview": run_result.projected_packet_preview,
                "receiver_prompt_preview": injection_view.receiver_prompt_text[:400],
                "receiver_view_preview": injection_view.receiver_view_text[:400],
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"[cpmb_mpt_injection_debug] results written to: {output_path}")


if __name__ == "__main__":
    main()
