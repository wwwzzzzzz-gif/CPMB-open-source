from __future__ import annotations

import argparse
import sys
from pathlib import Path

try:
    from cpmb.data.dataset_loader import load_jsonl_dataset, resolve_default_input_path
    from cpmb.data.sample_formats import (
        QASample,
        build_full_text,
        build_question_context_text,
        build_question_only_text,
    )
except ImportError:
    sys.path.append(str(Path(__file__).resolve().parents[2]))
    from cpmb.data.dataset_loader import load_jsonl_dataset, resolve_default_input_path
    from cpmb.data.sample_formats import (
        QASample,
        build_full_text,
        build_question_context_text,
        build_question_only_text,
    )


MCQA_FACT_DATASETS = {"openbookqa", "arc_challenge", "mmlu_redux"}


def build_sender_source_text(sample: QASample) -> str:
    """Text view for sender-side and text-teacher style paths."""

    if is_openbookqa_sample(sample):
        return build_openbookqa_sender_text(sample)
    return build_question_context_text(sample)


def is_openbookqa_sample(sample: QASample) -> bool:
    return sample.dataset in MCQA_FACT_DATASETS


def normalize_option_label(label: str) -> str:
    return label.strip().upper()


def format_mcqa_choices(choices: list[dict[str, str]]) -> str:
    lines = []
    for choice in choices:
        label = normalize_option_label(str(choice.get("label", "")))
        text = str(choice.get("text", "")).strip()
        if label and text:
            lines.append(f"{label}. {text}")
    return "\n".join(lines)


def build_openbookqa_receiver_input(question: str, choices: list[dict[str, str]]) -> str:
    choices_text = format_mcqa_choices(choices)
    return f"Question:\n{question.strip()}\n\nChoices:\n{choices_text}".strip()


def build_openbookqa_sender_text(sample: QASample) -> str:
    sender_input = sample.sender_input.strip() or sample.context.strip()
    if sender_input:
        return sender_input
    fact = sample.meta.get("fact1") if isinstance(sample.meta, dict) else ""
    return f"Fact:\n{str(fact).strip()}".strip()


def build_openbookqa_receiver_text(sample: QASample) -> str:
    if sample.receiver_input.strip():
        return sample.receiver_input.strip()
    return sample.question.strip()


def build_openbookqa_no_comm_prompt(sample: QASample) -> str:
    return (
        f"{build_openbookqa_receiver_text(sample)}\n\n"
        "Answer with only the option letter.\n\n"
        "Answer:\n"
    )


def build_openbookqa_text_comm_prompt_from_fields(
    receiver_text: str,
    sender_text: str,
) -> str:
    return (
        f"Relevant fact:\n{sender_text.strip()}\n\n"
        f"{receiver_text.strip()}\n\n"
        "Answer with only the option letter.\n\n"
        "Answer:\n"
    )


def build_openbookqa_text_comm_prompt(sample: QASample) -> str:
    return build_openbookqa_text_comm_prompt_from_fields(
        receiver_text=build_openbookqa_receiver_text(sample),
        sender_text=build_openbookqa_sender_text(sample),
    )


def build_cpmb_sender_prompt_prefix() -> str:
    return "Use the provided context to answer the question.\n\nQuestion:\n"


def build_cpmb_sender_prompt_middle() -> str:
    return "\n\nContext:\n"


def build_cpmb_sender_prompt(question: str, context: str) -> str:
    """
    Final-stage sender prompt used by the strong-hetero CPMB student path.

    This follows the experiment plan rather than the earlier debug-only
    `question + context` concatenation.
    """

    if not question.strip():
        context = context.strip()
        if context.startswith("Fact:"):
            return context
        return f"Fact:\n{context}"

    return (
        f"{build_cpmb_sender_prompt_prefix()}{question.strip()}"
        f"{build_cpmb_sender_prompt_middle()}{context.strip()}"
    )


def build_cpmb_sender_prompt_from_sample(sample: QASample) -> str:
    if is_openbookqa_sample(sample):
        return build_cpmb_sender_prompt("", build_openbookqa_sender_text(sample))
    return build_cpmb_sender_prompt(sample.question, sample.context)


def build_receiver_question_text(sample: QASample) -> str:
    """Minimal receiver-side text view: question only."""

    if is_openbookqa_sample(sample):
        return build_openbookqa_receiver_text(sample)
    return build_question_only_text(sample)


def build_cpmb_receiver_prompt(question: str) -> str:
    if "Choices:" in question and question.lstrip().startswith("Question:"):
        return (
            f"{question.strip()}\n\n"
            "Answer with only the option letter.\n\n"
            "Answer:\n"
        )
    return (
        "Answer directly and concisely. Return only the answer, without an "
        "explanation.\n\n"
        f"Question:\n{question.strip()}\n\nAnswer:\n"
    )


def build_cpmb_receiver_prompt_from_sample(sample: QASample) -> str:
    return build_cpmb_receiver_prompt(sample.question)


def build_cpmb_teacher_prompt(question: str, context: str) -> str:
    if "Choices:" in question and question.lstrip().startswith("Question:"):
        return build_openbookqa_text_comm_prompt_from_fields(
            receiver_text=question,
            sender_text=context,
        )
    return (
        "Answer directly and concisely. Return only the answer, without an "
        "explanation.\n\n"
        f"Question:\n{question.strip()}\n\n"
        f"Context:\n{context.strip()}\n\n"
        "Answer:\n"
    )


def build_cpmb_teacher_prompt_from_sample(sample: QASample) -> str:
    return build_cpmb_teacher_prompt(sample.question, sample.context)


def build_no_comm_baseline_text(sample: QASample) -> str:
    """Minimal no-communication baseline input: question only."""

    if is_openbookqa_sample(sample):
        return build_openbookqa_no_comm_prompt(sample)
    return build_question_only_text(sample)


def build_debug_view_text(sample: QASample) -> str:
    """Readable full sample view for manual inspection."""

    return build_full_text(sample)


def build_text_comm_prompt(question: str, context: str) -> str:
    """
    Minimal text-communication / teacher prompt.

    Keep this prompt builder as the single source of truth for both budget
    checks and actual teacher inference.
    """
    return build_cpmb_teacher_prompt(question, context)


def build_text_comm_message(sample: QASample) -> str:
    """
    First-pass text communication message.

    In this minimal baseline, the sender directly communicates the context text.
    """

    if is_openbookqa_sample(sample):
        return build_openbookqa_sender_text(sample)
    return sample.context.strip()


def build_text_comm_receiver_prompt(question: str, message: str) -> str:
    """
    Fixed receiver-side prompt for the Llama -> MPT text communication baseline.
    """

    return (
        f"Question:\n{question.strip()}\n\n"
        f"Message:\n{message.strip()}\n\n"
        "Answer:\n"
    )


def build_gold_answer_text(sample: QASample) -> str:
    """Gold answer text for later evaluation-facing interfaces."""

    return sample.answer.strip()


def build_sender_source_texts(samples: list[QASample]) -> list[str]:
    return [build_sender_source_text(sample) for sample in samples]


def build_receiver_question_texts(samples: list[QASample]) -> list[str]:
    return [build_receiver_question_text(sample) for sample in samples]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Preview baseline/input-builder text views for CPMB QA samples."
    )
    parser.add_argument(
        "--input_path",
        type=Path,
        default=resolve_default_input_path(),
        help="Path to a processed, split, or truncated JSONL dataset.",
    )
    parser.add_argument(
        "--preview_count",
        type=int,
        default=2,
        help="Number of leading samples to preview.",
    )
    return parser


def preview_text(text: str, limit: int = 220) -> str:
    return text[:limit].replace("\n", " ")


def main() -> None:
    args = build_arg_parser().parse_args()
    input_path = args.input_path.expanduser().resolve()

    if args.preview_count <= 0:
        raise ValueError("--preview_count must be a positive integer.")

    samples = load_jsonl_dataset(input_path)

    print(f"[input_builders] input: {input_path}")
    print(f"[input_builders] total_samples: {len(samples)}")

    for index, sample in enumerate(samples[: args.preview_count], start=1):
        sender_text = build_sender_source_text(sample)
        receiver_text = build_receiver_question_text(sample)
        no_comm_text = build_no_comm_baseline_text(sample)
        gold_answer_text = build_gold_answer_text(sample)

        print(f"[input_builders] sample[{index}] id={sample.id}")
        print(
            f"[input_builders] sample[{index}] sender_source_text="
            f"{preview_text(sender_text)}"
        )
        print(
            f"[input_builders] sample[{index}] receiver_question_text="
            f"{preview_text(receiver_text)}"
        )
        print(
            f"[input_builders] sample[{index}] no_comm_baseline_text="
            f"{preview_text(no_comm_text)}"
        )
        print(
            f"[input_builders] sample[{index}] gold_answer_text="
            f"{preview_text(gold_answer_text)}"
        )
        print(
            f"[input_builders] sample[{index}] debug_view_text="
            f"{preview_text(build_debug_view_text(sample))}"
        )


if __name__ == "__main__":
    main()
