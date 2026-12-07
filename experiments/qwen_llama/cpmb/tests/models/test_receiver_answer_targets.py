from cpmb.data.input_builders import build_cpmb_receiver_prompt
from cpmb.modules.packet_reader import ReceiverPacketReader


def test_longqa_receiver_prompt_requests_answer_only() -> None:
    prompt = build_cpmb_receiver_prompt("Where was the person born?")

    assert "Return only the answer" in prompt
    assert "without an explanation" in prompt
    assert prompt.endswith("Answer:\n")


def test_train_texts_append_eos_to_each_answer() -> None:
    reader = object.__new__(ReceiverPacketReader)

    prompts, full_texts = reader.build_train_texts(
        ["Who discovered it?"],
        ["The researcher"],
        eos_token="<eos>",
    )

    assert full_texts == [f"{prompts[0]}The researcher<eos>"]
    assert full_texts[0].endswith("<eos>")
