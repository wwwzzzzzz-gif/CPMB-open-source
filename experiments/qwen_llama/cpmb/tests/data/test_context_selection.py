from cpmb.data.context_selection import select_question_relevant_context


class WordTokenizer:
    def __init__(self) -> None:
        self.token_to_id: dict[str, int] = {}
        self.id_to_token: dict[int, str] = {}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        ids: list[int] = []
        for token in text.split():
            if token not in self.token_to_id:
                token_id = len(self.token_to_id) + 1
                self.token_to_id[token] = token_id
                self.id_to_token[token_id] = token
            ids.append(self.token_to_id[token])
        return ids

    def decode(
        self,
        token_ids: list[int],
        skip_special_tokens: bool = True,
        clean_up_tokenization_spaces: bool = False,
    ) -> str:
        del skip_special_tokens, clean_up_tokenization_spaces
        return " ".join(self.id_to_token[int(token_id)] for token_id in token_ids)


def test_question_relevant_context_keeps_matching_paragraph() -> None:
    tokenizer = WordTokenizer()
    context = "\n".join(
        [
            "Title: Particle experiments",
            "This introduction discusses unrelated historical background.",
            "A generic paragraph describes the laboratory equipment.",
            "The neutron evidence came from beryllium radiation experiments.",
            "This neighboring paragraph explains the measured particle mass.",
            "The conclusion discusses future work and acknowledgements.",
        ]
    )

    selected = select_question_relevant_context(
        tokenizer=tokenizer,
        question="What provided evidence for the neutron?",
        context=context,
        max_context_tokens=20,
    )

    assert "neutron evidence" in selected.text
    assert selected.token_length <= 20
    assert selected.total_unit_count == 6
