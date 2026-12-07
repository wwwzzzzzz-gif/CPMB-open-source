from cpmb.eval.eval_longqa_transfer import LongQAEvalRecord, record_to_train_batch


def test_record_to_train_batch_populates_all_batch_fields() -> None:
    record = LongQAEvalRecord(
        sample_id="sample-1",
        dataset="qasper",
        split="test",
        question="What is reported?",
        context="The document reports a result.",
        answers=["a result"],
        answer="a result",
    )

    batch = record_to_train_batch(record)

    assert batch.sample_ids == ["sample-1"]
    assert batch.questions == ["What is reported?"]
    assert batch.contexts == ["The document reports a result."]
    assert batch.answers == ["a result"]
    assert batch.samples[0].sample_id == "sample-1"
    assert batch.samples[0].dataset == "qasper"
    assert batch.samples[0].split == "test"
    assert batch.negative_samples == [None]
    assert batch.cached_sender_states == [None]
    assert batch.negative_cached_sender_states == [None]
    assert batch.teacher_topk_entries == [None]
    assert batch.teacher_option_entries == [None]
    assert batch.sample_weights == [1.0]
