import argparse
import hashlib
import inspect
import json
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import transformers
from cpmb.data.sample_formats import QASample
from cpmb.data.train_dataset import cpmb_collate_fn
from cpmb.models.cpmb_model import CPMBModel

DATA_SHA = "65b062f6799118953e453e5bf99957af169f92361cd208a5d708c333e5b4fb86"
CHECKPOINT_SHA = "33cb3faa98b81b78c3152d5a745113250e51087edfb862f2b5a8eba6663948ff"
CONDITIONS = ("CPMB", "Full-Text", "No-Comm")
LABELS = ("A", "B")
LAYERS = (10, 18, 26)
MAX_INPUT = 4096
BOOTSTRAP_DRAWS = 10000
SEED = 42

def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def tensor_digest(value):
    return hashlib.sha256(value.detach().contiguous().cpu().numpy().tobytes()).hexdigest()

def dump(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

def validate(rows, n):
    assert len(rows) == len({r["pair_id"] for r in rows}) == n
    assert Counter(r["gold_option_a"] for r in rows) == {"A": n // 2, "B": n // 2}
    for r in rows:
        assert {r["gold_option_a"], r["gold_option_b"]} == set(LABELS)
        assert set(r["options"]) == set(LABELS)
        assert r["question"] in r["receiver_prompt"]
        assert r["receiver_prompt"].count("A. " + r["options"]["A"]) == 1
        assert r["receiver_prompt"].count("B. " + r["options"]["B"]) == 1
        for side in ("a", "b"):
            assert r["options"][r["gold_option_" + side]] == r["answer_" + side]
        assert r["answer_a"] != r["answer_b"]

def debug_rows():
    names = [("Maya Patel", "Leon Garcia"), ("Grace Hall", "Omar Abbas"),
             ("Rosa Lewis", "Isaac Wang"), ("Lena Moore", "Jacob Kim")]
    for i, (a, b) in enumerate(names):
        project = f"R-{8200000+i}"
        question = f"Who is the designated lead for project {project}?"
        options = dict(zip(LABELS, (a, b) if i % 2 == 0 else (b, a)))
        yield dict(pair_id=f"debug_{i}", question=question,
                   context_a=f"The designated lead for project R-7000000 is Celia Ford.\nFor project {project}, the designated lead is {a}.",
                   context_b=f"The designated lead for project R-7000000 is Celia Ford.\nFor project {project}, the designated lead is {b}.",
                   answer_a=a, answer_b=b, options=options,
                   receiver_prompt=f'{question}\n\nA. {options["A"]}\nB. {options["B"]}\n\nRespond with A or B only.\nAnswer:',
                   gold_option_a=LABELS[i % 2], gold_option_b=LABELS[1 - i % 2])

def render_input(tokenizer, user_text, device):
    messages = [{"role": "user", "content": user_text}]
    rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
    assert tokenizer(rendered, add_special_tokens=False).input_ids == ids
    assert len(ids) <= MAX_INPUT, f"Receiver prompt exceeds {MAX_INPUT} tokens: {len(ids)}"
    candidates = {}
    for label in LABELS:
        assistant = tokenizer.apply_chat_template(messages + [{"role": "assistant", "content": label}],
                                                  tokenize=False, add_generation_prompt=False)
        suffix = " " + label
        assert assistant.startswith(rendered + suffix), (repr(assistant), repr(rendered))
        continuation = tokenizer(rendered + suffix, add_special_tokens=False).input_ids
        assert continuation[:len(ids)] == ids
        delta = continuation[len(ids):]
        assert len(delta) == 1, (label, delta)
        candidates[label] = delta[0]
    assert candidates == {"A": 1098, "B": 1133}
    return torch.tensor([ids], dtype=torch.long, device=device), candidates

def forward_scores(model, input_ids, label_ids, packet=None):
    handles = []
    state = {}
    if packet is not None:
        handles, state, _ = model.receiver_packet_reader._register_hooks(packet)
    try:
        result = model.loaded_receiver_model.model(
            input_ids=input_ids, attention_mask=torch.ones_like(input_ids),
            use_cache=False, return_dict=True,
        )
        last = result.logits[0, -1].float()
        pair_logits = last[[label_ids[x] for x in LABELS]]
        assert torch.isfinite(pair_logits).all()
        scores = dict(zip(LABELS, pair_logits.tolist()))
    finally:
        for handle in handles:
            handle.remove()
    if packet is not None:
        assert tuple(sorted(state)) == LAYERS and all(s["called"] for s in state.values())
    return scores, sorted(state)

def pair_inference(model, question, user_prompt, contexts):
    lm = model.loaded_receiver_model
    receiver_ids, label_ids = render_input(lm.tokenizer, user_prompt, lm.device)
    prompt_hash = tensor_digest(receiver_ids)
    baseline, _ = forward_scores(model, receiver_ids, label_ids)
    paired_packet = []
    paired_full = []
    diagnostics = []
    full_lengths = []
    for context in contexts:
        batch = cpmb_collate_fn([{"sample": QASample("inference", question, context, "")}])
        packet = model.build_packet_batch(batch)
        meta = packet.packets[0].metadata
        assert meta.get("prompt_was_truncated") is False, meta
        tensor = packet.stacked_packet_tensor
        assert list(tensor.shape) == [1, 32, 256] and torch.isfinite(tensor).all()
        scores, injected = forward_scores(model, receiver_ids, label_ids, tensor)
        paired_packet.append(scores)
        diagnostics.append(dict(receiver_input_sha256=tensor_digest(receiver_ids),
                                receiver_input_tokens=receiver_ids.shape[1],
                                packet_sha256=tensor_digest(tensor.float()), injection_layers=injected,
                                sender_prompt_tokens=meta.get("sender_prompt_token_length"),
                                sender_truncated=meta["prompt_was_truncated"]))
        full_ids, full_labels = render_input(lm.tokenizer, f"Document:\n{context}\n\n{user_prompt}", lm.device)
        assert full_labels == label_ids
        scores, _ = forward_scores(model, full_ids, full_labels)
        paired_full.append(scores)
        full_lengths.append(full_ids.shape[1])
    assert diagnostics[0]["receiver_input_sha256"] == diagnostics[1]["receiver_input_sha256"] == prompt_hash
    return [
        ("CPMB", *paired_packet, dict(a=diagnostics[0], b=diagnostics[1])),
        ("Full-Text", *paired_full, dict(receiver_input_tokens=full_lengths)),
        ("No-Comm", baseline, baseline, dict(receiver_input_sha256=prompt_hash, receiver_input_tokens=receiver_ids.shape[1])),
    ]

def grade(row, condition, a, b, diagnostics):
    pa, pb = (max(LABELS, key=scores.__getitem__) for scores in (a, b))
    ga, gb = (row["gold_option_" + side] for side in ("a", "b"))
    return dict(pair_id=row["pair_id"], condition=condition,
                gold_option_a=ga, gold_option_b=gb, prediction_a=pa, prediction_b=pb,
                scores_a=a, scores_b=b, tie_a=a["A"] == a["B"], tie_b=b["A"] == b["B"],
                a_correct=pa == ga, b_correct=pb == gb, correct_follow=pa == ga and pb == gb,
                reverse_follow=pa == gb and pb == ga, diagnostics=diagnostics)

def summary(records, ids):
    n = len(ids)
    stats = {}
    keys = ("a_correct", "b_correct", "correct_follow", "reverse_follow", "net_follow")
    table = ["| Condition | A version | B version | Correct follow | Reverse follow | Net follow | Net 95% CI |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for condition in CONDITIONS:
        rows = [r for r in records if r["condition"] == condition]
        assert [r["pair_id"] for r in rows] == ids
        counts = {k:sum(r[k] for r in rows) for k in keys[:-1]}
        delta = np.array([int(r["correct_follow"]) - int(r["reverse_follow"]) for r in rows])
        counts["net_follow"] = int(delta.sum())
        rng = np.random.default_rng(SEED)
        indices = rng.integers(n, size=(BOOTSTRAP_DRAWS, n))
        low, high = (100 * np.quantile(delta[indices].mean(axis=1), [.025,.975])).tolist()
        percent = {k:100*v/n for k,v in counts.items()}
        stats[condition] = dict(n_pairs=n, counts=counts, percent=percent,
                               net_bootstrap_95_percent=[low,high],
                               predicted_A_a=sum(r["prediction_a"] == "A" for r in rows),
                               predicted_A_b=sum(r["prediction_b"] == "A" for r in rows),
                               tie_a=sum(r["tie_a"] for r in rows), tie_b=sum(r["tie_b"] for r in rows))
        cells = [f"{counts[k]}/{n} ({percent[k]:.2f}%)" for k in keys]
        table.append("| " + " | ".join([condition,*cells,f"[{low:.2f}%, {high:.2f}%]"]) + " |")
    return stats, "\n".join(table) + "\n"

def main():
    parser = argparse.ArgumentParser()
    for field in ("data", "checkpoint", "setup", "sender", "receiver", "out"):
        parser.add_argument("--" + field, required=True, type=Path)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    assert digest(args.data) == DATA_SHA and digest(args.checkpoint) == CHECKPOINT_SHA
    rows = list(debug_rows()) if args.debug else [json.loads(l) for l in args.data.read_text(encoding="utf-8-sig").splitlines()]
    validate(rows, 4 if args.debug else 500)
    args.out.mkdir(parents=True, exist_ok=False)
    setup = json.loads(args.setup.read_text())["config"]
    excluded = {"sender_model_name_or_path", "receiver_model_name_or_path", "device", "use_sender_cache_only", "packet_cache_dir"}
    params = {k:v for k,v in setup.items() if k in inspect.signature(CPMBModel).parameters and k not in excluded}
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = CPMBModel(str(args.sender), str(args.receiver), "cuda", **params)
    weights = model.load_trainable_checkpoint(str(args.checkpoint))
    assert weights["step"] == 1500 and weights["epoch"] == 1
    del weights
    model.eval()
    for lm in (model.loaded_sender_model.model, model.loaded_receiver_model.model):
        lm.eval()
    dump(args.out / "run_manifest.json", dict(
        command=sys.argv, debug=args.debug, dataset_sha256=DATA_SHA, checkpoint_sha256=CHECKPOINT_SHA,
        checkpoint_source="Recovered Qasper CE-only seed42 best checkpoint, epoch 1 step 1500; main-table linkage unverified",
        setup_sha256=digest(args.setup), sender=str(args.sender), receiver=str(args.receiver), packet_config=params,
        code_base_commit="4b0d35a1ea44d028d1edcc638d95778a53aaa885", script_sha256=digest(__file__),
        runtime=asdict(model.get_runtime_info()), torch=torch.__version__, transformers=transformers.__version__,
        gpu=torch.cuda.get_device_name(), scoring=dict(
            rendering="Mistral local tokenizer chat template; one user turn, add_generation_prompt=True",
            labels={" A":1098," B":1133}, scores="raw pre-softmax next-token logits at the assistant boundary",
            exact_tie="A", max_receiver_tokens=MAX_INPUT, use_cache=False),
        bootstrap=dict(draws=BOOTSTRAP_DRAWS, seed=SEED, unit="pair", method="percentile")))
    records = []
    with torch.inference_mode(), (args.out / "paired_predictions.jsonl").open("x", encoding="utf-8") as output:
        for i, row in enumerate(rows, 1):
            outputs = pair_inference(model, row["question"], row["receiver_prompt"], (row["context_a"], row["context_b"]))
            for result in outputs:
                record = grade(row, *result)
                output.write(json.dumps(record, ensure_ascii=False) + "\n")
                records.append(record)
            output.flush()
            if i % 10 == 0 or i == len(rows):
                print(f"Progress: {i}/{len(rows)} pairs", flush=True)
    stats, table = summary(records, [r["pair_id"] for r in rows])
    dump(args.out / "summary.json", stats)
    (args.out / "summary.md").write_text(table, encoding="utf-8")
    print(table, flush=True)

if __name__ == "__main__":
    main()

