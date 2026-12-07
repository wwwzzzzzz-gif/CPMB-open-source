import argparse
import hashlib
import inspect
import json
import re
import sys
from pathlib import Path
from dataclasses import asdict

import numpy as np
import torch
import transformers
from cpmb.data.sample_formats import QASample
from cpmb.data.train_dataset import cpmb_collate_fn
from cpmb.data.input_builders import build_cpmb_receiver_prompt
from cpmb.models.cpmb_model import CPMBModel
from cpmb.eval.model_wrappers import generate_text

DATA_SHA = "093721cf24caff641a23680ef23d5d765b11ebac5cc86b4ce0399467d441e89e"
WEIGHT_SHA = "33cb3faa98b81b78c3152d5a745113250e51087edfb862f2b5a8eba6663948ff"
CONDITIONS = ("CPMB", "Full-Text", "No-Comm")
INSTRUCTION = "Give only the person's full name on the first line."
RECEIVER_CAP = 4096
NEW_TOKENS = 16
PUNCT = " .,!?:;\"'()[]{}\u201c\u201d\u2018\u2019"
N_BOOT = 10000
SEED = 42

def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

def normalize(text):
    return " ".join(text.casefold().split()).strip(PUNCT)

def extract(raw):
    line = next((s.strip() for s in raw.splitlines() if s.strip()), "")
    return normalize(re.sub(r"^answer\s*:\s*", "", line, count=1, flags=re.I))

def validate(rows, expected_count):
    assert len(rows) == len({r["pair_id"] for r in rows}) == expected_count
    for row in rows:
        pid = row["pair_id"]
        assert all(isinstance(row[k], str) and row[k].strip() for k in
                   ("pair_id", "question", "context_a", "context_b", "answer_a", "answer_b")), pid
        target, = re.findall(r"\bR-\d+\b", row["question"])
        a, b = row["answer_a"], row["answer_b"]
        assert normalize(a) != normalize(b), pid
        contexts = [row["context_a"], row["context_b"]]
        hits = []
        for ctx, answer in zip(contexts, (a, b)):
            assert len(re.findall(r"\b" + target + r"\b", ctx)) == 1, pid
            line, = [s for s in ctx.splitlines() if target in s]
            assert line.count(answer) == 1, pid
            hits.append(line)
        assert hits[0].replace(a, b) == hits[1], pid
        assert contexts[0].replace(hits[0], hits[1], 1) == contexts[1], pid

def debug_data():
    return [
        {
            "pair_id": f"debug_{i}",
            "question": f"Who is the designated lead for project R-{8200000+i}?",
            "context_a": f"The designated lead for project R-7000000 is Celia Ford.\nFor project R-{8200000+i}, the designated lead is {a}.\nThe designated lead for project R-7000001 is Adrian Wells.",
            "context_b": f"The designated lead for project R-7000000 is Celia Ford.\nFor project R-{8200000+i}, the designated lead is {b}.\nThe designated lead for project R-7000001 is Adrian Wells.",
            "answer_a": a, "answer_b": b,
        }
        for i, (a,b) in enumerate((("Maya Patel","Leon Garcia"),("Grace Hall","Omar Abbas"),
                                    ("Rosa Lewis","Isaac Wang"),("Lena Moore","Jacob Kim")))
    ]

def make_batch(question, context=""):
    return cpmb_collate_fn([{"sample": QASample("inference", question, context, "")}])

def compare(row, condition, raw_a, raw_b, diagnostics):
    a, b = map(normalize, (row["answer_a"], row["answer_b"]))
    pa, pb = map(extract, (raw_a, raw_b))
    return dict(pair_id=row["pair_id"], condition=condition,
                answer_a=row["answer_a"], answer_b=row["answer_b"],
                raw_a=raw_a, raw_b=raw_b, normalized_a=pa, normalized_b=pb,
                a_correct=pa == a, b_correct=pb == b,
                correct_follow=pa == a and pb == b, reverse_follow=pa == b and pb == a,
                diagnostics=diagnostics)

def evaluate_pair(model, row):
    question = row["question"]
    receiver_question = f"{question}\n{INSTRUCTION}"
    prompt = build_cpmb_receiver_prompt(receiver_question)
    lm = model.loaded_receiver_model
    def prompt_len(text):
        n = len(lm.tokenizer(text, add_special_tokens=True)["input_ids"])
        if n > RECEIVER_CAP:
            raise ValueError(f"Receiver truncation: {row['pair_id']}, tokens={n}")
        return n
    plen = prompt_len(prompt)
    prompt_sha = hashlib.sha256(prompt.encode()).hexdigest()
    receiver_batch = make_batch(receiver_question)
    cpmb = []
    cpm_diag = []
    full = []
    full_lengths = []
    for context in (row["context_a"], row["context_b"]):
        packet = model.build_packet_batch(make_batch(question, context))
        state = packet.packets[0]
        assert state.metadata.get("prompt_was_truncated") is False, state.metadata
        tensor = packet.stacked_packet_tensor
        assert list(tensor.shape) == [1, 32, 256] and torch.isfinite(tensor).all()
        prediction, _, reader = model.generate(receiver_batch, RECEIVER_CAP, NEW_TOKENS, packet)
        assert set(reader.injection_state) == {10,18,26}, reader.injection_state
        assert all(v.get("called") for v in reader.injection_state.values()), reader.injection_state
        cpmb.append(prediction[0])
        cpm_diag.append({
            "sender_prompt_tokens": state.metadata.get("sender_prompt_token_length"),
            "sender_truncated": state.metadata.get("prompt_was_truncated"),
            "receiver_prompt_tokens": reader.prompt_token_lengths[0],
            "receiver_prompt_sha256": prompt_sha,
            "packet_sha256": hashlib.sha256(tensor.detach().float().cpu().numpy().tobytes()).hexdigest(),
            "injection_layers": sorted(reader.injection_state),
        })
        full_prompt = f"Document:\n{context}\n\n{prompt}"
        full_lengths.append(prompt_len(full_prompt))
        full.append(generate_text(lm, full_prompt, RECEIVER_CAP, NEW_TOKENS))
    no = generate_text(lm, prompt, RECEIVER_CAP, NEW_TOKENS)
    return [
        compare(row, "CPMB", *cpmb, dict(a=cpm_diag[0], b=cpm_diag[1])),
        compare(row, "Full-Text", *full, dict(prompt_tokens=full_lengths)),
        compare(row, "No-Comm", no, no, dict(prompt_tokens=plen, prompt_sha256=prompt_sha)),
    ]

def summarize(records, ids):
    n = len(ids)
    stats = {}
    for condition in CONDITIONS:
        rows = [r for r in records if r["condition"] == condition]
        assert [r["pair_id"] for r in rows] == ids
        keys = ("a_correct","b_correct","correct_follow","reverse_follow")
        counts = {k:sum(r[k] for r in rows) for k in keys}
        delta = np.array([int(r["correct_follow"]) - int(r["reverse_follow"]) for r in rows])
        rng = np.random.default_rng(SEED)
        boot = np.concatenate([delta[rng.integers(n, size=(500,n))].mean(axis=1)
                               for _ in range(N_BOOT // 500)])
        counts["net_follow"] = int(delta.sum())
        stats[condition] = dict(n_pairs=n, counts=counts,
                                percent={k:100*v/n for k,v in counts.items()},
                                net_bootstrap_95_percent=(100*np.quantile(boot,[.025,.975])).tolist())
    return stats

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--setup", type=Path, required=True)
    p.add_argument("--sender", required=True)
    p.add_argument("--receiver", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--debug", action="store_true")
    args = p.parse_args()
    assert sha(args.data) == DATA_SHA and sha(args.checkpoint) == WEIGHT_SHA
    rows = debug_data() if args.debug else [json.loads(l) for l in args.data.read_text(encoding="utf-8-sig").splitlines()]
    validate(rows, 4 if args.debug else 500)
    args.out.mkdir(parents=True, exist_ok=False)
    setup = json.loads(args.setup.read_text())["config"]
    assert setup["experiment_name"] == "llama_mistral_v03_stage2_diag_ce_only_seed42"
    params = {k:v for k,v in setup.items() if k in inspect.signature(CPMBModel).parameters and
              k not in {"sender_model_name_or_path","receiver_model_name_or_path","device","use_sender_cache_only","packet_cache_dir"}}
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = CPMBModel(args.sender, args.receiver, "cuda", **params)
    ckpt = model.load_trainable_checkpoint(str(args.checkpoint))
    print("Checkpoint metadata keys:", sorted(ckpt), flush=True)
    del ckpt
    model.eval()
    for lm in (model.loaded_sender_model.model, model.loaded_receiver_model.model):
        lm.eval()
    write_json(args.out / "run_manifest.json", {
        "command": sys.argv, "debug": args.debug, "data_sha256": DATA_SHA,
        "checkpoint_sha256": WEIGHT_SHA, "checkpoint": str(args.checkpoint),
        "checkpoint_source": "Qasper stage2_diag CE-only seed42 checkpoint_best.pt, main table linkage unverified",
        "setup_sha256": sha(args.setup), "packet_config": params,
        "code_base_commit": "4b0d35a1ea44d028d1edcc638d95778a53aaa885",
        "script_sha256": sha(__file__), "torch": torch.__version__, "transformers": transformers.__version__,
        "gpu": torch.cuda.get_device_name(), "runtime": asdict(model.get_runtime_info()),
        "generation": {"do_sample": False, "max_new_tokens": NEW_TOKENS,
                       "receiver_max_input_tokens": RECEIVER_CAP, "answer_instruction": INSTRUCTION},
        "scoring": "First nonempty line, strip optional leading Answer:, casefold, collapse whitespace, strip surrounding punctuation, exact match.",
        "bootstrap": {"seed": SEED, "draws": N_BOOT, "unit": "pair", "interval": "percentile"}
    })
    records = []
    with torch.inference_mode(), (args.out / "paired_predictions.jsonl").open("x", encoding="utf-8") as output:
        for i,row in enumerate(rows,1):
            for result in evaluate_pair(model,row):
                output.write(json.dumps(result, ensure_ascii=False)+"\n")
                records.append(result)
            output.flush()
            if i % 10 == 0 or i == len(rows):
                print(f"Progress: {i}/{len(rows)} pairs", flush=True)
    stats = summarize(records, [row["pair_id"] for row in rows])
    write_json(args.out / "summary.json", stats)
    header = "| Condition | N | A accuracy | B accuracy | Correct follow | Reverse follow | Net follow | Net 95% CI |"
    lines = [header, "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for condition, s in stats.items():
        keys = ("a_correct","b_correct","correct_follow","reverse_follow","net_follow")
        cells = [f'{s["counts"][k]}/{s["n_pairs"]} ({s["percent"][k]:.2f}%)' for k in keys]
        low, high = s["net_bootstrap_95_percent"]
        lines.append("| " + " | ".join([condition,str(s["n_pairs"]),*cells,f"[{low:.2f}%, {high:.2f}%]"]) + " |")
    table = "\n".join(lines)+"\n"
    (args.out / "summary.md").write_text(table,encoding="utf-8")
    print(table,flush=True)

if __name__ == "__main__":
    main()

