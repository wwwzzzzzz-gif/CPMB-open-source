import argparse
import hashlib
import json
import math
import random
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

p = argparse.ArgumentParser()
p.add_argument("--data", type=Path, required=True)
p.add_argument("--model", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
p.add_argument("--limit", type=int)
args = p.parse_args()
digest = hashlib.sha256(args.data.read_bytes()).hexdigest()
assert digest == "65b062f6799118953e453e5bf99957af169f92361cd208a5d708c333e5b4fb86", digest
rows = [json.loads(line) for line in args.data.open()]
assert len(rows) == len({r["pair_id"] for r in rows}) == 500
assert sum(r["gold_option_a"] == "A" for r in rows) == 250
assert all({r["gold_option_a"],r["gold_option_b"]} == {"A","B"} for r in rows)
if args.limit:
    rows = rows[:args.limit]
tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)

def prepare(row, context):
    body = row["receiver_prompt"]
    if context is not None:
        body = context + "\n\n" + body
    rendered = tok.apply_chat_template([{"role":"user","content":body}], tokenize=False, add_generation_prompt=True)
    encoded = tok(rendered, add_special_tokens=False, return_offsets_mapping=True)
    ids = encoded.input_ids
    candidates = None
    for space in ("", " "):
        ext = [tok(rendered + space + label, add_special_tokens=False).input_ids for label in ("A", "B")]
        if all(x[:-1] == ids for x in ext) and ext[0][-1] != ext[1][-1]:
            candidates = [x[-1] for x in ext]
            break
    assert candidates is not None, repr(rendered[-100:])
    if context is None:
        return ids, [], candidates
    assert rendered.count(context) == 1
    boundary = rendered.index(context) + len(context)
    split = next(i for i, (_, end) in enumerate(encoded.offset_mapping) if end > boundary)
    assert 0 < split < len(ids)
    return ids[:split], ids[split:], candidates

prepared = []
for row in rows:
    a,b = [prepare(row,row["context_"+version]) for version in ("a","b")]
    nc = prepare(row,None)
    assert a[1] == b[1], row["pair_id"]
    assert a[2] == b[2] == nc[2]
    assert a[0] != b[0]
    prepared.append((a,b,nc))
print("token checks passed",len(rows),"label ids",prepared[0][0][2],flush=True)
model = AutoModelForCausalLM.from_pretrained(args.model,torch_dtype=torch.bfloat16,local_files_only=True,attn_implementation="sdpa").to("cuda").eval()
assert max(len(x[0])+len(x[1]) for triplet in prepared for x in triplet) < model.config.max_position_embeddings

def tensor(ids):
    return torch.tensor([ids], device="cuda", dtype=torch.long)

def score(prefix, suffix, candidates, cached):
    if cached:
        cached_state = model.model(input_ids=tensor(prefix),use_cache=True).past_key_values
        assert cached_state is not None
        out = model.model(input_ids=tensor(suffix),past_key_values=cached_state,use_cache=True)
    else:
        out = model.model(input_ids=tensor(prefix+suffix),use_cache=False)
    logits = model.lm_head(out.last_hidden_state[:, -1:, :])[0,0].float()
    values = logits[candidates].tolist()
    assert all(math.isfinite(v) for v in values)
    return dict(A=values[0], B=values[1])

def pred(values):
    return "A" if values["A"] >= values["B"] else "B"

def metrics(records):
    a = sum(r["prediction_a"] == r["gold_a"] for r in records)
    b = sum(r["prediction_b"] == r["gold_b"] for r in records)
    points = [(int(r["prediction_a"] == r["gold_a"] and r["prediction_b"] == r["gold_b"])
              - int(r["prediction_a"] != r["gold_a"] and r["prediction_b"] != r["gold_b"])) for r in records]
    n = len(records)
    rng = random.Random(42)
    boot = sorted(sum(rng.choices(points,k=n))*100/n for _ in range(10000))
    counts = dict(a_correct=a,b_correct=b,correct_follow=points.count(1),reverse_follow=points.count(-1),net_follow=sum(points))
    return dict(n=n,counts=counts,percent={k:v*100/n for k,v in counts.items()},net_ci95=[boot[249],boot[9749]])

args.out.mkdir(exist_ok=True)
records = {c:[] for c in ("native_kv","llama_full_text","llama_no_comm")}
parity = []
with torch.inference_mode(), (args.out/"predictions.jsonl").open("x", buffering=1) as f:
    for i,(row,(a,b,nc)) in enumerate(zip(rows,prepared,strict=True),1):
        a_gold,b_gold = row["gold_option_a"],row["gold_option_b"]
        nc_scores = score(*nc,False)
        kv = [score(*x,True) for x in (a,b)]
        full = [score(*x,False) for x in (a,b)]
        parity.extend(abs((x["A"]-x["B"])-(y["A"]-y["B"])) for x,y in zip(kv,full))
        for condition,(x,y) in zip(records,(kv,full,(nc_scores,nc_scores)),strict=True):
            result = dict(pair_id=row["pair_id"],condition=condition,gold_a=a_gold,gold_b=b_gold,prediction_a=pred(x),prediction_b=pred(y),scores_a=x,scores_b=y)
            records[condition].append(result)
            f.write(json.dumps(result)+"\n")
        if i == 1 or i % 25 == 0 or i == len(rows):
            print(f"{i}/{len(rows)} pairs complete, CUDA peak {torch.cuda.max_memory_reserved()/2**30:.2f} GiB",flush=True)
agreement=sum(x[f"prediction_{v}"]==y[f"prediction_{v}"] for x,y in zip(records["native_kv"],records["llama_full_text"]) for v in ("a","b"))
summary = dict(results={k:metrics(v) for k,v in records.items()}, parity=dict(agree=agreement,total=2*len(rows),max_abs_margin_delta=max(parity)),data_sha256=digest,model=str(args.model),labels=prepared[0][0][2])
with (args.out/"summary.json").open("x") as f:
    json.dump(summary,f,indent=2)
print(json.dumps(summary),flush=True)
if args.limit:
    assert agreement == 2*len(rows) and summary["results"]["llama_full_text"]["percent"]["correct_follow"] >= 75
