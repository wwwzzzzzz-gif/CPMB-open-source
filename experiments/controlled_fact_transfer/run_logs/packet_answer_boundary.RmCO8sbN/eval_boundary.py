import argparse
import hashlib
import inspect
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from cpmb.data.input_builders import build_cpmb_receiver_prompt
from cpmb.data.train_dataset import CPMBTrainDataset, cpmb_collate_fn
from cpmb.eval.eval_cpmb import build_packet_replacement_plan, perturb_packet_tensor
from cpmb.models.cpmb_model import CPMBModel

ROOT = Path("/root/autodl-tmp/CPMB")
OLD = ROOT/"run_logs/packet_semantics_full500.oeZ3x8ap/results/hotpotqa_longqa/hotpotqa_packet_semantics_full500_gen16"
MODES = ("full","mismatched","same_label_mismatched","hard_negative","zero","random","no_comm")
REPLACEMENTS = ("mismatched","same_label_mismatched","hard_negative")
METRICS = ("p_linebreak", "p_eos", "p_boundary", "p_plain_text")
SEED = 42
DRAWS = 10000

def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def dump(path, obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")

def jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]

def mean(x):
    return float(np.mean(x))

def history_stats(out):
    stats = {}
    raw_by_mode = {}
    for mode in MODES[:-1]:
        rows = jsonl(OLD/mode/"predictions.jsonl")
        assert len(rows) == len({r["id"] for r in rows}) == 500
        raw = [r.get("raw_prediction",r["prediction"]) for r in rows]
        raw_by_mode[mode] = rows
        words = lambda t: len(t.split())
        stats[mode] = dict(n=len(rows), raw_mean_words=mean([words(x) for x in raw]),
                           cleaned_mean_words=mean([words(r.get("cleaned_prediction",r["prediction"])) for r in rows]),
                           raw_multiline_count=sum("\n" in x.strip() for x in raw),
                           raw_first_nonempty_line_mean_words=mean([words(next((s for s in x.splitlines() if s.strip()),"")) for x in raw]),
                           raw_question_continuation_count=sum(bool(re.search(r"\n\s*(?:Question|Q)\s*:",x,re.I)) for x in raw))
    dump(out/"historical_generation_lengths.json",stats)
    return raw_by_mode,stats

def make_classes(tok, logits_vocab):
    eos_id = tok.eos_token_id
    specials = set(tok.all_special_ids)
    newline, plain = [], []
    for i in range(min(len(tok),logits_vocab)):
        if i in specials:
            continue
        text = tok.decode([i],skip_special_tokens=False,clean_up_tokenization_spaces=False)
        if "\n" in text or "\r" in text:
            newline.append(i)
        elif text.strip() and "\ufffd" not in text:
            plain.append(i)
    assert newline and eos_id not in newline and 0 <= eos_id < logits_vocab
    return newline,[eos_id],plain

def probability_rows(logits, classes):
    lp = logits.float().log_softmax(-1)
    p = lp.exp()
    line,eos,plain = (p[:,ids].sum(-1) for ids in classes)
    data = torch.stack([line,eos,line+eos,plain],-1).cpu().tolist()
    return data, logits.argmax(-1).cpu().tolist()

def score(model, prompts, packet, classes):
    lm=model.loaded_receiver_model
    tok=lm.tokenizer
    encoded=tok(prompts,padding=True,return_tensors="pt",truncation=False)
    encoded={k:v.to(lm.device) for k,v in encoded.items()}
    mask=encoded["attention_mask"]
    final=(mask * torch.arange(mask.shape[-1],device=lm.device)).argmax(-1)
    handles,state=[],{}
    if packet is not None:
        handles,state,_=model.receiver_packet_reader._register_hooks(packet)
    try:
        output=lm.model(**encoded,use_cache=False,return_dict=True)
        logits=output.logits[torch.arange(len(prompts),device=lm.device),final]
        assert torch.isfinite(logits).all()
    finally:
        for h in handles:
            h.remove()
    if packet is not None:
        assert sorted(state)==[10,18,26] and all(s["called"] for s in state.values())
    return probability_rows(logits,classes)

def summarize(rows,out):
    by_mode={m:[r for r in rows if r["condition"]==m] for m in MODES}
    n=len(by_mode["full"])
    means={m:{key:mean([r[key] for r in g]) for key in METRICS} for m,g in by_mode.items()}
    rng=np.random.default_rng(SEED)
    idx=rng.integers(n,size=(DRAWS,n))
    contrasts=[]
    for m in ("full",*REPLACEMENTS,"no_comm"):
        for b in (("zero","random","full") if m in REPLACEMENTS else ("zero","random")):
            for key in METRICS[:3]:
                a=np.array([r[key] for r in by_mode[m]])
                c=np.array([r[key] for r in by_mode[b]])
                delta=a-c
                contrasts.append(dict(condition=m,control=b,metric=key,delta_pp=mean(delta)*100,
                                      ci95_pp=(np.quantile(delta[idx].mean(1),[.025,.975])*100).tolist(),
                                      direction_counts=[int((delta>0).sum()),int((delta<0).sum()),int((delta==0).sum())]))
    tops={m:dict(Counter(r["top_class"] for r in g)) for m,g in by_mode.items()}
    dump(out/"summary.json",dict(n=n,means=means,top1_class_counts=tops,contrasts=contrasts))
    table=["| Condition | P(newline) | P(EOS) | P(either) | P(plain text) | Top-1 boundary |",
           "|---|---:|---:|---:|---:|---:|"]
    for m in MODES:
        p=means[m]
        table.append("| "+" | ".join([m,*[f"{p[k]*100:.2f}%" for k in METRICS],
                                      f"{tops[m].get('linebreak',0)+tops[m].get('eos',0)}/{n}"])+" |")
    (out/"summary.md").write_text("\n".join(table)+"\n",encoding="utf-8")
    print("\n".join(table),flush=True)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--debug",action="store_true")
    args=parser.parse_args()
    out=args.out
    out.mkdir(parents=True,exist_ok=False)
    raw,hist=history_stats(out)
    cfg=json.loads((OLD/"full/summary.json").read_text())["config"]
    dataset=CPMBTrainDataset(cfg["test_input_path"],cfg["test_packet_cache_dir"],require_sender_cache=True)
    assert len(dataset)==500
    ids=[s.id for s in dataset.samples]
    assert all([r["id"] for r in group]==ids for group in raw.values())
    plans={m:build_packet_replacement_plan(samples=dataset.samples,mode=m,mismatch_offset=1) for m in REPLACEMENTS}
    for mode,plan in plans.items():
        for i,s in enumerate(plan):
            past=raw[mode][i]
            assert s["source_id"]==past["packet_source_id"] and s["fallback_type"]==past["fallback_type"],(mode,i,s,past["packet_source_id"])
    allowed=inspect.signature(CPMBModel).parameters
    params={k:v for k,v in cfg.items() if k in allowed and k not in {"device","packet_cache_dir","use_sender_cache_only"}}
    model=CPMBModel(**params,device="cuda",packet_cache_dir=cfg["test_packet_cache_dir"],use_sender_cache_only=True)
    assert sha(cfg["checkpoint_path"])=="d871b2f7a9d431f5245eeb14a05386c989fbeb48201d1abdcbb5ef96686d4f3b"
    model.load_trainable_checkpoint(cfg["checkpoint_path"])
    model.eval()
    lm=model.loaded_receiver_model
    lm.model.eval()
    lm.tokenizer.padding_side="left"
    classes=make_classes(lm.tokenizer,lm.model.config.vocab_size)
    sets=[set(c) for c in classes]
    indices=list(range(8 if args.debug else 500))
    needed=set(indices)|{plans[m][i]["source_index"] for i in indices for m in REPLACEMENTS}
    dump(out/"run_manifest.json",dict(command=sys.argv,checkpoint=cfg["checkpoint_path"],checkpoint_sha256=sha(cfg["checkpoint_path"]),
           data=cfg["test_input_path"],data_sha256=sha(cfg["test_input_path"]),code="4b0d35a1ea44d028d1edcc638d95778a53aaa885",
           script_sha256=sha(__file__),config=params,original_run=str(OLD),force_prefix="native question prompt plus gold answer, no punctuation added",
           probability_definition="full vocabulary softmax at final forced token; newline includes any decoded LF/CR outside special tokens; EOS is tokenizer.eos_token_id; plain text excludes newline, whitespace-only and specials",
           newline_ids=classes[0],eos_ids=classes[1],bootstrap=dict(draws=DRAWS,seed=SEED,unit="question",method="paired percentile"),torch=torch.__version__))
    packets={}
    records=[]
    generator=torch.Generator(device="cuda").manual_seed(SEED*1000003+SEED)
    with torch.inference_mode():
        for i in sorted(needed):
            p=model.build_packet_batch(cpmb_collate_fn([dataset[i]])).stacked_packet_tensor[0]
            assert tuple(p.shape)==(32,256) and p.float().norm()>0
            packets[i]=p
        if args.debug:
            print("newline IDs",classes[0],"EOS",classes[1],flush=True)
        with (out/"next_token_predictions.jsonl").open("x",encoding="utf-8") as f:
            for start in range(0,len(indices),8):
                batch=indices[start:start+8]
                samples=[dataset.samples[i] for i in batch]
                base=[build_cpmb_receiver_prompt(s.question) for s in samples]
                prompts=[p+s.answer.strip() for p,s in zip(base,samples)]
                assert all(s.answer.strip() for s in samples)
                token_count=[len(lm.tokenizer(p).input_ids) for p in prompts]
                assert max(token_count)<4096
                for mode in MODES:
                    sources=[plans[mode][i]["source_index"] if mode in plans else i for i in batch]
                    tensors=[]
                    for i,j in zip(batch,sources):
                        pkt=packets[j]
                        if mode in ("zero","random"):
                            pkt,_=perturb_packet_tensor(pkt,mode=mode,random_packet_std=1.,random_packet_mode="match_rms",random_generator=generator)
                        tensors.append(pkt)
                    p,top=score(model,prompts,None if mode=="no_comm" else torch.stack(tensors),classes)
                    for i,j,prob,t,n in zip(batch,sources,p,top,token_count):
                        r=dict(id=ids[i],condition=mode,source_id=None if mode in ("zero","random","no_comm") else ids[j],
                               fallback_type=plans[mode][i]["fallback_type"] if mode in plans else None,
                               gold_answer=dataset.samples[i].answer,forced_input_tokens=n,top_token_id=t,
                               top_token=lm.tokenizer.decode([t],skip_special_tokens=False),
                               top_class=next((k for k,s in zip(("linebreak","eos","plain_text"),sets) if t in s),"other"),
                               **dict(zip(METRICS,prob)))
                        f.write(json.dumps(r,ensure_ascii=False)+"\n")
                        records.append(r)
                f.flush()
                if (start+len(batch))%40==0 or start+len(batch)==len(indices):
                    print("Progress:",start+len(batch),"/",len(indices),flush=True)
    assert len(records)==len(indices)*len(MODES)
    assert all([r["id"] for r in records if r["condition"]==m]==[ids[i] for i in indices] for m in MODES)
    summarize(records,out)

if __name__=="__main__":
    main()

