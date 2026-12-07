import json
from collections import Counter
from pathlib import Path
from string import ascii_uppercase
from cpmb.data.input_builders import build_openbookqa_receiver_input

root=Path(__file__).resolve().parent
archive=root.parents[1]/"main_table_data.DrRMFGnG"
data=root/"data"
data.mkdir()
all_ids=set()
for split,count in (("train",1119),("validation",299),("test",1172)):
    source=(archive/"arc_full_reconstructed"/f"arc_challenge_{split}.jsonl") if split!="test" else (archive/"arc_challenge_test_fixed_budget_text_v01.jsonl")
    rows=[json.loads(line) for line in source.read_text().splitlines()]
    assert len(rows)==count
    histogram=Counter()
    for r in rows:
        assert r["id"] not in all_ids
        all_ids.add(r["id"])
        choices=r["choices"]
        assert 3<=len(choices)<=5 and all(c["text"].strip() for c in choices)
        labels=[c["label"] for c in choices]
        assert len(set(labels))==len(choices) and r["answer"] in labels
        assert r["sender_input"].strip() and r["receiver_input"].strip()
        histogram[len(choices)]+=1
        if split!="test":
            gold=ascii_uppercase[labels.index(r["answer"])]
            for i,c in enumerate(choices):
                c["label"]=ascii_uppercase[i]
            r.update(answer=gold,gold=gold,answerKey=gold,receiver_input=build_openbookqa_receiver_input(r["question"],choices))
        else:
            assert labels==list(ascii_uppercase[:len(choices)])
    destination=data/f"{split}.jsonl"
    if split=="test": destination.symlink_to(source)
    else: destination.write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows))
    if split=="validation":
        smoke=[r for r in rows if len(r["choices"])!=4]+[r for r in rows if len(r["choices"])==4][:4]
        assert len(smoke)==8 and {len(r["choices"]) for r in smoke}=={3,4,5}
        (data/"smoke_validation.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in smoke))
    print(split,len(rows),dict(histogram),flush=True)
