import hashlib
import json
import random
from collections import Counter
from pathlib import Path
import sys

FIRST = {
 "train": "Avery Priya Mateo Hana Karim Elena Devin Mei Jonah Sara Elias Chloe Amir Nora Ravi Imani Oscar Sofia Lucas Leila Owen Yara Ryan Nina Leo Tara Noah Clara Arjun Ada Maya Zane".split(),
 "validation": "Diana Simon Rina Milan Kira Hugo Sonia Joel Felix Asha Tessa Theo Lila Remy Sana Uma".split(),
 "test": "Greta Niko Anya Paolo Cora Idris Ayla Ezra Rhea Gavin Juno Felix2 Viola Dahlia Orla Soren".replace("Felix2","Felicia").split(),
}
LAST = "Chen Garcia Brooks Park Malik Evans Reed Flores Hayes Singh Kim Rossi Ward Bennett Stone Hughes Silva Ito Patel Wright Lewis Hale Ali Costa Price Vega Shah Lin Green Cole Martin Patel".split()
FACT = [
 "The designated lead for project {project} is {name}.",
 "For project {project}, the designated lead is {name}.",
 "Project {project} lists {name} as its designated lead.",
 "The project register identifies {name} as the designated lead for project {project}.",
]
UNSEEN = [
 "The assignment record confirms that {name} is responsible for leading project {project}.",
 "Leadership of project {project} has been assigned to {name}.",
 "According to the current roster, {name} leads project {project}.",
 "The person appointed to head project {project} is {name}.",
]
QUESTION = "Who is the designated lead for project {project}?"
UNSEEN_QUESTION = [
 "Who has been assigned to lead project {project}?",
 "Which person is in charge of leading project {project}?",
 "Who heads project {project} according to the record?",
 "Name the person appointed to lead project {project}.",
]
SPECS = [("train", "seen", 3000, 101), ("validation", "seen", 500, 102),
         ("test", "seen", 500, 103), ("test", "unseen", 500, 104)]

def render(rows, path):
    raw = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")
    path.write_bytes(raw)
    return {"count": len(rows), "sha256": hashlib.sha256(raw).hexdigest()}

def main():
    out = Path(sys.argv[1])
    sets = {"train": [], "validation": [], "test": []}
    # Assign project IDs from nonoverlapping ranges, with no split cue in the question format.
    projects = random.Random(20261112).sample(range(1000000, 10000000), 60000)
    projects = iter(projects)
    for split, group, n, seed in SPECS:
        rng = random.Random(seed)
        names = sorted({f"{f} {l}" for f in FIRST[split] for l in LAST})
        labels = ["A"] * (n//2) + ["B"] * (n//2)
        rng.shuffle(labels)
        for i, gold_a in enumerate(labels):
            length = rng.randint(7, 11)
            target_index = rng.randrange(length)
            target = "R-" + str(next(projects))
            names_for_pair = rng.sample(names,length+1)
            a,b = names_for_pair[:2]
            opts = {"A":a,"B":b} if gold_a=="A" else {"A":b,"B":a}
            templates = FACT if group=="seen" else UNSEEN
            template = rng.randrange(len(templates))
            q = (QUESTION if group=="seen" else UNSEEN_QUESTION[template]).format(project=target)
            lines = [rng.choice(templates).format(project="R-"+str(next(projects)),name=name)
                     for name in names_for_pair[2:]]
            def doc(name):
                chunks = lines.copy()
                chunks.insert(target_index,templates[template].format(project=target,name=name))
                return "\n".join(chunks)
            context_a,context_b=doc(a),doc(b)
            gold_b = "B" if gold_a=="A" else "A"
            prompt = f"{q}\n\nA. {opts['A']}\nB. {opts['B']}\n\nRespond with A or B only.\nAnswer:"
            sets[split].append(dict(pair_id=f"cpmb_paired_v1_{split}_{group}_{i+1:04d}",
                                    question=q, context_a=context_a, context_b=context_b, answer_a=a, answer_b=b,
                                    options=opts, receiver_prompt=prompt, gold_option_a=gold_a, gold_option_b=gold_b,
                                    evaluation_group=group, evidence_line_index=target_index))
    ids=set()
    metadata = {"generator": "generate_paired_v1.py", "seed_spec": SPECS, "splits": {}}
    for split,rows in sets.items():
        assert Counter(r["gold_option_a"] for r in rows) == {"A": len(rows)//2, "B":len(rows)//2}
        for r in rows:
            assert r["pair_id"] not in ids
            ids.add(r["pair_id"])
            assert r["context_a"].replace(r["answer_a"],r["answer_b"],1) == r["context_b"]
            assert r["answer_b"] not in r["context_a"] and r["answer_a"] not in r["context_b"]
        metadata["splits"][split] = render(rows,out/(split+".jsonl"))
    assert len(ids)==4500
    metadata["pilot"] = render(sets["train"][:1000],out/"train_pilot_1000.jsonl")
    (out/"dataset_manifest.json").write_text(json.dumps(metadata,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(metadata,indent=2))
if __name__ == "__main__":
    main()
