import argparse
import collections
import hashlib
import json
import random
import re
from pathlib import Path

FIRST = """Abigail Aisha Alejandro Alice Alina Amara Anika Anton Astrid Bianca Bruno Camila Cedric Celeste Colin Darius Della Diego Edith Eileen Elodie Emmett Erica Estelle Eva Farah Finn Flora Freya Gemma Giselle Grant Greta Harlan Hazel Hector Heidi Helena Holly Iris Isabel Ivan Jade Jalen Jana Jared Jasper Jill Joan Julia Kellan Kenzo Kiara Kian Laila Lana Lara Laurel Liam Linnea Lorenzo Lucia Lucien Luis Lyra Marco Maren Margo Marina Marisol Micah Mina Mireya Naomi Nia Noel Nolan Olive Omar Opal Orson Petra Rafael Reese Renee Robin Ronan Rosa Rowan Ruben Saira Selene Serena Sienna Silas Simone Stella Tariq Taryn Vera Walter Wyatt Yasmin Yusuf Zoe""".split()
LAST = """Alvarez Archer Bailey Banerjee Barrett Bauer Beck Bell Bishop Boone Bowen Briggs Burke Byrne Cabrera Calder Cano Carr Carson Castillo Chang Choi Clarke Cohen Collins Cruz Dalton Dawson Dean Duran Ellis Farley Foster Fox Franco Fulton Gaines Gilbert Glenn Grant Graves Gray Greene Guerra Hall Hardy Hart Hayes Herrera Hill Hodge Holmes Huang Hunt Irwin Jacobs Jensen Jordan Kaur Keller Khan Klein Knight Koch Kumar Lane Larson Lau Lawson Leung Levy Long Lowe Lynch Marsh Mason McKay Miles Mills Moran Moss Murphy Murray Nash Neves Nunez Olsen Ortiz Owen Page Payne Perez Perry Pierce Quinn Ramos Rao Ray Reeves Reid Ren Rhodes Rios Romero Roy Ruiz Russo Salas Santos Shaw Shen Simon Sloan Snow Song Soto Stark Stein Su Tan Tate Tran Vega Vo Wade Walsh Wang Webb West Wolfe Wong Wu Yu Zhang Zhou""".split()
TEMPLATES = (
    "The designated lead for project {project} is {name}.",
    "For project {project}, the designated lead is {name}.",
    "Project {project} lists {name} as its designated lead.",
    "The project register identifies {name} as the designated lead for project {project}.",
)
VARIANTS = ("original", "target_swap", "irrelevant_swap")
LABELS = ("A", "B")

def generate(n, seed, prefix, name_pool, project_pool):
    rng = random.Random(seed)
    labels = list("AB" * (n//2))
    rng.shuffle(labels)
    rng.shuffle(name_pool)
    rng.shuffle(project_pool)
    rows = []
    for i, gold in enumerate(labels):
        names = name_pool[i*8:(i+1)*8]
        projects = project_pool[i*8:(i+1)*8]
        assert len(set(names)) == len(set(projects)) == 8
        order = rng.sample(range(8),8)
        templates = [rng.choice(TEMPLATES) for _ in range(8)]
        assignments = dict(original=names, target_swap=[names[1],names[0],*names[2:]], irrelevant_swap=[*names[:2],names[3],names[2],*names[4:]])
        def document(variant):
            values = assignments[variant]
            return "\n".join(["Internal Project Register", *[templates[j].format(project=projects[j],name=values[j]) for j in order]])
        options = dict(zip(LABELS,names[:2] if gold=="A" else names[:2][::-1]))
        questions = []
        for k, role in enumerate(("primary","complement")):
            question = f"Who is the designated lead for project {projects[k]}?"
            prompt = f"{question}\n\nA. {options['A']}\nB. {options['B']}\n\nRespond with A or B only.\nAnswer:"
            labels_by_variant = {v:next(label for label in LABELS if options[label]==assignments[v][k]) for v in VARIANTS}
            questions.append(dict(question_id=role,target_project=projects[k],question=question,receiver_prompt=prompt,gold=labels_by_variant))
        rows.append(dict(group_id=f"{prefix}_{i+1:04d}",contexts={v:document(v) for v in VARIANTS},options=options,questions=questions,
            project_ids=projects,record_order=[projects[j] for j in order],people=names,assignments={v:dict(zip(projects,a)) for v,a in assignments.items()}))
    return rows

def verify(rows):
    assert len({r["group_id"] for r in rows}) == len(rows)
    assert len({p for r in rows for p in r["project_ids"]}) == len(rows)*8
    assert len({p for r in rows for p in r["people"]}) == len(rows)*8
    assert collections.Counter(r["questions"][0]["gold"]["original"] for r in rows)=={"A":len(rows)//2,"B":len(rows)//2}
    for r in rows:
        ctx,assign=r["contexts"],r["assignments"]
        projects=r["project_ids"]
        normalized={}
        for v in VARIANTS:
            lines=ctx[v].splitlines()[1:]
            assert len(lines)==8
            for name in r["people"]:
                assert len(re.findall(r"(?<!\w)"+re.escape(name)+r"(?!\w)",ctx[v]))==1
            for line,p in zip(lines,r["record_order"],strict=True):
                assert p in line and assign[v][p] in line
            normalized[v]=[line.replace(assign[v][p],"<NAME>") for line,p in zip(lines,r["record_order"],strict=True)]
        assert normalized["original"]==normalized["target_swap"]==normalized["irrelevant_swap"]
        for v,slots in (("target_swap",projects[:2]),("irrelevant_swap",projects[2:4])):
            assert {p for p in projects if assign["original"][p]!=assign[v][p]}==set(slots)
            assert all(assign[v][p]==assign["original"][q] for p,q in (slots,slots[::-1]))
        q1,q2=r["questions"]
        assert all(q1["gold"][v]!=q2["gold"][v] for v in VARIANTS)
        for q in r["questions"]:
            assert q["gold"]["original"]==q["gold"]["irrelevant_swap"]!=q["gold"]["target_swap"]
            assert all(r["options"][q["gold"][v]]==assign[v][q["target_project"]] for v in VARIANTS)

def write_rows(path,rows):
    with path.open("xb") as f:
        for r in rows: f.write((json.dumps(r,separators=(",",":"))+"\n").encode())
    return dict(groups=len(rows), documents=len(rows)*3, questions=len(rows)*2, sha256=hashlib.sha256(path.read_bytes()).hexdigest())

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    prior_paths=sorted(a.source.glob("ruler_cpmb_paired*.jsonl"))+[a.source/"cpmb_paired_training_v1"/f"{s}.jsonl" for s in ("train","validation","test")]
    prior="\n".join(p.read_text(encoding="utf-8-sig") for p in prior_paths)
    prior_names=set(re.findall(r"\b[A-Z][a-z]+ [A-Z][a-z]+\b",prior))
    prior_projects=set(re.findall(r"R-\d+",prior))
    names=sorted({f"{x} {y}" for x in FIRST for y in LAST}-prior_names)
    projects=[f"R-{i}" for i in range(8610000,8624000) if f"R-{i}" not in prior_projects]
    random.Random(2026111301).shuffle(names)
    random.Random(2026111302).shuffle(projects)
    formal=generate(500,2026111303,"swap_test",names[:4000],projects[:4000])
    smoke=generate(8,2026111304,"swap_smoke",names[4000:4064],projects[4000:4064])
    verify(formal+smoke)
    assert all(n not in prior_names for r in formal+smoke for n in r["people"])
    a.out.mkdir()
    result={
        "test_500.jsonl":write_rows(a.out/"test_500.jsonl",formal),
        "smoke_8.jsonl":write_rows(a.out/"smoke_8.jsonl",smoke),
    }
    with (a.out/"manifest.json").open("x",encoding="utf-8") as f:
        json.dump(dict(files=result,generator_seeds=[2026111301,2026111302,2026111303,2026111304],prior_inputs=[str(p.relative_to(a.source)) for p in prior_paths]),f,indent=2)
    print(json.dumps(result))

if __name__=="__main__":
    main()
