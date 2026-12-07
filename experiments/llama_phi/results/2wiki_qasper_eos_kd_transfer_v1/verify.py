import json,sys,statistics
from pathlib import Path
from cpmb.eval.metrics import compute_token_f1,compute_exact_match
r=Path(__file__).resolve().parent;s=sys.argv[1];n=2 if s=="smoke" else 200
g=[json.loads(l) for l in (r/"data.jsonl").read_text().splitlines()][:n]
out={"stage":s,"count":n,"results":{}}
for m in ["cpmb","no_comm","text_comm"]:
 rows=[json.loads(l) for l in (r/s/(m+".jsonl")).read_text().splitlines()]
 assert len(rows)==n and [x["id"] for x in rows]==[x["id"] for x in g]
 for x,y in zip(rows,g):
  assert x["gold_answer"]==y["answer"]
  x.update(all_gold_answers=y["answers"],longbench_f1=max(compute_token_f1(x["prediction"],a) for a in y["answers"]),longbench_em=max(compute_exact_match(x["prediction"],a) for a in y["answers"]))
 (r/s/(m+".scored.jsonl")).write_text("".join(json.dumps(x)+"\n" for x in rows))
 out["results"][m]={"f1":statistics.mean(x["longbench_f1"] for x in rows),"exact_match":statistics.mean(x["longbench_em"] for x in rows),"count":n}
(r/s/"verified.json").write_text(json.dumps(out,indent=2)+"\n")
print(json.dumps(out),flush=True)
