import json,statistics
from pathlib import Path
from cpmb.eval.metrics import score_prediction
r=Path(__file__).resolve().parent;g=[json.loads(l) for l in (r/'data/validation.jsonl').read_text().splitlines()];xs=[json.loads(l) for l in (r/'initial/predictions.jsonl').read_text().splitlines()];assert len(xs)==240 and [x['id'] for x in xs]==[x['id'] for x in g]
for x,y in zip(xs,g):
 ss=[score_prediction(x['prediction'],a) for a in y['answers']];x['single_answer_f1']=x['f1'];x['f1']=max(a.f1 for a in ss);x['exact_match']=max(a.exact_match for a in ss)
(r/'initial/scored.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in xs));report={'count':240,'f1':statistics.mean(x['f1'] for x in xs),'exact_match':statistics.mean(x['exact_match'] for x in xs)};(r/'initial/summary.json').write_text(json.dumps(report,indent=2)+'\n');print(report)
