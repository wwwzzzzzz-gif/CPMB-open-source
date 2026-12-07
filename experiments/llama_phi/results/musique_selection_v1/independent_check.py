import json,sys
from pathlib import Path
r=Path(__file__).resolve().parent
for n in ['expanded','balanced','combined']:
 p=r/n/'initial/predictions.jsonl'
 if not p.exists():continue
 xs=[json.loads(l) for l in p.read_text().splitlines()];cfg=json.loads((r/n/'variant.json').read_text())
 for x in xs:
  assert x['packet_length']==32 and x['packet_dim']==256
  assert x['selected_token_count']==cfg['t_sel'] and x['candidate_token_count']==cfg['t_cand']
  assert len(x['selected_token_positions'])==len(set(x['selected_token_positions']))==cfg['t_sel']
 print(n,len(xs),'passed',flush=True)
