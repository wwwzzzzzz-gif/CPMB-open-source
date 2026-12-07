import json,torch
from pathlib import Path
r=Path(__file__).resolve().parent;rows=[json.loads(l) for l in (r/'data/train.jsonl').read_text().splitlines()];truncated=0;maxlen=0
for x in rows:
 p=r/'teacher_cache'/(x['id']+'.pt');c=torch.load(p,map_location='cpu',weights_only=True);assert c['sample_id']==x['id'] and len(c['positions'])>0
 m=c['metadata'];truncated+=int(m['prompt_was_truncated']);maxlen=max(maxlen,m['teacher_full_token_length']);assert m['teacher_model_name_or_path'].endswith('Phi-3.5-mini-instruct')
assert truncated==0
(r/'teacher_integrity.json').write_text(json.dumps({'count':len(rows),'truncated':truncated,'max_teacher_tokens':maxlen},indent=2)+'\n');print('Teacher integrity passed',len(rows),maxlen)
