import json,random,hashlib,re,unicodedata,collections
from pathlib import Path
import pyarrow.parquet as pq
r=Path(__file__).resolve().parent
norm=lambda s:re.sub(r'[^\w]+',' ',unicodedata.normalize('NFKC',s).casefold()).strip()
def comps(x):return {int(d['id']) for d in x['question_decomposition']}
def context(x):return '\n\n'.join('Passage %d:\n%s\n%s'%(i+1,p['title'],p['paragraph_text']) for i,p in enumerate(x['paragraphs']))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert (r/'parquet_ready').exists()
tr=pq.read_table(r/'raw/train.parquet').to_pylist();dv=pq.read_table(r/'raw/validation.parquet').to_pylist()
assert len(tr)==19938 and len(dv)==2417
for rows in [tr,dv]:assert all(x['answerable'] for x in rows) and len({x['id'] for x in rows})==len(rows)
# Cross-check content against the separately downloaded original JSONL prefix.
checked=0
with (r/'raw/musique_ans_v1.0_train.jsonl').open() as f:
 for line in f:
  try:x=json.loads(line)
  except json.JSONDecodeError:break
  assert x==tr[checked],('parquet/raw mismatch',checked)
  checked+=1
  if checked==100:break
assert checked==100
old=r.parent/'musique_qasper_eos_kd_transfer_chat_v1'
test=[json.loads(l) for l in (old/'data.jsonl').read_text().splitlines()];assert len(test)==200
index=collections.defaultdict(list)
for x in dv:index[norm(x['question'])].append(x)
assert all(norm(t['question']) in index for t in test)
match={t['id']:index[norm(t['question'])] for t in test}
testcomponents=set().union(*(comps(x) for vv in match.values() for x in vv))
testids={x['id'] for vv in match.values() for x in vv};testquestions={norm(x['question']) for x in test}
valpool=[x for x in dv if x['id'] not in testids and norm(x['question']) not in testquestions and not (comps(x)&testcomponents)]
random.Random(4201).shuffle(valpool);val=valpool[:240];assert len(val)==240
valcomponents=set().union(*(comps(x) for x in val));blocked=testcomponents|valcomponents
blockedq=testquestions|{norm(x['question']) for x in val};blockedids=testids|{x['id'] for x in val}
heldcontexts={norm(context(x)) for x in val}|{norm(x['context']) for x in test}
trainpool=[x for x in tr if x['id'] not in blockedids and norm(x['question']) not in blockedq and not(comps(x)&blocked) and norm(context(x)) not in heldcontexts]
random.Random(4202).shuffle(trainpool);train=trainpool[:1600];assert len(train)==1600
assert not(set().union(*(comps(x) for x in train))&blocked)
# Duplicate-question matches are conservatively unioned, including all source decompositions.
parent={x['id']:x['id'] for x in test}
def find(a):
 while parent[a]!=a:parent[a]=parent[parent[a]];a=parent[a]
 return a
seen={}
for t in test:
 for c in set().union(*(comps(x) for x in match[t['id']])):
  if c in seen:parent[find(t['id'])]=find(seen[c])
  seen[c]=t['id']
groups={t['id']:find(t['id']) for t in test}
(r/'data').mkdir(exist_ok=True)
def convert(x,split):
 answers=list(dict.fromkeys([x['answer']]+x['answer_aliases']))
 return {'id':x['id'],'dataset':'musique','split':split,'question':x['question'],'context':context(x),'answer':x['answer'],'answers':answers,'metadata':{'source_id':x['id'],'component_ids':sorted(comps(x)),'hop_count':len(x['question_decomposition'])}}
for split,rows in [('train',[convert(x,'train') for x in train]),('validation',[convert(x,'validation') for x in val]),('test',test)]:
 (r/'data'/f'{split}.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in rows))
manifest={'source':'dgslibisey/MuSiQue mirror of musique_ans_v1.0 official-format files','official_source_train_count':len(tr),'official_source_dev_count':len(dv),'train_count':len(train),'validation_count':len(val),'test_count':len(test),'train_sample_seed':4202,'validation_sample_seed':4201,'training_seed':42,'raw_prefix_equal_parquet_rows':checked,'train_eligible_after_exclusions':len(trainpool),'validation_eligible_after_exclusions':len(valpool),'train_ids':[x['id'] for x in train],'validation_ids':[x['id'] for x in val],'test_matches':{k:[{'id':x['id'],'component_ids':sorted(comps(x))} for x in v] for k,v in match.items()},'test_bootstrap_groups':groups,'test_group_count':len(set(groups.values())),'train_validation_test_component_overlap':0,'test_question_mapping_count':len(match),'hop_distribution':{s:dict(collections.Counter(len(x['question_decomposition']) for x in rows)) for s,rows in [('train',train),('validation',val)]},'data_sha256':{s:sha(r/'data'/f'{s}.jsonl') for s in ['train','validation','test']},'notes':['Task adaptation on a fixed 1600-row subset of official training split; not a full-training-set run.','Test is the unchanged, previously inspected 200-example LongBench set; not a new untouched confirmation set.','No supporting annotations, component IDs or answers are included in sender context or receiver question.','Train/validation share no component IDs with the mapped 200 test questions; selected train also excludes validation component IDs.']}
(r/'data_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n');print(json.dumps({k:v for k,v in manifest.items() if k not in ['train_ids','validation_ids','test_matches','test_bootstrap_groups']},ensure_ascii=False),flush=True)
