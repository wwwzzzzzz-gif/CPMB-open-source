import json,hashlib,random,re,unicodedata
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq
r=Path(__file__).resolve().parent
data=r/'data';data.mkdir()
testpath=Path('/root/autodl-tmp/CPMB_phi/main_table_data.DrRMFGnG/longbench_hotpotqa_test.jsonl')
test=[json.loads(l) for l in testpath.read_text().splitlines()]
def norm(t):return re.sub(r'[^\w]+',' ',unicodedata.normalize('NFKC',t).casefold()).strip()
def h(t):return hashlib.sha256(norm(t).encode()).hexdigest()
testq={norm(x['question']) for x in test};testids={x['id'] for x in test};testctx={h(x['context']) for x in test}
table=pa.concat_tables([pq.read_table(p) for p in sorted((r/'raw').glob('train*.parquet'))])
assert len(table)==90447,len(table)
meta=table.select(['id','question','answer']).to_pylist()
eligible=[i for i,x in enumerate(meta) if x['id'] not in testids and norm(x['question']) not in testq]
random.Random(42).shuffle(eligible)
chosen=[];seenq=set();seenctx=set();excluded_duplicates=0
for i in eligible:
 x=table.slice(i,1).to_pylist()[0]
 ctx=x['context']
 if isinstance(ctx,dict):passages=list(zip(ctx['title'],ctx['sentences']))
 else:passages=[(z['title'],z['sentences']) if isinstance(z,dict) else z for z in ctx]
 text='\n\n'.join('Passage '+str(j+1)+':\n'+title+'\n'+''.join(sentences) for j,(title,sentences) in enumerate(passages))
 q=norm(x['question']);ch=h(text)
 if q in seenq or ch in seenctx or ch in testctx:
  excluded_duplicates+=1;continue
 seenq.add(q);seenctx.add(ch)
 chosen.append({'id':x['id'],'source_hotpot_id':x['id'],'dataset':'hotpotqa_distractor','question':x['question'].strip(),'context':text.strip(),'answer':x['answer'].strip(),'answers':[x['answer'].strip()],'supporting_facts':x['supporting_facts'],'type':x['type'],'level':x['level'],'source':'hotpotqa/hotpot_qa official train via hf-mirror'})
 if len(chosen)==2300:break
assert len(chosen)==2300
splits={'train':chosen[:2000],'validation':chosen[2000:],'test':test}
manifest={'source_train_total':len(table),'seed':42,'excluded_test_question_matches':len(meta)-len(eligible),'excluded_duplicate_contexts_or_questions':excluded_duplicates,'selection':'fixed seeded shuffle of official training rows, unique normalized question and full context; test excluded before sampling','supporting_facts_usage':'stored for auditing only; not used in prompts, selection, or training supervision','splits':{}}
for name,rows in splits.items():
 p=data/(name+'.jsonl');p.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in rows))
 manifest['splits'][name]={'count':len(rows),'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'ids':[x['id'] for x in rows]}
qs={k:{norm(x['question']) for x in v} for k,v in splits.items()};cs={k:{h(x['context']) for x in v} for k,v in splits.items()}
manifest['overlap_checks']={}
for a,b in [('train','validation'),('train','test'),('validation','test')]:
 check={'source_ids':len({x['id'] for x in splits[a]}&{x['id'] for x in splits[b]}),'normalized_questions':len(qs[a]&qs[b]),'normalized_full_contexts':len(cs[a]&cs[b])}
 assert not any(check.values()),check
 manifest['overlap_checks'][a+'__'+b]=check
(r/'data_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print('data prepared', {k:len(v) for k,v in splits.items()},manifest['overlap_checks'],flush=True)
