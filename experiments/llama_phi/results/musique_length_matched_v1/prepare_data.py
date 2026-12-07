import json,random,hashlib,re,statistics,time,collections,os
from pathlib import Path
import pyarrow.parquet as pq
from transformers import AutoTokenizer
r=Path(__file__).resolve().parent;src=r.parent/'musique_task_adaptation_v1'
tok=AutoTokenizer.from_pretrained('/root/autodl-tmp/models/Llama-3.1-8B-Instruct',local_files_only=True)
def save(f,x):(r/f).write_text(json.dumps(x,indent=2)+'\n')
def comps(x):return {int(d['id']) for d in x['question_decomposition']}
def body(p):return p['title']+'\n'+p['paragraph_text']
def render(ps):return '\n\n'.join('Passage %d:\n%s'%(i+1,p['body']) for i,p in enumerate(ps))
def ids(s):return tok(s,add_special_tokens=False)['input_ids']
tr=pq.read_table(src/'raw/train.parquet').to_pylist();dv=pq.read_table(src/'raw/validation.parquet').to_pylist();old=json.loads((src/'data_manifest.json').read_text())
# Audit the complete official splits rather than inferring from the previous subsets.
audit={}
for split,rows in [('train',tr),('validation',dv)]:
 lengths=[]
 for i in range(0,len(rows),64):
  texts=[render([{'body':body(p)} for p in x['paragraphs']]) for x in rows[i:i+64]]
  enc=tok(texts,add_special_tokens=False,return_attention_mask=False,return_token_type_ids=False)['input_ids'];lengths.extend(map(len,enc))
 audit[split]={'count':len(rows),'mean_tokens':statistics.mean(lengths),'max_tokens':max(lengths),'at_least_12000':sum(n>=12000 for n in lengths),'at_least_15000':sum(n>=15000 for n in lengths)}
 print('OFFICIAL_LENGTH',split,audit[split],flush=True);save('official_length_audit.json',audit)
assert audit['train']['at_least_12000']==audit['validation']['at_least_12000']==0,'Natural long examples exist: inspect before synthesizing'
byid={x['id']:x for x in tr+dv};trainbase=[byid[i] for i in old['train_ids']];valbase=[byid[i] for i in old['validation_ids']]
testcomponents={int(c) for matches in old['test_matches'].values() for x in matches for c in x['component_ids']};valcomponents=set().union(*(comps(x) for x in valbase));traincomponents=set().union(*(comps(x) for x in trainbase))
trainpool=[x for x in tr if not(comps(x)&(valcomponents|testcomponents))];valpool=[x for x in dv if not(comps(x)&(traincomponents|testcomponents))]
assert not(set().union(*(comps(x) for x in trainpool)) & set().union(*(comps(x) for x in valpool)))
(r/'data').mkdir();manifest={'construction':'synthetic length augmentation from official MuSiQue paragraphs, NOT an official LongBench training split','target_context_tokens':[15000,16000],'all_base_paragraphs_preserved':True,'distractor_selection':'different record, different title from all base paragraphs; unique non-supporting paragraph texts; no use of gold answers in selection','train_seed':4211,'validation_seed':4212,'train_source_ids':old['train_ids'],'validation_source_ids':old['validation_ids'],'test_unchanged':True,'component_overlap_train_validation_test':0,'online_sender_cache':True,'splits':{}}
for split,bases,pool,seed in [('train',trainbase,trainpool,4211),('validation',valbase,valpool,4212)]:
 rng=random.Random(seed);donors=[];seen=set()
 for x in pool:
  for p in x['paragraphs']:
   text=body(p)
   if p['is_supporting'] or text in seen:continue
   seen.add(text);donors.append({'body':text,'title':p['title'],'source_id':x['id'],'component_ids':sorted(comps(x))})
 # Precompute each donor's approximate rendered length once.
 dl=[]
 for i in range(0,len(donors),256):
  enc=tok([p['body'] for p in donors[i:i+256]],add_special_tokens=False,return_attention_mask=False,return_token_type_ids=False)['input_ids'];dl.extend(len(x)+8 for x in enc)
 for d,n in zip(donors,dl):d['approx_tokens']=n
 lengths=[];records=[];started=time.time()
 with (r/'data'/(split+'.jsonl')).open('x') as handle,(r/'data'/(split+'.construction.jsonl')).open('x') as auditfile:
  for index,x in enumerate(bases):
   target=rng.randint(15000,16000);ps=[{'body':body(p),'base':True,'title':p['title'],'source_id':x['id']} for p in x['paragraphs']];original=[p['body'] for p in ps];blocked={p['title'] for p in ps};used=set(original);estimate=len(ids(render(ps)))
   while estimate<target+80:
    d=donors[rng.randrange(len(donors))]
    if d['source_id']==x['id'] or d['title'] in blocked or d['body'] in used:continue
    used.add(d['body']);ps.append(dict(d,base=False));estimate+=d['approx_tokens']
   rng.shuffle(ps)
   for _ in range(30):
    context=render(ps);n=len(ids(context))
    if target-64<=n<=target+64:break
    if n>target+64:
     j=next(i for i in range(len(ps)-1,-1,-1) if not ps[i]['base']);d=ps[j];dt=ids(d['body']);remove=n-target+16
     if len(dt)<=remove+32:ps.pop(j)
     else:ps[j]=dict(d,body=tok.decode(dt[:-remove],skip_special_tokens=True),trimmed_distractor=True)
    else:
     d=donors[rng.randrange(len(donors))]
     if d['source_id']==x['id'] or d['title'] in blocked or d['body'] in used:continue
     used.add(d['body']);ps.insert(rng.randrange(len(ps)+1),dict(d,base=False))
   else:raise RuntimeError('Could not fit context target')
   assert 14900<=n<=16064 and all(any(p['base'] and p['body']==b for p in ps) for b in original)
   prefix='Read the following scientific paper and answer the question.\n\nQuestion:\n'+x['question'].strip()+'\n\nDocument:\n';full_length=len(tok(prefix+context,add_special_tokens=True)['input_ids']);assert full_length<=16384
   a=list(dict.fromkeys([x['answer']]+x['answer_aliases']));row={'id':x['id']+'__long_v1','dataset':'musique','split':split,'question':x['question'],'context':context,'answer':x['answer'],'answers':a,'metadata':{'source_id':x['id'],'component_ids':sorted(comps(x)),'hop_count':len(x['question_decomposition']),'augmentation':'length_v1','context_tokens':n}}
   handle.write(json.dumps(row,ensure_ascii=False)+'\n');auditfile.write(json.dumps({'id':row['id'],'source_id':x['id'],'target_tokens':target,'context_tokens':n,'sender_prompt_tokens':full_length,'base_paragraph_count':len(original),'base_positions':[i for i,p in enumerate(ps) if p['base']],'distractor_source_ids':sorted({p['source_id'] for p in ps if not p['base']}),'context_sha256':hashlib.sha256(context.encode()).hexdigest()})+'\n');lengths.append(n)
   if (index+1)%50==0 or index+1==len(bases):save('data_progress.json',{'split':split,'completed':index+1,'total':len(bases),'seconds':time.time()-started});print('AUGMENT',split,index+1,'seconds',round(time.time()-started),flush=True)
 manifest['splits'][split]={'count':len(bases),'mean_context_tokens':statistics.mean(lengths),'median_context_tokens':statistics.median(lengths),'min':min(lengths),'max':max(lengths),'jsonl_sha256':hashlib.sha256((r/'data'/(split+'.jsonl')).read_bytes()).hexdigest(),'donor_pool_records':len(pool),'donor_unique_paragraphs':len(donors)}
(r/'data/test.jsonl').symlink_to(src/'data/test.jsonl');manifest['test_sha256']=hashlib.sha256((r/'data/test.jsonl').read_bytes()).hexdigest();save('data_manifest.json',manifest);(r/'data_ready').write_text('ready\n');print('DATA_READY',json.dumps(manifest['splits']),flush=True)
