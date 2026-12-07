import json,hashlib,time,requests
from pathlib import Path
r=Path(__file__).resolve().parent;out=r/'raw';out.mkdir(exist_ok=True)
repos={}
for repo in ['dgslibisey/MuSiQue','voidful/MuSiQue']:
 meta=requests.get('https://hf-mirror.com/api/datasets/'+repo,timeout=30);meta.raise_for_status()
 revision=meta.json()['sha']
 tree=requests.get('https://hf-mirror.com/api/datasets/'+repo+'/tree/'+revision+'?recursive=true',timeout=30);tree.raise_for_status()
 repos[repo]={'revision':revision,'files':{x['path']:x for x in tree.json() if x['type']=='file'}}
files=[('dgslibisey/MuSiQue','musique_ans_v1.0_train.jsonl'),('dgslibisey/MuSiQue','musique_ans_v1.0_dev.jsonl'),('voidful/MuSiQue','musique_ans_v1.0_test.jsonl'),('voidful/MuSiQue','dev_test_singlehop_questions_v1.0.json')]
manifest=[]
for repo,name in files:
 item=repos[repo]['files'][name];size=item['size'];expected=item.get('lfs',{}).get('oid')
 url='https://hf-mirror.com/datasets/'+repo+'/resolve/'+repos[repo]['revision']+'/'+name+'?download=true'
 (r/'status').write_text('downloading_'+name+'\n')
 p=out/name;done=0;sha=hashlib.sha256();started=time.time();last=started
 with requests.get(url,stream=True,timeout=(20,60)) as resp:
  resp.raise_for_status()
  with p.open('xb') as f:
   for chunk in resp.iter_content(1024*1024):
    if not chunk:continue
    f.write(chunk);sha.update(chunk);done+=len(chunk)
    if time.time()-last>=10:
     (r/'download_progress.json').write_text(json.dumps({'file':name,'bytes':done,'expected_bytes':size,'seconds':time.time()-started})+'\n');last=time.time()
 assert done==size,(done,size)
 if expected:assert sha.hexdigest()==expected
 manifest.append({'repo':repo,'revision':repos[repo]['revision'],'file':name,'bytes':done,'sha256':sha.hexdigest(),'lfs_sha256':expected,'url':url})
 (r/'download_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
 print('download complete',name,done,sha.hexdigest(),flush=True)
(r/'status').write_text('downloaded\n')
