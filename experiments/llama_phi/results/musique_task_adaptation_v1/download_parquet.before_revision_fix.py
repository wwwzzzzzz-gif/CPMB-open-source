import requests,json,hashlib,time
from pathlib import Path
r=Path(__file__).resolve().parent;out=r/'raw'
repo='dgslibisey/MuSiQue'
info=requests.get('https://hf-mirror.com/api/datasets/'+repo+'/revision/refs%2Fconvert%2Fparquet',timeout=30);info.raise_for_status();revision=info.json()['sha']
tree=requests.get('https://hf-mirror.com/api/datasets/'+repo+'/tree/'+revision+'?recursive=true',timeout=30);tree.raise_for_status();items={x['path']:x for x in tree.json() if x['type']=='file'}
jobs=[('validation.parquet',repo,revision,'default/validation/0000.parquet',items['default/validation/0000.parquet']),('train.parquet',repo,revision,'default/train/0000.parquet',items['default/train/0000.parquet'])]
manifest=[]
for name,repo,rev,path,item in jobs:
 size=item['size'];digest=item['lfs']['oid']
 url='https://hf-mirror.com/datasets/'+repo+'/resolve/'+rev+'/'+path+'?download=true'
 (r/'status').write_text('downloading_'+name+'\n')
 started=time.time();last=started;done=0;sha=hashlib.sha256()
 with requests.get(url,stream=True,timeout=(20,60)) as resp:
  resp.raise_for_status()
  with (out/name).open('xb') as f:
   for chunk in resp.iter_content(1024*1024):
    if not chunk:continue
    f.write(chunk);sha.update(chunk);done+=len(chunk)
    if time.time()-last>=10:
     (r/'download_progress.json').write_text(json.dumps({'file':name,'bytes':done,'expected_bytes':size,'seconds':time.time()-started})+'\n');last=time.time()
 assert done==size and sha.hexdigest()==digest
 manifest.append({'file':name,'source_repository':repo,'revision':rev,'path':path,'sha256':sha.hexdigest(),'bytes':done,'url':url})
 (r/'parquet_download_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
 print('downloaded',name,done,flush=True)
(r/'parquet_ready').write_text('ready\n');(r/'status').write_text('downloaded_parquet\n')
