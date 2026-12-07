import requests,json,hashlib,time
from pathlib import Path
r=Path(__file__).resolve().parent;out=r/'raw'
repo='dgslibisey/MuSiQue'
revision='refs/convert/parquet'
items={'default/train/0000.parquet':{'size':77016150,'lfs':{'oid':'58c53c74ab358fae723bb5bd143e217fd97d13c883dc0de91b541c0c0191c504'}},'default/validation/0000.parquet':{'size':10965799,'lfs':{'oid':'2d671592a7674a0920d2a595df2e13acd74c8a80997f763ca81484a273f8adfe'}}}
jobs=[('validation.parquet',repo,revision,'default/validation/0000.parquet',items['default/validation/0000.parquet']),('train.parquet',repo,revision,'default/train/0000.parquet',items['default/train/0000.parquet'])]
manifest=[]
for name,repo,rev,path,item in jobs:
 size=item['size'];digest=item['lfs']['oid']
 url='https://hf-mirror.com/datasets/'+repo+'/resolve/'+requests.utils.quote(rev,safe='')+'/'+path+'?download=true'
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
