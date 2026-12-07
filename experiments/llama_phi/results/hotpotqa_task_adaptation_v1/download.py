import requests,hashlib,json,time
from pathlib import Path
r=Path('/root/autodl-tmp/CPMB_phi/results/hotpotqa_task_adaptation_v1');raw=r/'raw'
raw.mkdir(parents=True,exist_ok=True)
files=[('train-00000-of-00002.parquet',165624177,'76d3bb3048a7cc73c1958107c0c5872a00d7e7d00c105b81e92f6769e7822e68'),('train-00001-of-00002.parquet',166162479,'713661628434fbb19fff7392e2e321e4ed107e3c7c7784d0690946e5f722763f')]
manifest=[]
for name,size,digest in files:
 p=raw/name
 url='https://hf-mirror.com/datasets/hotpotqa/hotpot_qa/resolve/main/distractor/'+name+'?download=true'
 (r/'status').write_text('downloading_'+name+'\n')
 with requests.get(url,stream=True,timeout=(20,60)) as resp:
  resp.raise_for_status()
  h=hashlib.sha256();done=0;last=time.time()
  with p.open('xb') as f:
   for chunk in resp.iter_content(1024*1024):
    if not chunk:continue
    f.write(chunk);h.update(chunk);done+=len(chunk)
    if time.time()-last>=15:
     (r/'download_progress.json').write_text(json.dumps({'file':name,'bytes':done,'expected_bytes':size})+'\n');last=time.time()
 assert done==size and h.hexdigest()==digest,(done,h.hexdigest())
 manifest.append({'url':url,'file':str(p),'bytes':done,'sha256':h.hexdigest(),'matches_hf_lfs_sha256':True})
 (r/'download_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
 print('downloaded',name,done,flush=True)
(r/'status').write_text('downloaded\n')
