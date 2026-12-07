import argparse,json,shutil,statistics,time
from pathlib import Path
from cpmb.data.dataset_loader import load_jsonl_dataset
from cpmb.data.packet_cache import SenderStateCache,build_cached_sender_state
from cpmb.eval.model_wrappers import load_causal_lm
p=argparse.ArgumentParser();p.add_argument('--split',choices=['train','validation']);a=p.parse_args()
r=Path(__file__).resolve().parent
samples=load_jsonl_dataset(r/'data'/(a.split+'.jsonl'))
out=r/'cache'/a.split;out.mkdir(parents=True,exist_ok=True)
loaded=load_causal_lm('/root/autodl-tmp/models/Llama-3.1-8B-Instruct','cuda')
cache=SenderStateCache(out);started=time.time()
for i,s in enumerate(samples,1):
 if not cache.exists(s.id):
  if shutil.disk_usage(r).free<25*1024**3:raise RuntimeError('Storage reserve under 25 GiB; stopping before disk fills')
  record=build_cached_sender_state(loaded_sender_model=loaded,sample=s,sender_layer_indices=[12,16,20,24],max_sender_input_length=16384)
  cache.save(record)
 if i==16 and a.split=='train':
  sizes=[f.stat().st_size for f in out.glob('*.pt')]
  predicted=statistics.mean(sizes)*2300*1.2
  available=shutil.disk_usage(r).free
  (r/'cache_storage_projection.json').write_text(json.dumps({'pilot_count':len(sizes),'mean_bytes':statistics.mean(sizes),'estimated_2300_cache_bytes_with_20pct_margin':predicted,'free_bytes':available,'reserve_bytes':25*1024**3},indent=2)+'\n')
  if predicted>available-25*1024**3:raise RuntimeError('Projected cache exceeds available space minus reserve')
 if i%10==0 or i==len(samples):
  d={'split':a.split,'completed':i,'total':len(samples),'seconds':time.time()-started}
  (r/('cache_progress_'+a.split+'.json')).write_text(json.dumps(d)+'\n')
  if i%100==0:print(d,flush=True)
print('cache complete',a.split,len(samples),flush=True)
