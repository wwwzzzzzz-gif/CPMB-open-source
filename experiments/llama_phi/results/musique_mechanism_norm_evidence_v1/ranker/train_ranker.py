import json,time,math,collections,hashlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
import pyarrow.parquet as pq
from features import paragraphs,words,matrix,NAMES
r=Path(__file__).resolve().parent;parent=r.parent;old=parent.parent/'musique_length_matched_v1';raw=parent.parent/'musique_task_adaptation_v1/raw';torch.set_num_threads(4);torch.manual_seed(42);np.random.seed(42)
data={s:[json.loads(l) for l in (old/'data'/(s+'.jsonl')).read_text().splitlines()] for s in ['train','validation']};parsed={s:[paragraphs(x['context']) for x in rows] for s,rows in data.items()};df=collections.Counter();N=0
for ps in parsed['train']:
 for p in ps:df.update(set(words(p['title']+' '+p['body'])));N+=1
idf={w:math.log(1+(N-n+.5)/(n+.5)) for w,n in df.items()};(r/'idf.json').write_text(json.dumps(idf)+'\n');arrays={};offsets={};label_counts={}
for split in ['train','validation']:
 official={x['id']:x for x in pq.read_table(raw/(split+'.parquet')).to_pylist()};xx=[];yy=[];off=[0];audit=[]
 for row,ps in zip(data[split],parsed[split]):
  src=official[row['metadata']['source_id']];supports={(p['title'].strip(),p['paragraph_text'].strip()) for p in src['paragraphs'] if p['is_supporting']};labels=[int((p['title'],p['body']) in supports) for p in ps];assert sum(labels)>=len(supports)>0,(row['id'],sum(labels),len(supports));xx.append(matrix(row['question'],ps,idf));yy.extend(labels);off.append(off[-1]+len(ps));audit.append({'id':row['id'],'source_id':src['id'],'paragraphs':len(ps),'positive_occurrences':sum(labels),'distinct_gold_supports':len(supports)})
  if len(audit)%200==0:print('FEATURES',split,len(audit),flush=True)
 X=np.concatenate(xx);y=np.asarray(yy,dtype=np.float32);arrays[split]=(X,y);offsets[split]=off;label_counts[split]={'questions':len(audit),'paragraphs':len(y),'positives':int(y.sum())};np.savez(r/(split+'_features.npz'),X=X,y=y,offsets=np.array(off));(r/(split+'_label_audit.jsonl')).write_text(''.join(json.dumps(x)+'\n' for x in audit))
mu=arrays['train'][0].mean(0);std=arrays['train'][0].std(0).clip(.0001);Xs={s:torch.from_numpy((a[0]-mu)/std) for s,a in arrays.items()};ys={s:torch.from_numpy(a[1]) for s,a in arrays.items()};model=nn.Sequential(nn.Linear(16,32),nn.ReLU(),nn.Linear(32,1));opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.0001);pos=float(ys['train'].sum());pw=min(30.,(len(ys['train'])-pos)/pos);criterion=nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pw));generator=torch.Generator().manual_seed(42);best=(-1.,-1.,-float('inf'));history=[]
def recall(logits,y,off,k):
 vals=[]
 for a,b in zip(off[:-1],off[1:]):
  inds=np.argsort(-logits[a:b],kind='stable')[:k];vals.append(float(y[a:b][inds].sum()/y[a:b].sum()))
 return float(np.mean(vals))
for ep in range(1,21):
 model.train();perm=torch.randperm(len(ys['train']),generator=generator);losses=[]
 for ix in perm.split(1024):opt.zero_grad();pred=model(Xs['train'][ix]).squeeze(-1);loss=criterion(pred,ys['train'][ix]);loss.backward();opt.step();losses.append(float(loss.detach()))
 model.eval()
 with torch.no_grad():v=model(Xs['validation']).squeeze(-1);vl=float(criterion(v,ys['validation']));scores=v.numpy()
 r4=recall(scores,arrays['validation'][1],offsets['validation'],4);r8=recall(scores,arrays['validation'][1],offsets['validation'],8);key=(r4,r8,-vl);entry={'epoch':ep,'train_loss':float(np.mean(losses)),'validation_loss':vl,'validation_support_recall4':r4,'validation_support_recall8':r8};history.append(entry);print('RANKER',entry,flush=True)
 if key>best:
  best=key;torch.save({'state_dict':model.state_dict(),'mean':torch.from_numpy(mu),'std':torch.from_numpy(std),'feature_names':NAMES,'epoch':ep,'validation':entry,'seed':42,'positive_weight':pw},r/'model.pt')
(r/'history.json').write_text(json.dumps(history,indent=2)+'\n');(r/'summary.json').write_text(json.dumps({'label_counts':label_counts,'selected':torch.load(r/'model.pt',map_location='cpu',weights_only=True)['validation'],'selection':'max validation support recall@4, then recall@8, then lower BCE; ties retain earlier epoch','feature_names':NAMES,'inference_features':'question and full context text only; no support labels, decomposition answers or final answers','idf_source':'training paragraphs only','seed':42},indent=2)+'\n');(r/'complete').write_text('ready\n')
