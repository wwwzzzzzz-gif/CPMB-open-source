import re,math,collections
import numpy as np
STOP=set('the a an of in on at to for from by with and or is was were are be been this that it its as which what who where when how did does do whose than into about'.split())
NAMES=['bm25','idf_query_coverage','query_type_coverage','title_query_coverage','title_query_idf','bigram_overlap','capital_query_coverage','numeric_query_coverage','log_body_length','log_title_length','max_query_frequency','anchor_title_in_body','title_in_anchor_body','anchor_title_match_count','query_coverage_squared','title_body_joint']
def words(s):return [x for x in re.findall(r"[A-Za-z0-9]+",s.lower()) if x not in STOP]
def paragraphs(context):
 matches=list(re.finditer(r'(?m)^Passage [0-9]+:\n',context));out=[]
 for i,m in enumerate(matches):
  end=matches[i+1].start() if i+1<len(matches) else len(context);payload=context[m.end():end].strip();title,sep,body=payload.partition('\n');assert sep and body.strip();out.append({'title':title.strip(),'body':body.strip(),'start':m.end(),'end':end})
 assert len(out)>=2,'Unrecognized paragraph format';return out
def matrix(question,ps,idf):
 q=words(question);qs=set(q);qden=max(1,len(qs));qtokens={w:max(0.,idf.get(w,1.)) for w in qs};qweight=max(1e-6,sum(qtokens.values()));bags=[collections.Counter(words(p['body'])) for p in ps];titles=[set(words(p['title'])) for p in ps];lens=[sum(c.values()) for c in bags];avg=max(1,sum(lens)/len(lens));base=[]
 for c,L in zip(bags,lens):base.append(sum(qtokens[w]*c.get(w,0)*2.2/(c.get(w,0)+1.2*(.25+.75*L/avg)) for w in qs))
 anchors=sorted(range(len(ps)),key=lambda i:(-base[i],i))[:4];bigrams=set(zip(q,q[1:]));caps=set(words(' '.join(re.findall(r'\b[A-Z][a-z]+(?: [A-Z][a-z]+)*',question))));nums=set(re.findall(r'[0-9]+',question));out=[]
 for i,(p,c,t) in enumerate(zip(ps,bags,titles)):
  common=qs&c.keys();cov=len(common)/qden;tcov=len(t&qs)/qden;bodywords=words(p['body']);bb=set(zip(bodywords,bodywords[1:]));others=[j for j in anchors if j!=i];atbody=max([len(titles[j]&c.keys())/max(1,len(titles[j])) for j in others] or [0.]);tanchor=max([len(t&bags[j].keys())/max(1,len(t)) for j in others] or [0.]);count=sum(bool(titles[j]) and titles[j]<=c.keys() for j in others)
  out.append([base[i],sum(qtokens[w] for w in common)/qweight,cov,tcov,sum(qtokens[w] for w in t&qs)/qweight,len(bigrams&bb)/max(1,len(bigrams)),len(caps&c.keys())/max(1,len(caps)),len(nums&c.keys())/max(1,len(nums)),math.log1p(lens[i]),math.log1p(len(t)),max([c[w] for w in qs] or [0])/max(1,lens[i]),atbody,tanchor,float(count),cov*cov,cov*tcov])
 x=np.asarray(out,dtype=np.float32);assert x.shape==(len(ps),16) and np.isfinite(x).all();return x
