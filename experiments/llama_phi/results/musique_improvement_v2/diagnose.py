import inspect,json,math,time,collections,re,statistics,unicodedata
from pathlib import Path
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer
from cpmb.models.cpmb_model import CPMBModel
from cpmb.modules.packet_reader import ReceiverPacketReader
from cpmb.data.train_dataset import CPMBTrainDataset,cpmb_collate_fn
from cpmb.data.input_builders import build_cpmb_receiver_prompt
from cpmb.eval.model_wrappers import generate_text
from cpmb.eval.metrics import score_prediction
r=Path(__file__).resolve().parent;src=r.parent/'musique_task_adaptation_v1'
def save(f,x):(r/f).write_text(json.dumps(x,indent=2)+'\n')
def status(s):(r/'status').write_text(s+'\n')
def norm(x):return re.sub(r'\W+',' ',unicodedata.normalize('NFKC',x).casefold()).strip()
def scores(pred,gold):
 ms=[score_prediction(pred,a) for a in gold.get('answers',[gold['answer']])];return {'f1':max(x.f1 for x in ms),'exact_match':max(x.exact_match for x in ms)}
# Raw F1 is not changed by any output cleanup in this experiment.
allgold=[json.loads(l) for l in (src/'data/test.jsonl').read_text().splitlines()]
offline={}
for name,p in {'adapted':src/'formal/cpmb.jsonl','transfer':src.parent/'musique_qasper_eos_kd_transfer_chat_v1/formal/cpmb.jsonl','no_comm':src/'formal/no_comm.jsonl','full_text':src/'formal/text_comm.jsonl'}.items():
 rows=[json.loads(l) for l in p.read_text().splitlines()];assert len(rows)==200
 ss=[scores(x['prediction'],g) for x,g in zip(rows,allgold)]
 offline[name]={'count':len(rows),'f1':statistics.mean(x['f1'] for x in ss),'zero_f1':sum(x['f1']==0 for x in ss),'mean_output_words':statistics.mean(len(x['prediction'].split()) for x in rows),'multiline_count':sum('\n' in x['prediction'] for x in rows),'first_line_diagnostic_f1':statistics.mean(scores(x['prediction'].splitlines()[0] if x['prediction'].splitlines() else '',g)['f1'] for x,g in zip(rows,allgold)),'refusal_like_count':sum(bool(re.search(r'unanswerable|not (?:mentioned|provided|specified)|cannot (?:answer|determine)|not enough',x['prediction'],re.I)) for x in rows)}
save('output_audit.json',offline);print('OUTPUT',json.dumps(offline),flush=True)
torch.manual_seed(42);torch.set_grad_enabled(False)
cfg=json.loads((src/'formal/checkpoints/experiment_setup.json').read_text())['config']
args={k:v for k,v in cfg.items() if k in inspect.signature(CPMBModel).parameters};args['packet_cache_dir']=cfg['validation_packet_cache_dir']
model=CPMBModel(**args);model.load_trainable_checkpoint(str(src/'formal/checkpoints/checkpoint_best.pt'));model.eval()
ds=CPMBTrainDataset(input_path=cfg['validation_input_path'],packet_cache_dir=cfg['validation_packet_cache_dir'],require_sender_cache=True)
gold=[json.loads(l) for l in (src/'data/validation.jsonl').read_text().splitlines()];assert len(ds)==240
old=[json.loads(l) for l in (src/'formal/validation/validation_step_4800.jsonl').read_text().splitlines()]
def stat(z):
 z=z.detach().float().reshape(-1,z.shape[-1]);cos=F.normalize(z,dim=-1)@F.normalize(z,dim=-1).T;n=len(z)
 return {'relative_slot_std':float((z-z.mean(0)).square().mean().sqrt()/z.square().mean().sqrt().clamp_min(1e-12)),'mean_pairwise_cosine':float((cos.sum()-cos.diag().sum())/(n*(n-1))),'unique_slots':len(torch.unique(z,dim=0))}
pool=model.sender_packet_builder.packet_encoder.low_rank_packet_pooler;capture={}
def pre(m,args,kwargs):capture.update({k:kwargs[k].detach() for k in ['query','key','value']})
h=pool.register_forward_pre_hook(pre,with_kwargs=True);packets=[];stats=[];status('diagnosing_validation_packets')
for i in range(240):
 batch=cpmb_collate_fn([ds[i]]);po=model.build_packet_batch(batch);z=po.stacked_packet_tensor.detach()
 y,w=pool(query=capture['query'],key=capture['key'],value=capture['value'],need_weights=True,average_attn_weights=False)
 w=w.float();stats.append({'id':gold[i]['id'],'packet_fp32':stat(z),'packet_bf16':stat(z.to(torch.bfloat16)),'sender_pool_normalized_entropy':float(-(w*w.clamp_min(1e-12).log()).sum(-1).mean()/math.log(w.shape[-1])),'sender_max_weight':float(w.amax(-1).mean()),'sender_uniform_weight':1/w.shape[-1]})
 packets.append(z.cpu())
h.remove();save('packet_diagnostics.json',stats)
reader_capture={};collect=False
def hook(layer):
 def cb(a,inputs,out):
  if not collect or layer in reader_capture:return
  hidden,z=inputs;dt=a.q_down_proj.weight.dtype
  q=a._split_heads(a.q_up_proj(a.q_down_proj(hidden.to(dt))))[:,:,-1:,:]
  k=a._split_heads(a.kz_up_proj(a.kz_down_proj(z.to(dt))))
  logits=(q@k.transpose(-1,-2))/math.sqrt(a.head_dim);p=logits.float().softmax(-1)
  reader_capture[layer]={'attention_entropy_normalized':float(-(p*p.clamp_min(1e-12).log()).sum(-1).mean()/math.log(z.shape[1])),'attention_max':float(p.amax(-1).mean()),'uniform':1/z.shape[1],'gate':float(out.gate_values[0,-1,0]),'injection_hidden_rms_ratio':float((out.updated_hidden_states[0,-1].float()-hidden[0,-1].float()).square().mean().sqrt()/hidden[0,-1].float().square().mean().sqrt().clamp_min(1e-12))}
 return cb
handles=[a.register_forward_hook(hook(str(k))) for k,a in model.receiver_packet_reader.adapters.items()]
records=[];started=time.time();tok=model.loaded_receiver_model.tokenizer
for i in range(64):
 donor=next(j for j in list(range(i+1,240))+list(range(i)) if norm(gold[j]['answer'])!=norm(gold[i]['answer']))
 z=packets[i].to(model.loaded_receiver_model.device);record={'id':gold[i]['id'],'answers':gold[i]['answers'],'donor_id':gold[donor]['id'],'conditions':{}}
 for cond,zz in [('correct',z),('wrong_other_answer',packets[donor].to(z.device)),('mean_repeated',z.mean(1,keepdim=True).expand_as(z).contiguous()),('no_bus_same_prompt',None),('no_comm_native_chat',None)]:
  collect=cond=='correct';reader_capture={}
  if zz is not None:
   pred,ro=model.receiver_packet_reader.generate_batch(tokenizer=tok,device=model.loaded_receiver_model.device,questions=[gold[i]['question']],packet_batch=zz,max_input_length=4096,max_new_tokens=64);pred=pred[0]
  else:
   prompt=build_cpmb_receiver_prompt(gold[i]['question']) if cond=='no_bus_same_prompt' else tok.apply_chat_template([{'role':'user','content':gold[i]['question']+'\nAnswer with a short phrase only. Do not explain.'}],tokenize=False,add_generation_prompt=True)
   pred=generate_text(model.loaded_receiver_model,prompt,4096,64)
  collect=False;entry={'prediction':pred,**scores(pred,gold[i])}
  if cond=='correct':
   assert pred==old[i]['prediction'],('reproduction mismatch',i,pred,old[i]['prediction']);entry['reader']=reader_capture
  record['conditions'][cond]=entry
 records.append(record)
 with (r/'validation_interventions.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
 if (i+1)%8==0:status('validation_interventions_%d_of_64'%(i+1));print('audit',i+1,'seconds',time.time()-started,flush=True)
summary={'count':64,'packet_count':240,'conditions':{c:{'f1':statistics.mean(x['conditions'][c]['f1'] for x in records),'exact_match':statistics.mean(x['conditions'][c]['exact_match'] for x in records),'same_output_as_correct':sum(x['conditions'][c]['prediction']==x['conditions']['correct']['prediction'] for x in records)} for c in records[0]['conditions']},'mean_sender_entropy':statistics.mean(x['sender_pool_normalized_entropy'] for x in stats),'mean_packet_relative_slot_std':statistics.mean(x['packet_fp32']['relative_slot_std'] for x in stats),'scope':'diagnostic validation subset; not final test selection result'}
save('diagnostic_summary.json',summary);status('diagnosis_completed');print(json.dumps(summary,indent=2),flush=True)
