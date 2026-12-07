import sys,json,time
from pathlib import Path
from common import R,make_model,torch
from cpmb.data.train_dataset import CPMBTrainDataset
from cpmb.models.c2c_factprefix_model import build_c2c_receiver_prompt
from cpmb.data.input_builders import build_openbookqa_text_comm_prompt
from cpmb.eval.mcqa_scoring import compute_causal_lm_option_logprobs

def main(ds):
 model,cfg=make_model(ds);model.eval();folder=R/'teacher'/ds;folder.mkdir(parents=True,exist_ok=False);reports={}
 for split in ['train','validation']:
  samples=CPMBTrainDataset(R/'data'/ds/(split+'.jsonl')).samples;teacher_correct=base_correct=gain=harm=0
  with (folder/(split+'.jsonl')).open('x') as out,torch.no_grad():
   for i,s in enumerate(samples):
    labels=[c['label'] for c in s.choices];values=[]
    for prompt in [build_c2c_receiver_prompt(s),build_openbookqa_text_comm_prompt(s)]:
     score=compute_causal_lm_option_logprobs(model=model.loaded_receiver_model.model,tokenizer=model.loaded_receiver_model.tokenizer,device=model.loaded_receiver_model.device,prompts=[prompt],max_input_length=cfg['max_sender_input_length'],option_labels=labels);assert torch.isfinite(score).all();values.append(score[0].float().cpu().tolist())
    base,teacher=values;bp=labels[max(range(len(labels)),key=base.__getitem__)];tp=labels[max(range(len(labels)),key=teacher.__getitem__)];bc=bp==s.answer;tc=tp==s.answer;base_correct+=bc;teacher_correct+=tc;gain+=tc and not bc;harm+=bc and not tc
    out.write(json.dumps({'id':s.id,'labels':labels,'teacher_scores':teacher,'no_comm_scores':base,'gold':s.answer,'teacher_prediction':tp,'no_comm_prediction':bp})+chr(10));out.flush()
    if (i+1)%100==0:print(ds,split,i+1,'/',len(samples),flush=True)
  reports[split]={'n':len(samples),'teacher_correct':teacher_correct,'no_comm_correct':base_correct,'teacher_gain_count':gain,'teacher_harm_count':harm}
 (folder/'summary.json').write_text(json.dumps(reports,indent=2))
if __name__=='__main__':main(sys.argv[1])
