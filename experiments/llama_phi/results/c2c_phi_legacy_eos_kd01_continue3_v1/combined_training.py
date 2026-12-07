import os,json
from pathlib import Path
import torch
import torch.nn.functional as F
from cpmb.models.c2c_qasper_model import QasperC2CModel
from cpmb.utils.prompt_budgeting import fit_prompt_with_variable_text_to_budget
ROOT=Path(__file__).resolve().parent
original_init=QasperC2CModel.__init__
def initialize(self,*args,**kw):
 original_init(self,*args,**kw)
 if os.environ.get('C2C_CONTINUE_TRAIN')=='1':
  self.load_trainable_checkpoint('/root/autodl-tmp/CPMB_phi/results/c2c_llama_phi_qasper_rank26_1epoch_transfer_v1/checkpoint/checkpoint_final.pt')
  print('Loaded existing rank26 interface; optimizer will be new',flush=True)
QasperC2CModel.__init__=initialize
original_forward=QasperC2CModel.forward_answer_ce

def teacher_logits(self,sample,targets):
 assert len(targets)>0 and int(targets[-1])==self.loaded_receiver_model.tokenizer.eos_token_id
 tokenizer=self.loaded_receiver_model.tokenizer
 def render(context):
  user='Answer the question with a short answer only. Do not explain or repeat the question.'+chr(10)*2+'Question:'+chr(10)+sample.question.strip()+chr(10)*2+'Context:'+chr(10)+context.strip()
  return tokenizer.apply_chat_template([{'role':'user','content':user}],tokenize=False,add_generation_prompt=True)
 fit=fit_prompt_with_variable_text_to_budget(build_prompt=render,variable_text=sample.context,tokenizer=tokenizer,max_input_length=32768-len(targets)-2,variable_name='context')
 prefix=tokenizer(fit.prompt,add_special_tokens=False,return_tensors='pt')['input_ids'].to(targets.device);inputs=torch.cat([prefix,targets.view(1,-1)],dim=1);n=prefix.shape[1]
 with torch.no_grad():
  output=self.loaded_receiver_model.model(input_ids=inputs,attention_mask=torch.ones_like(inputs),use_cache=False,return_dict=True)
  logits=output.logits[0,n-1:n-1+len(targets)].float().detach().clone()
 assert logits.shape[0]==len(targets) and torch.isfinite(logits).all()
 return logits
