import functools,importlib,json,runpy,sys
from pathlib import Path
import torch
import cpmb.eval.model_wrappers as wrappers

root=Path(__file__).resolve().parent
variant=json.loads((root/"variant.json").read_text())
native_state={}
load_original=wrappers.load_causal_lm
audit={"stop_token_ids":None,"eos_supervised_rows":0,"answer_boundary_checked_rows":0,"examples":[]}
def load_phi(model_name_or_path,device="auto"):
    loaded=load_original(model_name_or_path,device)
    if "Phi-3.5-mini-instruct" in str(model_name_or_path):
        if variant['native_chat']:
            loaded.tokenizer.add_bos_token=False
            native_state['tokenizer']=loaded.tokenizer
        mod=importlib.import_module(type(loaded.model).__module__)
        for layer in loaded.model.model.layers:
            assert type(layer.self_attn).__name__=="Phi3Attention"
            layer.self_attn.__class__=mod.Phi3SdpaAttention
        config=json.loads((Path(model_name_or_path)/"generation_config.json").read_bytes())
        stops=config["eos_token_id"]
        assert isinstance(stops,list) and loaded.tokenizer.eos_token_id in stops
        generation=loaded.model.generate
        @functools.wraps(generation)
        def generate(*args,**kwargs):
            kwargs["eos_token_id"]=stops
            return generation(*args,**kwargs)
        loaded.model.generate=generate
        audit["stop_token_ids"]=stops
        (root/"runtime_settings.json").write_text(json.dumps({"eos_token":loaded.tokenizer.eos_token,"stop_token_ids":stops,"attention_backend":"Phi3SdpaAttention","dtype":str(next(loaded.model.parameters()).dtype)},indent=2)+"\n")
    return loaded
wrappers.load_causal_lm=load_phi
from cpmb.modules.packet_reader import ReceiverPacketReader
register=ReceiverPacketReader._register_hooks
def register_bf16(self,packet_batch,*args,**kwargs):
    if packet_batch.shape[-2:]!=(32,256): raise RuntimeError("Unexpected Qasper packet")
    return register(self,packet_batch.to(torch.bfloat16),*args,**kwargs)
ReceiverPacketReader._register_hooks=register_bf16
build_original=ReceiverPacketReader.build_train_texts
def build_eos(self,questions,answers):
    prompts,texts=build_original(self,questions,answers)
    return prompts,[text+"<|endoftext|>" for text in texts]
ReceiverPacketReader.build_train_texts=build_eos
encode_original=ReceiverPacketReader._encode_batch_texts
def encode_checked(self,tokenizer,texts,length_texts,*args,**kwargs):
    encoded,lengths=encode_original(self,tokenizer,texts,length_texts,*args,**kwargs)
    for i,(full,prompt) in enumerate(zip(texts,length_texts)):
        if full==prompt: continue
        true_length=int(encoded["attention_mask"][i].sum())
        actual=encoded["input_ids"][i,:true_length]
        prompt_ids=tokenizer(prompt,add_special_tokens=True)["input_ids"]
        if actual[:lengths[i]].tolist()!=prompt_ids: raise RuntimeError("Answer boundary mismatch")
        if not lengths[i]<true_length or int(actual[-1])!=tokenizer.eos_token_id: raise RuntimeError("EOS absent from supervised sequence")
        audit["eos_supervised_rows"]+=1
        audit["answer_boundary_checked_rows"]+=1
        if len(audit["examples"])<12:
            audit["examples"].append({"prompt_length":lengths[i],"full_length":true_length,"first_answer_token_id":int(actual[lengths[i]]),"eos_token_id":int(actual[-1])})
    return encoded,lengths
ReceiverPacketReader._encode_batch_texts=encode_checked

import pool_extension
if variant['native_chat']:
    import cpmb.data.input_builders as builders
    import cpmb.modules.packet_reader as reader_module
    def user_content(question,context=None):
        user='Answer the question with a short answer only. Do not explain or repeat the question.\n\nQuestion:\n'+question.strip()
        if context is not None:user+='\n\nContext:\n'+context.strip()
        return user
    def native_receiver_prompt(question):
        return native_state['tokenizer'].apply_chat_template([{'role':'user','content':user_content(question)}],tokenize=False,add_generation_prompt=True)
    def native_teacher_prompt(question,context):
        return native_state['tokenizer'].apply_chat_template([{'role':'user','content':user_content(question,context)}],tokenize=False,add_generation_prompt=True)
    builders.build_cpmb_receiver_prompt=native_receiver_prompt
    reader_module.build_cpmb_receiver_prompt=native_receiver_prompt
    builders.build_cpmb_teacher_prompt=native_teacher_prompt

mode=sys.argv.pop(1)
if mode=="train":
    from cpmb.models.cpmb_model import CPMBModel
    original_init=CPMBModel.__init__
    def initialized_model(self,*args,**kwargs):
        original_init(self,*args,**kwargs)
        self.load_trainable_checkpoint(str(root/"initial_checkpoint.pt"))
        print("[adaptation] initialized interface weights from the completed MuSiQue task adaptation, fresh optimizer and step zero",flush=True)
        (root/"initialization_audit.json").write_text(json.dumps({"checkpoint":str((root/"initial_checkpoint.pt").resolve()),"optimizer_restored":False,"training_step_reset":True},indent=2)+"\n")
    CPMBModel.__init__=initialized_model
try:
    module={"teacher":"cpmb.train.build_teacher_cache","train":"cpmb.train.train_cpmb","eval":"cpmb.eval.eval_cpmb","baseline":"cpmb.eval.eval_baseline"}[mode]
    runpy.run_path(str(root/"train_mu.py"),run_name="__main__") if mode=="train" else runpy.run_module(module,run_name="__main__")
finally:
    (root/f"{mode}.supervision_audit.json").write_text(json.dumps(audit,indent=2)+"\n")

    (root/f'{mode}.pool_audit.json').write_text(json.dumps(pool_extension.audit,indent=2)+'\n')
