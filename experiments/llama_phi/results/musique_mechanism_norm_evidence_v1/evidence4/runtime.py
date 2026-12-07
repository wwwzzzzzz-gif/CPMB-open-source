import functools,importlib,json,runpy,sys
from pathlib import Path
import torch
import cpmb.eval.model_wrappers as wrappers

root=Path(__file__).resolve().parent
load_original=wrappers.load_causal_lm
audit={"stop_token_ids":None,"eos_supervised_rows":0,"answer_boundary_checked_rows":0,"examples":[]}
def load_phi(model_name_or_path,device="auto"):
    loaded=load_original(model_name_or_path,device)
    if 'Llama-3.1-8B-Instruct' in str(model_name_or_path):
        mod=importlib.import_module(type(loaded.model.model.layers[0].self_attn).__module__)
        for layer in loaded.model.model.layers:
            if type(layer.self_attn).__name__=='LlamaAttention':layer.self_attn.__class__=mod.LlamaSdpaAttention
        assert all(type(layer.self_attn).__name__=='LlamaSdpaAttention' for layer in loaded.model.model.layers)
        # Sender only consumes KV. Verify bypassing the unused LM head preserves it.
        check=loaded.tokenizer('Length adaptation KV equivalence diagnostic.',return_tensors='pt')
        check={k:v.to(loaded.device) for k,v in check.items()}
        with torch.no_grad():
            a=loaded.model(**check,use_cache=True,return_dict=True).past_key_values
            b=loaded.model.model(**check,use_cache=True,return_dict=True).past_key_values
        maxerr=max(float((u.float()-v.float()).abs().max()) for aa,bb in zip(a,b) for u,v in zip(aa,bb))
        assert maxerr==0,maxerr
        (root/'sender_backend_audit.json').write_text(json.dumps({'attention':'LlamaSdpaAttention','unused_lm_head_bypassed':True,'kv_equivalence_max_abs_error':maxerr},indent=2)+'\n')
        del a,b,check
        loaded.model.forward=loaded.model.model.forward
    if "Phi-3.5-mini-instruct" in str(model_name_or_path):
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

from cpmb.modules.packet_builder import SenderPacketBuilder
_extract_original=SenderPacketBuilder.extract_sender_state
sender_audit={'calls':0,'truncated':0,'max_prompt_tokens':0}
def extract_checked(self,sample):
    state=_extract_original(self,sample)
    sender_audit['calls']+=1
    sender_audit['truncated']+=int(bool(state.metadata.get('prompt_was_truncated')))
    sender_audit['max_prompt_tokens']=max(sender_audit['max_prompt_tokens'],int(state.metadata.get('sender_input_token_length',0)))
    if sample.id.endswith('__long_v1') and state.metadata.get('prompt_was_truncated'):raise RuntimeError('Long training/validation document unexpectedly truncated')
    return state
SenderPacketBuilder.extract_sender_state=extract_checked


# Cache only immutable encoder inputs from the frozen sender and deterministic selection.
# Trainable packet encoding and receiver computation are always re-executed.
import hashlib,copy
from cpmb.models.cpmb_model import CPMBModel
from cpmb.modules.packet_builder import PacketBuilderBatchOutput
from cpmb.modules.packet_types import CPMBPacketTensor
_build_original=CPMBModel.build_packet_batch
fixed_cache_audit={'online_builds':0,'cached_builds':0,'equivalence_checks':[]}
selection_salt=hashlib.sha256((root/'variant.json').read_bytes()+(root.parent/'ranker/model.pt').read_bytes()+(root/'evidence_selector.py').read_bytes()).hexdigest()
fixed_dir=root/'fixed_encoder_inputs';fixed_dir.mkdir(exist_ok=True)
def _move(x,device):
    if isinstance(x,torch.Tensor):return x.to(device)
    if isinstance(x,dict):return {k:_move(v,device) for k,v in x.items()}
    if isinstance(x,list):return [_move(v,device) for v in x]
    return x
def _freeze(x):
    if isinstance(x,torch.Tensor):
        assert not x.requires_grad,'Encoder input is trainable; unsafe to cache'
        return x.detach().cpu().clone()
    if isinstance(x,dict):return {k:_freeze(v) for k,v in x.items()}
    if isinstance(x,list):return [_freeze(v) for v in x]
    return copy.deepcopy(x)
def build_with_fixed_inputs(self,batch):
    if len(batch.sample_ids)!=1 or not batch.sample_ids[0].endswith('__long_v1'):return _build_original(self,batch)
    sid=batch.sample_ids[0];fp=hashlib.sha256((batch.questions[0]+'\0'+batch.contexts[0]+'\0'+selection_salt).encode()).hexdigest();path=fixed_dir/(sid+'.pt');enc=self.sender_packet_builder.packet_encoder
    assert enc.low_rank_packet_pooler.dropout==0
    if path.exists():
        obj=torch.load(path,map_location='cpu',weights_only=True);assert obj['input_sha256']==fp
        kwargs=_move(obj['encoder_inputs'],next(enc.parameters()).device);encoded=enc(**kwargs);z=encoded.packet.squeeze(0)
        template=obj['packet_template'];packet=CPMBPacketTensor(packet=z,**template)
        fixed_cache_audit['cached_builds']+=1
        return PacketBuilderBatchOutput(packets=[packet],stacked_packet_tensor=z.unsqueeze(0))
    captured={}
    def capture(module,args,kwargs):captured.update(_freeze(kwargs))
    h=enc.register_forward_pre_hook(capture,with_kwargs=True)
    try:result=_build_original(self,batch)
    finally:h.remove()
    original=result.packets[0]
    obj={'sample_id':sid,'input_sha256':fp,'encoder_inputs':captured,'packet_template':{'sample_id':original.sample_id,'sender_layer_indices':original.sender_layer_indices,'packet_length':original.packet_length,'packet_dim':original.packet_dim,'metadata':copy.deepcopy(original.metadata)},'format':'immutable_encoder_inputs_v1_not_full_KV_or_trained_packet'}
    if len(fixed_cache_audit['equivalence_checks'])<8:
        check=enc(**_move(captured,next(enc.parameters()).device)).packet.squeeze(0)
        error=float((check.detach()-original.packet.detach()).abs().max());assert error==0,error
        del check
        fixed_cache_audit['equivalence_checks'].append({'id':sid,'packet_max_abs_error':error,'upstream_inputs_require_grad':False})
    tmp=path.with_suffix('.tmp');torch.save(obj,tmp);tmp.replace(path);fixed_cache_audit['online_builds']+=1
    return result
CPMBModel.build_packet_batch=build_with_fixed_inputs

import norm_extension
if json.loads((root/'variant.json').read_text())['evidence_topk']:
 import evidence_selector
mode=sys.argv.pop(1)
if mode=="train":
    from cpmb.models.cpmb_model import CPMBModel
    original_init=CPMBModel.__init__
    def initialized_model(self,*args,**kwargs):
        original_init(self,*args,**kwargs)
        self.load_trainable_checkpoint(str(root/"initial_checkpoint.pt"))
        print("[adaptation] initialized interface weights from the original MuSiQue adaptation, fresh optimizer and step zero",flush=True)
        (root/"initialization_audit.json").write_text(json.dumps({"checkpoint":str((root/"initial_checkpoint.pt").resolve()),"optimizer_restored":False,"training_step_reset":True},indent=2)+"\n")
    CPMBModel.__init__=initialized_model
try:
    module={"teacher":"cpmb.train.build_teacher_cache","train":"cpmb.train.train_cpmb","eval":"cpmb.eval.eval_cpmb","baseline":"cpmb.eval.eval_baseline","diagnose":"unused"}[mode]
    runpy.run_path(str(root/("train_mu.py" if mode=="train" else "diagnose.py")),run_name="__main__") if mode in ["train","diagnose"] else runpy.run_module(module,run_name="__main__")
finally:
    norm_extension.save_audit(mode)
    (root/f"{mode}.supervision_audit.json").write_text(json.dumps(audit,indent=2)+"\n")

    sender_audit["peak_cuda_allocated_GiB"]=torch.cuda.max_memory_allocated()/1024**3
    (root/f"{mode}.sender_audit.json").write_text(json.dumps(sender_audit,indent=2)+"\n")

    (root/f"{mode}.fixed_encoder_cache_audit.json").write_text(json.dumps(fixed_cache_audit,indent=2)+"\n")
