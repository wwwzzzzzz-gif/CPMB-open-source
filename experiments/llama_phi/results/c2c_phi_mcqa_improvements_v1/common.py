import os,sys,json,random
from pathlib import Path
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'src'));os.environ['C2C_PHI_BACKEND']='eager';os.environ['C2C_NATIVE_STOPS']='0'
import phi_c2c_compat
import torch
from cpmb.models.c2c_factprefix_model import C2CFactPrefixModel

def make_model(ds):
 cfg=json.loads((R/'jobs'/ds/'baseline/config.json').read_text());random.seed(42);torch.manual_seed(42);torch.cuda.manual_seed_all(42)
 model=C2CFactPrefixModel(sender_model_name_or_path=cfg['models']['sender'],receiver_model_name_or_path=cfg['models']['receiver'],device='cuda',sender_layer_indices=cfg['sender_layers'],receiver_layer_indices=cfg['receiver_layers'],fuser_rank=64,max_seq_len=cfg['max_sender_input_length'],c2c_target_comm_bytes_bf16=32768,cpmb_slots=64,cpmb_latent_dim=256,sender_sees_receiver_text=True,torch_dtype_name='fp16',normalize_kv=False);return model,cfg
