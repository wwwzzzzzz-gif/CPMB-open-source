import os,sys,json,math
from pathlib import Path
root=Path(__file__).resolve().parent;sys.path.insert(0,str(root/'src'))
os.environ['C2C_PHI_BACKEND']='sdpa';os.environ['C2C_NATIVE_STOPS']='1'
import phi_c2c_compat as compat
import torch
from cpmb.models.c2c_qasper_model import QasperC2CModel
from cpmb.data.c2c_question_kv_cache import C2CQuestionKVCacheReader
from cpmb.data.train_dataset import CPMBTrainDataset
torch.manual_seed(42)
model=QasperC2CModel(sender_model_name_or_path='/root/autodl-tmp/models/Llama-3.1-8B-Instruct',receiver_model_name_or_path='/root/autodl-tmp/models/Phi-3.5-mini-instruct',device='cuda',sender_layer_indices=[12,16,20,24],receiver_layer_indices=[10,18,26],fuser_rank=64,c2c_target_comm_bytes_bf16=16384,cpmb_slots=32,cpmb_latent_dim=256,torch_dtype_name='fp16',max_sender_input_length=16384,max_receiver_input_length=4096,receiver_context_mode='question_only',fuser_type='legacy_low_rank',normalize_kv=True,layer_mapping_strategy='last_aligned')
model.eval();samples=CPMBTrainDataset(root/'data/Qasper/train.jsonl',max_samples=2).samples
with torch.no_grad():
 online=[float(model.forward_answer_ce([sample]).loss) for sample in samples]
 model.sender_cache=C2CQuestionKVCacheReader(root/'cache/pilot_train2');model.sender_cache_split='train'
 cached=[float(model.forward_answer_ce([sample]).loss) for sample in samples]
 error=max(abs(a-b) for a,b in zip(online,cached))
 assert error<=1e-6,('online/cache loss mismatch',online,cached,error)
result={'passed':True,'online_loss':online,'cached_loss':cached,'max_abs_loss_error':error,'no_optimizer_steps':True,'sample_ids':[s.id for s in samples]}
(root/'checks/cache_equivalence.json').write_text(json.dumps(result,indent=2));compat.save_audit('cache_equivalence');print(result)
