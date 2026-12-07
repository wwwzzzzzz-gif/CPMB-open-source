import json,hashlib,dataclasses
from pathlib import Path
import torch
import torch.nn.functional as F
from cpmb.modules.token_selector import FinalV2TokenSelector

def install(root):
 cfg=json.loads((root/'variant.json').read_text());quota=cfg['final_quota']
 if not quota:return
 original=FinalV2TokenSelector._deduplicate_candidates
 def balanced(self,candidate_indices,aggregate_scores,reference_features_by_layer):
  if candidate_indices.numel()<=self.config.t_sel:return original(self,candidate_indices,aggregate_scores,reference_features_by_layer)
  indices=candidate_indices.tolist();scores=aggregate_scores.detach().float().cpu().tolist();windows={}
  for i in indices:windows.setdefault(i//self.config.window_size,[]).append(i)
  for v in windows.values():v.sort(key=lambda i:(-scores[i],i))
  reserve=[]
  for rank in range(quota):
   for w in sorted(windows):
    if rank<len(windows[w]):reserve.append(windows[w][rank])
  reserve=reserve[:self.config.t_sel];kept=list(reserve);seen=set(kept);deferred=[]
  normalized={l:F.normalize(x.float(),dim=-1) for l,x in reference_features_by_layer.items()}
  ordered=sorted(indices,key=lambda i:(-scores[i],i))
  for i in ordered:
   if len(kept)>=self.config.t_sel:break
   if i in seen:continue
   ix=torch.tensor(kept,device=candidate_indices.device,dtype=torch.long)
   similarity=sum(float((x.index_select(0,ix)@x[i]).max()) for x in normalized.values())/len(normalized) if normalized else 0
   if similarity<=self.config.tau_red:kept.append(i);seen.add(i)
   else:deferred.append(i)
  n_before=len(kept)
  for i in deferred:
   if len(kept)>=self.config.t_sel:break
   kept.append(i);seen.add(i)
  assert len(kept)==min(self.config.t_sel,len(indices)) and len(kept)==len(set(kept))
  assert set(kept)<=set(indices)
  dropped=[i for i in ordered if i not in seen]
  return torch.tensor(kept,device=candidate_indices.device,dtype=torch.long),{'dedup_kept_count':len(kept),'dedup_dropped_count':len(dropped),'dedup_kept':kept,'dedup_dropped':dropped,'dedup_kept_preview':kept[:32],'dedup_dropped_preview':dropped[:32],'deferred_count':len(deferred),'filled_from_deferred_count':len(kept)-n_before,'final_window_quota':quota,'coverage_reserved_count':len(reserve),'coverage_priority_over_redundancy':True,'selected_window_count':len(set(i//self.config.window_size for i in kept))}
 FinalV2TokenSelector._deduplicate_candidates=balanced
