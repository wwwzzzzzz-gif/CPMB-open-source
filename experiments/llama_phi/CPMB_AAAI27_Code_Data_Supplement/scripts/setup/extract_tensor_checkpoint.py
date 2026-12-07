#!/usr/bin/env python3
"""Create a tensor-only review checkpoint from a trusted source checkpoint."""
import argparse, hashlib
from pathlib import Path
import torch

def main():
 p=argparse.ArgumentParser(); p.add_argument('--source',required=True); p.add_argument('--output',required=True); args=p.parse_args()
 src=Path(args.source); out=Path(args.output)
 payload=torch.load(src,map_location='cpu',weights_only=False)
 state=payload.get('c2c_fuser') or payload.get('state_dict')
 if not isinstance(state,dict): raise SystemExit('No supported trainable state dictionary')
 tensors={k:v.detach().contiguous() for k,v in state.items() if isinstance(v,torch.Tensor)}
 torch.save({'format':'tensor_only_v1','state_dict':tensors},out)
 print(len(tensors), hashlib.sha256(src.read_bytes()).hexdigest())
if __name__=='__main__': main()
