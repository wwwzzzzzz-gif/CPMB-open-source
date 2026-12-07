import os
from pathlib import Path
from functools import lru_cache
R=Path(__file__).resolve().parent
@lru_cache(maxsize=1)
def tokenizer():
 from transformers import AutoTokenizer
 return AutoTokenizer.from_pretrained('/root/autodl-tmp/models/Phi-3.5-mini-instruct',trust_remote_code=True)
def build_legacy_receiver_prompt(question):
 mode=os.environ['C2C_LEGACY_DATASET'].lower()
 if mode in ['2wiki','qasper']:
  namespace={'use_arc_challenge_prompt_style':lambda:False};exec(compile((R/'legacy_question_function.txt').read_text(),'<frozen_old_question_prompt>','exec'),namespace);return namespace['build_cpmb_receiver_prompt'](question)
 assert mode in ['hotpotqa','musique']
 namespace={'baseline_kind':'no_comm','question':question,'tokenizer':tokenizer()};exec(compile((R/'legacy_chat_function.txt').read_text(),'<frozen_old_chat_prompt>','exec'),namespace);return namespace['render']('')
