import re
from collections import Counter
import torch
from cpmb.data.input_builders import build_cpmb_sender_prompt

def terms(text):
    return set(re.findall(r"[a-z]+(?:-\d+)?|\d+",text.casefold()))

def pool(encoder,fused,tokenizer,question,document,metadata):
    lines=document.splitlines()
    candidates=[(i,line) for i,line in enumerate(lines) if re.search(r"\bR-\d+\b",line)]
    assert len(candidates)==8
    vocab=[terms(line) for _,line in candidates]
    freq=Counter(t for v in vocab for t in v)
    query=terms(question)
    ranking=sorted(range(len(candidates)),key=lambda j:(-sum(1/freq[t] for t in query&vocab[j]),j))
    best,wrong=ranking[:2]
    # Identify the selected positions overlapping a retrieved record in the actual sender prompt.
    prompt=build_cpmb_sender_prompt(question,document)
    assert prompt.endswith(document)
    offsets=tokenizer(prompt,add_special_tokens=False,return_offsets_mapping=True).offset_mapping
    prefix=len(offsets)-metadata["context_token_length"]
    positions=metadata["selected_token_positions"]
    assert len(positions)==fused.shape[1]
    context_offset=len(prompt)-len(document)
    def mask(record):
        line_index,line=candidates[record]
        start=context_offset+sum(len(s)+1 for s in lines[:line_index])
        end=start+len(line)
        allowed=[offsets[p+prefix][0]<end and offsets[p+prefix][1]>start for p in positions]
        assert any(allowed)
        result=torch.zeros((encoder.packet_length,len(positions)),dtype=torch.bool,device=fused.device)
        result[:encoder.packet_length//2]=~torch.tensor(allowed,dtype=torch.bool,device=fused.device)
        return result
    q=encoder.low_rank_query_proj(encoder.packet_queries.unsqueeze(0))
    kv=encoder.low_rank_token_proj(fused)
    def encode(record):
        low,_=encoder.low_rank_packet_pooler(q,kv,kv,attn_mask=mask(record),need_weights=False)
        return encoder.low_rank_output_proj(low)
    target=re.search(r"\bR-\d+\b",question).group()
    return encode(best),encode(wrong),target in candidates[best][1]
