import torch

def pool(encoder, fused, positions):
    count = fused.shape[1]
    slots = encoder.packet_length
    if count != len(positions) or count == 0:
        raise ValueError("Selected positions must align with fused tokens")
    order = torch.argsort(torch.as_tensor(positions, device=fused.device), stable=True)
    tokens = encoder.low_rank_token_proj(fused.index_select(1, order))
    queries = encoder.low_rank_query_proj(encoder.packet_queries.unsqueeze(0))
    # Balance contiguous segments; when short, reuse the nearest nonempty segment.
    slot_ids = torch.arange(slots, device=tokens.device)
    groups = min(slots, count)
    segment = slot_ids * groups // slots
    starts = (segment * count) // groups
    stops = ((segment + 1) * count) // groups
    positions = torch.arange(count, device=tokens.device)
    mask = (positions[None, :] < starts[:, None]) | (positions[None, :] >= stops[:, None])
    low, _ = encoder.low_rank_packet_pooler(queries, tokens, tokens, attn_mask=mask, need_weights=False)
    return encoder.low_rank_output_proj(low)
