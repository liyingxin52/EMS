import torch
import math
import torch.nn as nn

def mask_causal_mask(bsz, seq_len, kv_len):
    mask = torch.zeros((seq_len, kv_len))
    mask_cond1 = torch.arange(seq_len)
    mask_cond2 = torch.arange(kv_len)
    mask.masked_fill_(mask_cond1.unsqueeze(-1) + kv_len - seq_len >= mask_cond2, 1)
    return mask.unsqueeze(0).expand(bsz, -1, -1)

def torch_attn_func(q, k, v, is_causal):
    bsz, num_heads, seq_len, hidden_dim = q.shape
    attn_weights = torch.matmul(q, k.transpose(2, 3)) / math.sqrt(q.shape[-1])
    if is_causal:
        causal_mask = mask_causal_mask(bsz, seq_len, seq_len).to(q.device)
        causal_mask = causal_mask.unsqueeze(1).expand(-1, num_heads, -1, -1)
        attn_weights = attn_weights.masked_fill_(causal_mask == 0, float('-inf'))
    attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(q.dtype)
    attn_output = torch.matmul(attn_weights, v)
    return attn_output

def torch_attn_score_func(q, k, v, is_causal=True, score_type='glo-loc', win_size=32):
    bsz, num_heads, seq_len, hidden_dim = q.shape
    attn_weights = torch.matmul(q, k.transpose(2, 3)) / math.sqrt(q.shape[-1])
    if is_causal:
        causal_mask = mask_causal_mask(bsz, seq_len, seq_len).to(q.device)
        causal_mask = causal_mask.unsqueeze(1).expand(-1, num_heads, -1, -1)
        attn_weights = attn_weights.masked_fill_(causal_mask == 0, float('-inf'))
    attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(q.dtype)
    if score_type == 'glo':
        attn_score = torch.sum(attn_weights, 2)  # [b, h, m, n] --> [b, h, n]
    elif score_type == 'loc':
        attn_score = torch.sum(attn_weights[:, :, -32:, :], 2)  # [b, h, m, n] --> [b, h, n]
    else:
        glo_score = torch.sum(attn_weights, 2)
        loc_score = torch.sum(attn_weights[:, :, -win_size:, :], 2)
        glo_score_mean = torch.mean(glo_score, -1, keepdim=True)
        loc_score_mean = torch.mean(loc_score, -1, keepdim=True)
        attn_score = torch.max(loc_score, glo_score / glo_score_mean * loc_score_mean)

    attn_output = torch.matmul(attn_weights, v)
    return attn_output, attn_score

def torch_loc_score_func(q, k, v, is_causal=True, score_type='loc', win_size=32):
    assert score_type == 'loc'
    # 只计算score，不计算attn_output
    q = q[:, :, -win_size:, :]
    bsz, num_heads, seq_len, hidden_dim = q.shape
    kv_len = k.shape[2]
    attn_weights = torch.matmul(q, k.transpose(2, 3)) / math.sqrt(q.shape[-1])
    if is_causal:
        causal_mask = mask_causal_mask(bsz, seq_len, kv_len).to(q.device)
        causal_mask = causal_mask.unsqueeze(1).expand(-1, num_heads, -1, -1)
        attn_weights = attn_weights.masked_fill_(causal_mask == 0, float('-inf'))
    attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(q.dtype)
    attn_score = torch.sum(attn_weights, 2)  # [b, h, m, n] --> [b, h, n]
    return None, attn_score


def torch_decoding(q, k, v, is_causal, score_type='glo-loc', win_size=32):
    attn_weights = torch.matmul(q, k.transpose(2, 3)) / math.sqrt(q.shape[-1])
    attn_weights = attn_weights.to(torch.float32)
    attn_weights = torch.softmax(attn_weights, -1)
    if score_type == 'glo':
        score_ref = torch.sum(attn_weights, 2)  # [b, h, m, n] --> [b, h, n]
    elif score_type == 'loc':
        score_ref = torch.sum(attn_weights[:, :, -32:, :], 2)  # [b, h, m, n] --> [b, h, n]
    else:
        glo_score = torch.sum(attn_weights, 2)
        loc_score = torch.sum(attn_weights[:, :, -win_size:, :], 2)
        glo_score_mean = torch.mean(glo_score, -1, keepdim=True)
        loc_score_mean = torch.mean(loc_score, -1, keepdim=True)
        score_ref = torch.max(loc_score, glo_score / glo_score_mean * loc_score_mean)
    return None, score_ref