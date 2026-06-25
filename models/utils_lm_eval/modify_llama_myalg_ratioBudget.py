import os
import pdb
import copy
import math
import numpy as np 
from dataclasses import dataclass
from typing import Optional, Tuple, Union

import torch
from torch import nn
import torch.utils.checkpoint
import torch.nn.functional as F
from torch.cuda.amp import autocast
from torch.nn import BCEWithLogitsLoss, CrossEntropyLoss, MSELoss


from transformers.models.llama.configuration_llama import LlamaConfig
from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding, LlamaAttention, apply_rotary_pos_emb, rotate_half

# modify_llama.py --> modify_llama_h2o_ratioBudget.py

__all__ = ['convert_kvcache_llama_myalg', 'LlamaAttention_myalg']


def local_heavy_hitter_mask(attn_weights, heavy_budget):

    # attn_weights (BS, head, query, keys)
    dtype_attn_weights = attn_weights.dtype
    seq_length = attn_weights.shape[-1]
    padding_length = 0

    offset = torch.finfo(attn_weights.dtype).min
    tmp_attn = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(dtype_attn_weights)

    accumulated_attention_score = torch.sum(tmp_attn[:,:,padding_length:heavy_budget+padding_length,:], dim=-2) #(head, keys)
    accumulated_attention_score[:,:,heavy_budget+padding_length:] = 0
    accumulated_attention_score[:,:,:padding_length] = 0

    mask_bottom = torch.zeros_like(attn_weights, dtype=torch.bool)
    mask_bottom[:,:, padding_length:heavy_budget+padding_length, padding_length:heavy_budget+padding_length] = True

    for token_index in range(heavy_budget+padding_length, seq_length): # 这是想模拟一个一个token生成时地选择top-k吗？

        tmp_attn_index = nn.functional.softmax(attn_weights[:,:,token_index,:], dim=-1, dtype=torch.float32).to(dtype_attn_weights)
        _, tmp_topk_index = accumulated_attention_score.topk(k=heavy_budget-1, dim=-1)
        zeros_index = torch.zeros_like(tmp_attn_index, dtype=torch.bool)
        mask_bottom_index = zeros_index.scatter(-1, tmp_topk_index, True) #(head, keys)
        mask_bottom_index[:,:, token_index] = True

        mask_bottom[:,:,token_index,:] = mask_bottom_index
        accumulated_attention_score += tmp_attn_index
        accumulated_attention_score = accumulated_attention_score * mask_bottom_index
        # 更新acc_attention_score，即evicted token不会在下一行不会被再次选中

    return mask_bottom

def apply_rotary_pos_emb_single(x, cos, sin, position_ids):
    # .squeeze() 函数用于移除张量中所有大小为1的维度。
    # 比如 .squeeze(1)，它只会移除指定索引位置（在这个例子中是第二个维度，索引从0开始）的大小为1的维度。
    # .squeeze(1).squeeze(0) 这个操作序列首先移除第二个维度（如果它的大小为1），然后移除第一个维度（如果它的大小也为1）

    # The first two dimensions of cos and sin are always 1, so we can `squeeze` them.
    cos = cos.squeeze(1).squeeze(0)  # [seq_len, dim]
    sin = sin.squeeze(1).squeeze(0)  # [seq_len, dim]
    cos = cos[position_ids].unsqueeze(1)  # [bs, 1, seq_len, dim]
    sin = sin[position_ids].unsqueeze(1)  # [bs, 1, seq_len, dim]
    x_embed = (x * cos) + (rotate_half(x) * sin)
    return x_embed

def myalg_lm_eval_compress(query_states, key_states, value_states, heavy_budget, recent_budget, expand_budget, rotary_emb):
    bsz, num_heads, seq_len, head_dim = query_states.shape
    padding_len = 0
    device = query_states.device
    dtype = query_states.dtype

    attn_output = torch.zeros((bsz, num_heads, seq_len, head_dim), dtype=dtype, device=device)

    # 前面cache_budget的attn_weight和attn_output
    cur_query_states = query_states[:, :, :heavy_budget+recent_budget, :]
    cur_key_states = key_states[:, :, :heavy_budget+recent_budget, :]
    cur_value_states = value_states[:, :, :heavy_budget+recent_budget, :]
    # qk位置编码
    cos, sin = rotary_emb(value_states, seq_len=heavy_budget+recent_budget)
    cur_query_states, cur_key_states = apply_rotary_pos_emb(cur_query_states, cur_key_states, cos, sin,
                                                torch.arange(heavy_budget+recent_budget, device=device).unsqueeze(0))
    # 计算
    offset = torch.finfo(query_states.dtype).min
    cur_attn_weights = torch.matmul(cur_query_states, cur_key_states.transpose(2, 3)) / math.sqrt(head_dim)
    cur_attn_mask = torch.tril(torch.ones_like(cur_attn_weights, dtype=torch.bool))
    cur_attn_weights[~cur_attn_mask] = offset
    cur_attn_weights = nn.functional.softmax(cur_attn_weights, dim=-1, dtype=torch.float32).to(dtype)
    attn_output[:, :, :heavy_budget+recent_budget, :] = torch.matmul(cur_attn_weights, cur_value_states)

    # 准备heavy_score, key_norm, pos_lut
    cur_attn_weights[~cur_attn_mask] = 0
    heavy_score = torch.sum(cur_attn_weights, dim=2)
    merge_key_norm = torch.norm(cur_key_states[:,:,:heavy_budget,:], dim=-1, keepdim=True)
    cur_key_states[:,:,:heavy_budget,:] /= merge_key_norm
    merge_pos_lut = torch.arange(0, heavy_budget).view(1, 1, -1).repeat(bsz, num_heads, 1).to(device=device).long()

    # 开始压缩
    for i in range(heavy_budget + recent_budget + padding_len, seq_len):
        # 先压缩 or 先计算 (按照H2O的实现，是先计算，这里保持一致)
        cur_query_states = query_states[:, :, i:i+1, :]
        cur_key_states = torch.cat((cur_key_states, key_states[:, :, i:i+1, :]), dim=-2)
        cur_value_states = torch.cat((cur_value_states, value_states[:, :, i:i+1, :]), dim=-2)

        # kv展开，仅展开heavy部分
        cur_key_exp = torch.cat((
            merge_key_norm * torch.gather(cur_key_states[:,:,:-recent_budget-1,:], 2, merge_pos_lut.unsqueeze(-1).repeat(1,1,1,head_dim)),
            cur_key_states[:,:,-recent_budget-1:,:]
        ), dim=-2)
        cur_value_exp = torch.cat((
            torch.gather(cur_value_states[:,:,:-recent_budget-1,:], 2, merge_pos_lut.unsqueeze(-1).repeat(1,1,1,head_dim)),
            cur_value_states[:,:,-recent_budget-1:,:]
        ), dim=-2)
        # 位置编码
        kv_exp_len = cur_key_exp.shape[2]
        cos, sin = rotary_emb(value_states, seq_len=kv_exp_len)
        cur_query_states_pe = apply_rotary_pos_emb_single(cur_query_states, cos, sin,
                                torch.arange(kv_exp_len-1, kv_exp_len, device=device).unsqueeze(0))
        cur_key_exp_pe = apply_rotary_pos_emb_single(cur_key_exp, cos, sin,
                                torch.arange(kv_exp_len, device=device).unsqueeze(0)) # 这里加了位置信息，干扰了后面的合并计算
        # 计算
        cur_attn_weights = torch.matmul(cur_query_states_pe, cur_key_exp_pe.transpose(2, 3)) / math.sqrt(head_dim)
        cur_attn_weights = nn.functional.softmax(cur_attn_weights, dim=-1, dtype=torch.float32).to(dtype)
        attn_output[:, :, i, :] = torch.matmul(cur_attn_weights, cur_value_exp).squeeze(2)

        #################################################

        # 压缩
        cur_attn_weights = cur_attn_weights.squeeze(dim=-2)
        cur_attn_weights[:, :, :-1] += heavy_score
        heavy_score = cur_attn_weights
        # heavy kv
        new_key_norm = torch.norm(cur_key_states[:, :, -recent_budget-1, :], dim=-1, keepdim=True)
        cur_key_states[:, :, -recent_budget-1, :] /= new_key_norm
        heavy_key_states = cur_key_states[:, :, :-recent_budget, :]
        heavy_value_states = cur_value_states[:, :, :-recent_budget, :]
        # pos_lut, key_norm
        merge_key_norm = torch.cat((merge_key_norm, new_key_norm.unsqueeze(2)), dim=2)
        merge_pos_lut = torch.cat((merge_pos_lut, heavy_budget * torch.ones((bsz, num_heads, 1), dtype=torch.long, device=device)), dim=2)
        # kv_score (todo: 全局式改增量式)
        kv_score = torch.zeros((bsz, num_heads, heavy_budget + 1), device=device, dtype=dtype)
        kv_score.scatter_add_(dim=2, index=merge_pos_lut.long(), src=heavy_score[:, :, :-recent_budget])
        # idx_tomerge
        idx_tomerge = torch.argmin(kv_score, dim=-1, keepdim=True)
        keys_tomerge = torch.gather(heavy_key_states, 2, idx_tomerge.unsqueeze(-1).repeat(1,1,1,head_dim).long())
        # key_similarity
        key_similarity = (keys_tomerge @ heavy_key_states.transpose(2, 3))
        key_similarity.scatter_(dim=-1, index=idx_tomerge.unsqueeze(2),
                                src=torch.full(idx_tomerge.unsqueeze(2).shape, offset, dtype=dtype, device=device))
        # idx_merged
        idx_merged = torch.argmax(key_similarity, dim=-1)
        # exchange
        idx_merged_ori = idx_merged
        idx_tomerge_ori = idx_tomerge
        idx_merged = torch.min(idx_merged_ori, idx_tomerge_ori).long()
        idx_tomerge = torch.max(idx_merged_ori, idx_tomerge_ori).long()
        # pos_lut
        mask = (merge_pos_lut == idx_tomerge)
        merge_pos_lut = torch.where(mask, idx_merged, merge_pos_lut)
        mask = (idx_tomerge == heavy_budget * torch.ones((bsz, num_heads, 1), device=device, dtype=dtype))
        merge_pos_lut[:, :, -1:] = torch.where(mask, idx_merged, idx_tomerge)
        # merge k,v (todo: 全局式改增量式，要不然每次计算均值开销太大) --- KV level Merge
        merge_mask = (merge_pos_lut.unsqueeze(-1) == idx_merged.unsqueeze(2)).to(dtype=dtype).unsqueeze(-1)
        heavy_key_states.scatter_(dim=2, index=idx_merged.unsqueeze(-1).repeat(1,1,1,head_dim),
                                  src=(torch.sum(merge_mask * (cur_key_exp[:,:,:-recent_budget,:] / merge_key_norm).unsqueeze(-2), dim=2)
                                       / torch.sum(merge_mask, dim=2)))
        heavy_value_states.scatter_(dim=2, index=idx_merged.unsqueeze(-1).repeat(1,1,1,head_dim),
                                    src=(torch.sum(merge_mask * merge_key_norm.unsqueeze(-2) * cur_value_exp[:,:,:-recent_budget,:].unsqueeze(-2), dim=2)
                                       / torch.sum(merge_mask * merge_key_norm.unsqueeze(-2), dim=2)))
        assert not torch.any(torch.isinf(heavy_key_states))
        assert not torch.any(torch.isinf(heavy_value_states))
        assert not torch.any(torch.norm(heavy_key_states, dim=-1) > 1.5)
        heavy_key_states.scatter_(dim=2, index=idx_tomerge.unsqueeze(-1).repeat(1, 1, 1, head_dim), src=heavy_key_states[:,:,-1:,:])
        heavy_value_states.scatter_(dim=2, index=idx_tomerge.unsqueeze(-1).repeat(1, 1, 1, head_dim), src=heavy_value_states[:,:,-1:,:])
        heavy_key_states = heavy_key_states[:, :, :-1, :]
        heavy_value_states = heavy_value_states[:, :, :-1, :]
        # evict pos_lut & heavy score --- Sequence level Prune
        if heavy_score.shape[2] > heavy_budget + recent_budget + expand_budget:
            idx_toevict = torch.argmin(heavy_score[:, :, :-recent_budget], dim=-1, keepdim=True)
            mask = torch.ones_like(merge_pos_lut, dtype=torch.bool, device=device)
            mask.scatter_(dim=2, index=idx_toevict, src=torch.zeros_like(idx_toevict, dtype=torch.bool, device=device))
            merge_pos_lut = merge_pos_lut[mask].view(bsz, num_heads, -1)
            merge_key_norm = merge_key_norm[mask.unsqueeze(-1)].view(bsz, num_heads, -1, 1)
            heavy_score = torch.cat((heavy_score[:, :, :-recent_budget][mask].view(bsz, num_heads, -1),
                                     heavy_score[:, :, -recent_budget:]), dim=-1)

        ##################################################
        if not torch.any(torch.isnan(query_states)):
            assert not torch.any(torch.isnan(cur_key_exp))
            assert not torch.any(torch.isnan(cur_value_exp))
            assert not torch.any(torch.isnan(cur_attn_weights)) # 25/32 heads
            assert not torch.any(torch.isnan(attn_output))

        # 完成压缩，和recent合并复原
        cur_key_states = torch.cat((heavy_key_states, cur_key_states[:,:,-recent_budget:,:]), dim=-2)
        cur_value_states = torch.cat((heavy_value_states, cur_value_states[:,:,-recent_budget:,:]), dim=-2)


    return attn_output

def myalg_prefilling_compression(attn_weights, past_key_value, heavy_budget, recent_budget, expand_budget):
    print(f'{heavy_budget} + {recent_budget} + {expand_budget} -- {attn_weights.shape[-1]}')

    bsz, num_heads, kv_len, head_dim= past_key_value[0].shape
    cache_size = heavy_budget + recent_budget
    keys, values = past_key_value # [bsz, num_heads, kv_len, head_dim]

    # 得到heavy score
    attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(attn_weights.dtype) # [0,1]
    heavy_score = torch.sum(attn_weights, dim=-2) # [bsz, num_heads, kv_len]

    # 得到heavy_tokens (这里还不是merge的目标!!)
    _, idx_heavy = torch.topk(heavy_score[:, :, :-recent_budget], k=heavy_budget, dim=-1)  # [bsz, num_heads, heavy_budget]
    idx_heavy, _ = torch.sort(idx_heavy, dim=-1)
    idx_heavy = idx_heavy.unsqueeze(-1).repeat(1, 1, 1, head_dim).long()
    mask_heavy = torch.zeros_like(keys[:, :, :-recent_budget, :], dtype=torch.bool)
    mask_heavy.scatter_(dim=-2, index=idx_heavy, src=torch.ones_like(idx_heavy, dtype=torch.bool))

    offset = torch.finfo(attn_weights.dtype).min
    tmp_heavy_score = torch.where(mask_heavy[:, :, :, 0],
                                  torch.full_like(heavy_score[:, :, :-recent_budget], offset),
                                  heavy_score[:, :, :-recent_budget])
    _, idx_tomerge = torch.topk(tmp_heavy_score, k=expand_budget, dim=-1)  # [bsz, num_heads, expand_budget]
    idx_tomerge = idx_tomerge.unsqueeze(-1).repeat(1, 1, 1, head_dim).long()
    mask_tomerge = torch.zeros_like(keys[:, :, :-recent_budget, :], dtype=torch.bool)
    mask_tomerge.scatter_(dim=-2, index=idx_tomerge, src=torch.ones_like(idx_tomerge, dtype=torch.bool))

    # 最后仅保留heavy+expand+recent，其他被prune掉(暂时设置为0模拟)
    mask_keep = mask_heavy | mask_tomerge
    keys[:, :, :-recent_budget, :] = mask_keep * keys[:, :, :-recent_budget, :]
    values[:, :, :-recent_budget, :] = mask_keep * values[:, :, :-recent_budget, :]
    epsilon = 1e-9
    k_norm = torch.norm(keys, dim=-1, keepdim=True) + epsilon  # [bsz, num_heads, kv_len, 1]
    v_norm = torch.norm(values, dim=-1, keepdim=True) + epsilon
    normed_keys = keys / k_norm
    normed_values = values / v_norm
    normed_keys[:, :, :-recent_budget, :] = torch.where(mask_keep, normed_keys[:, :, :-recent_budget, :], torch.zeros_like(normed_keys[:, :, :-recent_budget, :]))
    normed_values[:, :, :-recent_budget, :] = torch.where(mask_keep, normed_values[:, :, :-recent_budget, :], torch.zeros_like(normed_values[:, :, :-recent_budget, :]))


    # 计算余弦相似性
    normed_keys_tomerge = normed_keys[:, :, :-recent_budget, :][mask_tomerge].view(bsz, num_heads, -1, head_dim) # expand_budget
    key_similarity = normed_keys_tomerge @ normed_keys[:, :, :-recent_budget, :].transpose(2, 3) # [bsz, num_heads, expand_budget, :-recent_size]
    # 给key_similarity应用一个mask，仅取heavy部分
    key_similarity = torch.where(mask_heavy[..., 0].unsqueeze(-2).repeat(1,1,expand_budget,1), key_similarity, torch.full_like(key_similarity, offset))

    # 得到tomerge_tokens的merge目标, 即merged_tokens
    idx_merged = torch.argmax(key_similarity, dim=-1).unsqueeze(-1).repeat(1, 1, 1, head_dim).long() # [bsz, num_heads, expand_budget, head_dim]
    # 这里不对，idx_merged是0-heavy_size-1范围。实际上应该用0-(-recent)范围
    ## idx_merged是会有重复的，不能用mask_merged
    mask_merged = torch.zeros_like(keys[:, :, :-recent_budget, :], dtype=torch.bool)
    mask_merged.scatter_(dim=-2, index=idx_merged, src=torch.ones_like(idx_merged, dtype=torch.bool))

    # 更新merged
    k_norm_tomerge = k_norm[:, :, :-recent_budget, :][mask_tomerge[:, :, :, 0:1]].view(bsz, num_heads, -1, 1)
    values_tomerge = values[:, :, :-recent_budget, :][mask_tomerge].view(bsz, num_heads, -1, head_dim)
    normed_keys_heavy = normed_keys[:, :, :-recent_budget, :][mask_heavy].view(bsz, num_heads, -1, head_dim)
    # todo:这里改成gather，或者idx_heavy改为升序
    k_norm_heavy = k_norm[:, :, :-recent_budget, :][mask_heavy[:,:,:,0:1]].view(bsz, num_heads, -1, 1)
    values_heavy = values[:, :, :-recent_budget, :][mask_heavy].view(bsz, num_heads, -1, head_dim)

    cal_mask = (idx_heavy[:, :, :, 0].unsqueeze(-1) == idx_merged[:, :, :, 0].unsqueeze(-2)).unsqueeze(-1) # [bsz, num_heads, heavy_size, expand_size, 1]
    cal_normed_keys = (cal_mask * normed_keys_tomerge.unsqueeze(2)) # [bsz, num_heads, heavy_size, expand_size, head_dim]
    cal_k_norm = (cal_mask * k_norm_tomerge.unsqueeze(2)) # [bsz, num_heads, heavy_size, expand_size, 1]
    cal_values = (cal_mask * values_tomerge.unsqueeze(2)) # [bsz, num_heads, heavy_size, expand_size, head_dim]
    cal_normed_keys = torch.cat((cal_normed_keys, normed_keys_heavy.unsqueeze(-2)), dim=-2) # 这里应该和heavy相连
    cal_k_norm = torch.cat((cal_k_norm, k_norm_heavy.unsqueeze(-2)), dim=-2)
    cal_values = torch.cat((cal_values, values_heavy.unsqueeze(-2)), dim=-2)

    # updated + recent kv for static storage, also k norm
    updated_normed_keys = torch.sum(cal_normed_keys, dim=-2) / (torch.sum(cal_mask, dim=-2) + 1) # [bsz, num_heads, heavy_size, head_dim]
    updated_values = torch.sum(cal_k_norm * cal_values, dim=-2) / torch.sum(cal_k_norm, dim=-2) # [bsz, num_heads, heavy_size, head_dim]

    # 这里就不做展开，直接mask
    keys.scatter_(dim=-2, index=idx_heavy, src=updated_normed_keys * k_norm_heavy)
    values.scatter_(dim=-2, index=idx_heavy, src=updated_values)
    keys.scatter_(dim=-2, index=idx_tomerge, src=torch.gather(input=keys, dim=-2, index=idx_tomerge) * k_norm_tomerge)
    values.scatter_(dim=-2, index=idx_tomerge, src=torch.gather(input=values, dim=-2, index=idx_tomerge))

    # 计算应用于attn_weight的keep mask
    mask_keep = torch.cat((mask_keep[..., 0],
                           torch.ones((bsz, num_heads, recent_budget), dtype=mask_keep.dtype, device=mask_keep.device)),
                          dim=-1).unsqueeze(-2).repeat(1, 1, attn_weights.shape[2], 1)

    return keys, values, mask_keep


class LlamaAttention_myalg(nn.Module):
    """Multi-headed attention from 'Attention Is All You Need' paper"""

    def __init__(self, config: LlamaConfig):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.hidden_size // self.num_heads
        self.max_position_embeddings = config.max_position_embeddings

        if (self.head_dim * self.num_heads) != self.hidden_size:
            raise ValueError(
                f"hidden_size must be divisible by num_heads (got `hidden_size`: {self.hidden_size}"
                f" and `num_heads`: {self.num_heads})."
            )
        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)
        self.rotary_emb = LlamaRotaryEmbedding(self.head_dim, max_position_embeddings=self.max_position_embeddings)

        self.heavy_ratio = config.heavy_ratio
        self.recent_ratio = config.recent_ratio
        self.expand_ratio = config.expand_ratio


    def _shape(self, tensor: torch.Tensor, seq_len: int, bsz: int):
        return tensor.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2).contiguous()

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor]] = None,
        output_attentions: bool = False,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
        bsz, q_len, _ = hidden_states.size()

        query_states = self.q_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        key_states = self.k_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)

        kv_seq_len = key_states.shape[-2]
        if past_key_value is not None:
            kv_seq_len += past_key_value[0].shape[-2]
        cos, sin = self.rotary_emb(value_states, seq_len=kv_seq_len)
        # query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin, position_ids)
        # [bsz, nh, t, hd]

        if past_key_value is not None:
            # reuse k, v, self_attention
            key_states = torch.cat([past_key_value[0], key_states], dim=2)
            value_states = torch.cat([past_key_value[1], value_states], dim=2)

        # todo: 注意设置use_cache
        past_key_value = (key_states, value_states) if use_cache else None

        attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(self.head_dim)

        if attn_weights.size() != (bsz, self.num_heads, q_len, kv_seq_len):
            raise ValueError(
                f"Attention weights should be of size {(bsz, self.num_heads, q_len, kv_seq_len)}, but is"
                f" {attn_weights.size()}"
            )

        if attention_mask is not None:
            if attention_mask.size() != (bsz, 1, q_len, kv_seq_len):
                raise ValueError(
                    f"Attention mask should be of size {(bsz, 1, q_len, kv_seq_len)}, but is {attention_mask.size()}"
                )
            attn_weights = attn_weights + attention_mask # 对于最初输入一定得有attention_mask吧？
            attn_weights = torch.max(attn_weights, torch.tensor(torch.finfo(attn_weights.dtype).min))

        ### Heavy + Recent
        # attn_weights # [bsz, num_heads, q_len, kv_len]
        heavy_budget = int(round(self.heavy_ratio * attn_weights.shape[-1]))
        recent_budget = int(round(self.recent_ratio * attn_weights.shape[-1]))
        expand_budget = int(round(self.expand_ratio * heavy_budget))
        if heavy_budget == 0:
            heavy_budget = 1
        if recent_budget == 0:
            recent_budget = 1
        if heavy_budget + recent_budget + expand_budget > attn_weights.shape[-1]:
            expand_budget = attn_weights.shape[-1] - heavy_budget - recent_budget
        
        # # Heavy Hitter Mask (Based on local statistics)
        # if heavy_budget > 0:
        #     mask_bottom = local_heavy_hitter_mask(attn_weights, heavy_budget) # Default: No padding applied to input
        # else:
        #     mask_bottom = torch.zeros_like(attn_weights, dtype=torch.bool)

        # ones = torch.ones_like(attn_weights, dtype=torch.bool)
        # ones = torch.triu(ones, diagonal=-recent_budget) # 保留右上三角，以及recent_budget个左下三角的元素
        # mask_bottom = torch.logical_or(mask_bottom, ones)

        # mask_bottom = torch.tril(mask_bottom, diagonal=0) # 仅保留主对角线及以下部分

        # # mask_bottom = ones
        # attn_weights[~mask_bottom] = torch.min(attention_mask)


        
        # # Heavy Hitter Mask (Based on global statistics)
        # # H2O本质上是选择一部分的tokens参与计算
        # tmp_attn = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(attn_weights.dtype)
        # tmp_sum = torch.sum(tmp_attn, dim=-2)
        # _, tmp_topk = tmp_sum.topk(k=heavy_budget, dim=-1)
        #
        # zeros = torch.zeros_like(tmp_sum, dtype=torch.bool)
        # mask_bottom = zeros.scatter(-1, tmp_topk, True).unsqueeze(2)
        # mask_bottom = mask_bottom.expand(mask_bottom.shape[0], mask_bottom.shape[1], attn_weights.shape[-2], mask_bottom.shape[-1])
        #
        # ones = torch.ones_like(attn_weights, dtype=torch.bool)
        # ones = torch.tril(ones, diagonal=recent_budget)
        # ones = torch.triu(ones, diagonal=-recent_budget)
        # mask_bottom = torch.logical_or(mask_bottom, ones)
        # # mask_bottom = ones
        # attn_weights[~mask_bottom] = torch.finfo(attn_weights.dtype).min


        # # apply myalg
        # attn_weights_ori = attn_weights
        # keys_states, value_states, mask_keep = myalg_prefilling_compression(
        #     attn_weights, past_key_value, heavy_budget, recent_budget, expand_budget) # [bsz, num_heads, kv_len, head_dim]
        # past_key_value = (key_states, value_states)
        # # recalculate attention (这里只是为了演示用压缩的kv能保留性能，实际prefilling只会压缩kv，不会在这里重新计算)
        # attn_weights = torch.matmul(query_states, keys_states.transpose(2, 3)) / math.sqrt(self.head_dim) # [bsz, num_heads, q_len, kv_len]
        # # add a mask
        # attn_weights = attn_weights + attention_mask
        # attn_weights[~mask_keep] = torch.finfo(attn_weights.dtype).min
        # ones = torch.ones_like(attn_weights, dtype=torch.bool)
        # ones = torch.tril(ones, diagonal=recent_budget)
        # ones = torch.triu(ones, diagonal=-recent_budget)
        # attn_weights = torch.where(ones, attn_weights_ori, attn_weights)

        # # upcast attention to fp32
        # attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
        # attn_output = torch.matmul(attn_weights, value_states)

        attn_output = myalg_lm_eval_compress(query_states, key_states, value_states,
                                             heavy_budget, recent_budget, expand_budget, self.rotary_emb)

        if attn_output.size() != (bsz, self.num_heads, q_len, self.head_dim):
            raise ValueError(
                f"`attn_output` should be of size {(bsz, self.num_heads, q_len, self.head_dim)}, but is"
                f" {attn_output.size()}"
            )

        attn_output = attn_output.transpose(1, 2)
        attn_output = attn_output.reshape(bsz, q_len, self.hidden_size)

        attn_output = self.o_proj(attn_output)

        if not output_attentions:
            attn_weights = None
        return attn_output, attn_weights, past_key_value


def convert_kvcache_llama_myalg(model, config):

    for name, module in reversed(model._modules.items()):

        if len(list(module.children())) > 0:
            model._modules[name] = convert_kvcache_llama_myalg(module, config)

        if isinstance(module, LlamaAttention):
            model._modules[name] = LlamaAttention_myalg(config)

    return model
