import os
import pdb
import copy
import time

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

__all__ = ['convert_kvcache_llama_MyAlg', 'MyAlgLlamaAttention_streaming']

"""
----------------------------------------------------------------------------
New implementation.
Ref: streaming, utils_real_drop/modify_llama.py
"""

from transformers.models.llama.modeling_llama import (
    LlamaAttention,
    rotate_half,
    apply_rotary_pos_emb,
    LlamaRotaryEmbedding,
    apply_rotary_pos_emb,
    LlamaForCausalLM,
    LlamaLinearScalingRotaryEmbedding,
    LlamaDynamicNTKScalingRotaryEmbedding,
)


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """
    This is the equivalent of torch.repeat_interleave(x, dim=1, repeats=n_rep). The hidden states go from (batch,
    num_key_value_heads, seqlen, head_dim) to (batch, num_attention_heads, seqlen, head_dim)
    """
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


def _make_causal_mask(
        bsz: int, tgt_len: int, past_key_values_length: int, dtype: torch.dtype, device: torch.device):
    """
    Make causal mask used for bi-directional self-attention.

    torch.full, 创建一个张量（tensor），该张量的所有元素都被设置为指定的填充值
    a.size(-1), 获取 a 最后一个维度的大小
    masked_fill_ 是一个原地操作（in-place operation），它会修改 mask 张量本身
    mask[None, None, :, :] 用于给 mask 张量增加两个新的维度，并将其余的维度保持不变
    .expand() 方法用于扩展张量的形状。返回一个新的视图，其中原始数据被“广播”以匹配新的形状。被广播的维度必须为 1

    填充最小负数：
        通常将被屏蔽的位置设置为一个较大的负数，而不是直接设置为0。
        这是因为在Softmax函数中，较大的负数会被映射到接近于0的概率，而0则会被映射到接近于0.5的概率，
        这样就可以有效地将被屏蔽位置的注意力权重置为接近于0。
    """
    mask = torch.full((tgt_len, tgt_len), torch.finfo(dtype).min,
                      device=device)  # 创建一个 `tgt_len x tgt_len` 的矩阵，其中所有的值都是 `dtype` 类型的最小值
    mask_cond = torch.arange(mask.size(-1), device=device)  # 创建一个从 0 到 `tgt_len-1` 的序列，用于后续的条件判断
    mask.masked_fill_(mask_cond < (mask_cond + 1).view(mask.size(-1), 1), 0)  # 将掩码矩阵的对角线及其下方的所有值设置为 0
    mask = mask.to(dtype)

    if past_key_values_length > 0:
        mask = torch.cat([torch.zeros(tgt_len, past_key_values_length, dtype=dtype, device=device), mask], dim=-1)
        # ((tgt_len+past_key_values_length), tgt_len)
    return mask[None, None, :, :].expand(bsz, 1, tgt_len, tgt_len + past_key_values_length)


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

class MergeKVCache_LayerWise:
    def __init__(
            self,
            sink_size=0,
            hh_size=4,
            recent_size=512,
            max_seq_len=1000,
            k_seq_dim=2,
            v_seq_dim=2,
    ):
        # print(f"H2OKVCache-LayerWise: {hh_size}, {recent_size}")
        self.sink_size = sink_size
        self.hh_size = hh_size
        self.recent_size = recent_size
        self.cache_size = sink_size + hh_size + recent_size  # not consider sink here
        self.max_seq_len = max_seq_len
        self.k_seq_dim = k_seq_dim
        self.v_seq_dim = v_seq_dim
        self.seq_score = None
        # print(f'cache budget: {self.cache_size} ({self.hh_size} + {self.recent_size})')

        # 先只考虑bsz=1的情况，TODO：batched inference
        self.first_compression = True

    def __call__(self, past_key_values, attn_score_cache, pos_lut, key_norm_lut):

        if past_key_values is None:  # kv为空表示不做kv管理，直接返回
            return None, None, None

        # 每次进入更新 self.seq_score (ok)
        self._update_seq_score(attn_score_cache)

        bsz, num_heads, input_kv_len, head_dim = past_key_values[0].shape
        if input_kv_len <= self.cache_size:  # 如果还在kv_cache范围内，直接跳过
            return past_key_values, None, None

        device = past_key_values[0].device
        key_sink = past_key_values[0][:, :, 0:self.sink_size, :]
        value_sink = past_key_values[1][:, :, 0:self.sink_size, :]
        keys = past_key_values[0][:, :, self.sink_size:-self.recent_size, :]
        values = past_key_values[1][:, :, self.sink_size:-self.recent_size, :]
        key_recent = past_key_values[0][:, :, -self.recent_size:, :]
        value_recent = past_key_values[1][:, :, -self.recent_size:, :]
        tomerge_size = input_kv_len - self.cache_size
        del past_key_values

        # KV Cache组成： sink, hh, new, recent (input_kv_len的组成)
        # pos_lut组成： (hh_expand, new)
        # 接下来仅处理 hh_size + new 范围的KV

        # 维护pos_lut，仅处理hh_size范围内的tokens，pos_lut是hh_size映射后的 (ok)
        if self.first_compression is True:
            self.first_compression = False
            if input_kv_len > self.cache_size:
                pos_lut = torch.arange(0, self.hh_size + tomerge_size, device=device, dtype=torch.int).view(1, 1, -1).repeat(bsz, num_heads, 1)
                key_norm_lut = torch.norm(keys, dim=-1, keepdim=True)
                keys /= key_norm_lut
        else:
            pos_lut = torch.cat((
                pos_lut - torch.tensor(self.sink_size),
                torch.arange(self.hh_size, self.hh_size + tomerge_size, device=device, dtype=torch.int).view(1, 1, -1).repeat(bsz, num_heads, 1),
            ), dim=2)
            key_norm_lut = torch.cat((
                key_norm_lut,
                torch.norm(keys[:, :, -tomerge_size:, :], dim=-1, keepdim=True)
            ), dim=2)
            keys[:, :, -tomerge_size:, :] /= key_norm_lut[:, :, -tomerge_size:, :]

        # seq_score(bsz, num_head, seq_len) --> kv_score(bsz, num_head, hh_size + 1) (ok)
        kv_score = torch.zeros((bsz, num_heads, self.hh_size + tomerge_size), device=device, dtype=self.seq_score.dtype)
        kv_score.scatter_add_(dim=2, index=pos_lut[:, :, :-tomerge_size].long(),
                              src=self.seq_score[:, :, self.sink_size:-self.recent_size - tomerge_size])
        kv_score[:, :, -tomerge_size:] = self.seq_score[:, :, -self.recent_size - tomerge_size:-self.recent_size]

        # src: xx_tomerge, dst: xx_merged

        # 提取被merge的tokens, 待决策tokens idx (相对于hh_size)
        _, idx_tomerge = torch.topk(-kv_score, k=tomerge_size, dim=-1)  # [bsz, num_head, kv_seq_len] -> [bsz, num_head, k]
        keys_tomerge = torch.gather(keys, 2, idx_tomerge.unsqueeze(-1).repeat(1, 1, 1, head_dim).long())

        # 计算key cosine similarity (ok)
        key_similarity = keys_tomerge @ keys.transpose(2, 3)  # (bsz, num_head, tomerge_size, hh_size + 1)
        key_similarity.scatter_(dim=-1, index=idx_tomerge.unsqueeze(2), src=torch.full(idx_tomerge.unsqueeze(2).shape,
                                torch.finfo(key_similarity.dtype).min, dtype=key_similarity.dtype, device=device))

        # 相似性最大的为待决策token将被Merge的目标位置 （ok）
        idx_merged = torch.argmax(key_similarity, dim=-1).long()  # [1, 32, 1] ([bsz, num_heads, new_kv_len])

        # 交换一下，使merged在前，tomerge在后
        idx_merged_ori = idx_merged
        idx_tomerge_ori = idx_tomerge
        idx_merged = torch.min(idx_merged_ori, idx_tomerge_ori)
        idx_tomerge = torch.max(idx_merged_ori, idx_tomerge_ori)
        del idx_tomerge_ori, idx_merged_ori

        expanded_keys = torch.gather(keys, 2, pos_lut.unsqueeze(-1).expand(-1, -1, -1, head_dim).long())  # [1, 32, 26, 128] -> [1, 32, 26, 1, 128] unsqueeze(-2) 添加tomerge_size维度
        expanded_values = torch.gather(values, 2, pos_lut.unsqueeze(-1).expand(-1, -1, -1, head_dim).long())  # [1, 32, 26, 128]

        idx_merged_exp = idx_merged.unsqueeze(-1).repeat(1, 1, 1, head_dim)  # [1, 32, 1, 128]
        assert tomerge_size == 1, f'{input_kv_len} - {self.cache_size}'  # 先假设每次仅处理一个token

        # update pos_lut # todo: 优化tomerge_size不为1的情况
        # 1) pos_lut[==tomerge] = pos_lut[merged]  todo: 暂时只考虑tomerge_size=1
        mask = (pos_lut == idx_tomerge)
        pos_lut = torch.where(mask, idx_merged, pos_lut)
        # 2) pos_lut[new] = pos_lut[tomerge]
        mask = (idx_tomerge == torch.arange(self.hh_size, self.hh_size + tomerge_size, dtype=idx_tomerge.dtype,
                                            device=device).view(1, 1, -1).repeat(bsz, num_heads, 1))
        pos_lut[:, :, -tomerge_size:] = torch.where(mask, idx_merged, idx_tomerge)

        # 更新完pos_lut后，Merge K, V
        merge_mask = (pos_lut.unsqueeze(-1) == idx_merged.unsqueeze(2))  # [bsz, heads, pos_lut_len, tomerge_size]
        keys.scatter_(dim=2, index=idx_merged_exp,
                      src=(torch.sum(merge_mask.to(dtype=keys.dtype).unsqueeze(-1) * expanded_keys.unsqueeze(-2), dim=2)
                           / torch.sum(merge_mask.to(dtype=keys.dtype).unsqueeze(-1), dim=2)))  # mean(masked_keys)
        values.scatter_(dim=2, index=idx_merged_exp,
                        src=(torch.sum(merge_mask.to(dtype=keys.dtype).unsqueeze(-1) * key_norm_lut.unsqueeze(
                            -1) * expanded_values.unsqueeze(-2), dim=2)  # sum(masked_key_norm * values)
                             / torch.sum(merge_mask.to(dtype=keys.dtype).unsqueeze(-1) * key_norm_lut.unsqueeze(-1),
                                         dim=2)))  # / sum(masked_key_norm)
        del expanded_keys, expanded_values
        keys.scatter_(dim=2, index=idx_tomerge.unsqueeze(-1).repeat(1, 1, 1, head_dim), src=keys[:, :, -tomerge_size:, :])
        values.scatter_(dim=2, index=idx_tomerge.unsqueeze(-1).repeat(1, 1, 1, head_dim), src=values[:, :, -tomerge_size:, :])
        keys = keys[:, :, :-tomerge_size, :]
        values = values[:, :, :-tomerge_size, :]

        # 根据max_seq_len来evict pos_lut和self.seq_score
        evict_num = self.seq_score.shape[2] - self.max_seq_len
        if evict_num > 0:
            assert evict_num == tomerge_size
            _, idx_toevict = torch.topk(-self.seq_score[:, :, self.sink_size:self.sink_size + self.hh_size],
                                        k=tomerge_size, dim=-1)
            mask = torch.ones_like(pos_lut, dtype=torch.bool, device=device)
            mask.scatter_(dim=2, index=idx_toevict, src=torch.zeros_like(idx_toevict, dtype=torch.bool, device=device))
            pos_lut = pos_lut[mask].view(bsz, num_heads, -1)
            key_norm_lut = key_norm_lut[mask].view(bsz, num_heads, -1, 1)
            self.seq_score = torch.cat((
                self.seq_score[:, :, :self.sink_size],
                self.seq_score[:, :, self.sink_size:- self.recent_size][mask].view(bsz, num_heads, -1),
                self.seq_score[:, :, -self.recent_size:]
            ), dim=-1)

        # 补充sink和recent (ok)
        keys = torch.cat((key_sink, keys, key_recent), dim=-2)
        values = torch.cat((value_sink, values, value_recent), dim=-2)
        # pos_lut = pos_lut + torch.ones_like(pos_lut) * self.sink_size

        return (keys, values), pos_lut, key_norm_lut

    def evict_for_space(self, past_key_values, num_coming):
        if past_key_values is None:
            return None
        seq_len = past_key_values[0][0].size(self.k_seq_dim)
        if seq_len + num_coming <= self.cache_size:
            return past_key_values

        # hh-selection
        bsz, num_heads, _, head_dim = past_key_values[0].shape # [0]表示 k or v

        select_seq_scores = self.seq_score[:, :seq_len - self.recent_size + num_coming]
        _, keep_topk = torch.topk(select_seq_scores, self.hh_size, dim=-1)
        keep_topk = keep_topk.sort().values

        # keep_recent = torch.arange(seq_len - self.recent_size, seq_len).expand(keep_topk.shape[0], 1).to(keep_topk.device)
        keep_recent = torch.arange(seq_len - self.recent_size + num_coming, seq_len, device=keep_topk.device).repeat(keep_topk.shape[0], 1)
        keep_idx = torch.cat([keep_topk, keep_recent], dim=-1)

        mask = torch.zeros(self.seq_score.shape, dtype=torch.bool).to(past_key_values[0].device)
        mask = mask.scatter(-1, keep_idx, 1)

        k_hh_recent = past_key_values[0].squeeze()[mask].view(bsz, num_heads, -1, head_dim)
        v_hh_recent = past_key_values[1].squeeze()[mask].view(bsz, num_heads, -1, head_dim)

        self.seq_score = self.seq_score[mask].view(num_heads, self.cache_size)

        return (k_hh_recent, v_hh_recent)

    def _update_seq_score(self, attn_score_cache):

        num_new_tokens = attn_score_cache.shape[2]

        if self.seq_score is None:
            self.seq_score = attn_score_cache.sum(2)  # 在q_len维度求和
        else:
            attn_score_cache = attn_score_cache.sum(2)  # 新生成tokens的accumulated attention score
            attn_score_cache[:, :, :-num_new_tokens] += self.seq_score  # 除了新的token，其他token要把新计算出来的分数与过去分数相加
            self.seq_score = attn_score_cache

    def _clean_scores(self):
        self.seq_score = None
        self.first_compression = True


class MergeKVCache_LayerWise2:
    def __init__(
            self,
            sink_size=0,
            hh_size=4,
            recent_size=512,
            max_seq_len=1000,
            k_seq_dim=2,
            v_seq_dim=2,
    ):
        # print(f"H2OKVCache-LayerWise: {hh_size}, {recent_size}")
        self.sink_size = sink_size
        self.hh_size = hh_size
        self.recent_size = recent_size
        self.cache_size = sink_size + hh_size + recent_size  # not consider sink here
        self.max_seq_len = max_seq_len
        self.expand_size = self.max_seq_len - self.cache_size
        self.k_seq_dim = k_seq_dim
        self.v_seq_dim = v_seq_dim
        self.seq_score = None
        # print(f'cache budget: {self.cache_size} ({self.hh_size} + {self.recent_size})')

        # 先只考虑bsz=1的情况，TODO：batched inference
        self.first_compression = True

    def __call__(self, past_key_values, attn_score_cache, pos_lut, key_norm_lut):

        if past_key_values is None:  # kv为空表示不做kv管理，直接返回
            return None, None, None

        # 每次进入更新 self.seq_score (ok)
        self._update_seq_score(attn_score_cache)

        bsz, num_heads, input_kv_len, head_dim = past_key_values[0].shape
        if input_kv_len <= self.cache_size:  # 如果还在kv_cache范围内，直接跳过
            return past_key_values, None, None

        device = past_key_values[0].device
        key_sink = past_key_values[0][:, :, 0:self.sink_size, :]
        value_sink = past_key_values[1][:, :, 0:self.sink_size, :]
        keys = past_key_values[0][:, :, self.sink_size:-self.recent_size, :]
        values = past_key_values[1][:, :, self.sink_size:-self.recent_size, :]
        key_recent = past_key_values[0][:, :, -self.recent_size:, :]
        value_recent = past_key_values[1][:, :, -self.recent_size:, :]
        del past_key_values

        tomerge_size = input_kv_len - self.cache_size
        if tomerge_size > self.expand_size:
            tomerge_size = self.expand_size
            if self.first_compression: # 先摘出最重要的K1+K2个keys
                idx_tmp = torch.topk(input=self.seq_score[:, :, self.sink_size:-self.recent_size], k=(self.hh_size+self.expand_size), dim=2)[1]
                keys = torch.gather(keys, 2, idx_tmp.unsqueeze(-1).repeat(1, 1, 1, head_dim).long())
                values = torch.gather(values, 2, idx_tmp.unsqueeze(-1).repeat(1, 1, 1, head_dim).long())
                self.seq_score = torch.cat((
                    self.seq_score[:, :, :self.sink_size],
                    torch.gather(self.seq_score[:, :, self.sink_size:-self.recent_size], 2, idx_tmp.long()),
                    self.seq_score[:, :, -self.recent_size:],
                ), dim=2)

        # KV Cache组成： sink, hh, new, recent (input_kv_len的组成)
        # pos_lut组成： (hh_expand, new)
        # 接下来仅处理 hh_size + new 范围的KV

        # 维护pos_lut，仅处理hh_size范围内的tokens，pos_lut是hh_size映射后的 (ok)
        if self.first_compression is True:
            self.first_compression = False
            if input_kv_len > self.cache_size:
                pos_lut = torch.arange(0, self.hh_size + tomerge_size, device=device, dtype=torch.int).view(1, 1, -1).repeat(bsz, num_heads, 1)
                key_norm_lut = torch.norm(keys, dim=-1, keepdim=True)
                keys /= key_norm_lut
        else:
            pos_lut = torch.cat((
                pos_lut - torch.tensor(self.sink_size),
                torch.arange(self.hh_size, self.hh_size + tomerge_size, device=device, dtype=torch.int).view(1, 1, -1).repeat(bsz, num_heads, 1),
            ), dim=2)
            key_norm_lut = torch.cat((
                key_norm_lut,
                torch.norm(keys[:, :, -tomerge_size:, :], dim=-1, keepdim=True)
            ), dim=2)
            keys[:, :, -tomerge_size:, :] /= key_norm_lut[:, :, -tomerge_size:, :]

        # seq_score(bsz, num_head, seq_len) --> kv_score(bsz, num_head, hh_size + 1) (ok)
        kv_score = torch.zeros((bsz, num_heads, self.hh_size + tomerge_size), device=device, dtype=self.seq_score.dtype)
        kv_score.scatter_add_(dim=2, index=pos_lut[:, :, :-tomerge_size].long(),
                              src=self.seq_score[:, :, self.sink_size:-self.recent_size - tomerge_size])
        kv_score[:, :, -tomerge_size:] = self.seq_score[:, :, -self.recent_size - tomerge_size:-self.recent_size]

        # src: xx_tomerge, dst: xx_merged

        # 提取被merge的tokens, 待决策tokens idx (相对于hh_size)
        _, idx_tomerge = torch.topk(-kv_score, k=tomerge_size, dim=-1)  # [bsz, num_head, kv_seq_len] -> [bsz, num_head, k]
        keys_tomerge = torch.gather(keys, 2, idx_tomerge.unsqueeze(-1).repeat(1, 1, 1, head_dim).long())

        # 计算key cosine similarity (ok)
        key_similarity = keys_tomerge @ keys.transpose(2, 3)  # (bsz, num_head, tomerge_size, hh_size + 1)
        key_similarity.scatter_(dim=-1, index=idx_tomerge.unsqueeze(2), src=torch.full(idx_tomerge.unsqueeze(2).shape,
                                torch.finfo(key_similarity.dtype).min, dtype=key_similarity.dtype, device=device))

        # 相似性最大的为待决策token将被Merge的目标位置 （ok）
        idx_merged = torch.argmax(key_similarity, dim=-1).long()  # [1, 32, 1] ([bsz, num_heads, new_kv_len])

        if input_kv_len - self.cache_size > self.expand_size:
            expanded_keys = keys
            expanded_values = values
            pos_lut.scatter_(dim=2, index=idx_tomerge, src=idx_merged.to(pos_lut.dtype))
        else:
            # 交换一下，使merged在前，tomerge在后
            idx_merged_ori = idx_merged
            idx_tomerge_ori = idx_tomerge
            idx_merged = torch.min(idx_merged_ori, idx_tomerge_ori)
            idx_tomerge = torch.max(idx_merged_ori, idx_tomerge_ori)
            del idx_tomerge_ori, idx_merged_ori

            expanded_keys = torch.gather(keys, 2, pos_lut.unsqueeze(-1).expand(-1, -1, -1,
                                                                               head_dim).long())  # [1, 32, 26, 128] -> [1, 32, 26, 1, 128] unsqueeze(-2) 添加tomerge_size维度
            expanded_values = torch.gather(values, 2, pos_lut.unsqueeze(-1).expand(-1, -1, -1,
                                                                                   head_dim).long())  # [1, 32, 26, 128]

            assert tomerge_size == 1, f'{input_kv_len} - {self.cache_size}'  # 先假设每次仅处理一个token

            # update pos_lut # todo: 优化tomerge_size不为1的情况
            # 1) pos_lut[==tomerge] = pos_lut[merged]  todo: 暂时只考虑tomerge_size=1
            mask = (pos_lut == idx_tomerge)
            pos_lut = torch.where(mask, idx_merged, pos_lut)
            # 2) pos_lut[new] = pos_lut[tomerge]
            mask = (idx_tomerge == torch.arange(self.hh_size, self.hh_size + tomerge_size, dtype=idx_tomerge.dtype,
                                                device=device).view(1, 1, -1).repeat(bsz, num_heads, 1))
            pos_lut[:, :, -tomerge_size:] = torch.where(mask, idx_merged, idx_tomerge)

        # 更新完pos_lut后，Merge K, V
        idx_merged_exp = idx_merged.unsqueeze(-1).repeat(1, 1, 1, head_dim)  # [1, 32, 1, 128]
        merge_mask = (pos_lut.unsqueeze(-1) == idx_merged.unsqueeze(2))  # [bsz, heads, pos_lut_len, tomerge_size]
        keys.scatter_(dim=2, index=idx_merged_exp,
                      src=(torch.sum(merge_mask.to(dtype=keys.dtype).unsqueeze(-1) * expanded_keys.unsqueeze(-2), dim=2)
                           / torch.sum(merge_mask.to(dtype=keys.dtype).unsqueeze(-1), dim=2)))  # mean(masked_keys)
        values.scatter_(dim=2, index=idx_merged_exp,
                        src=(torch.sum(merge_mask.to(dtype=keys.dtype).unsqueeze(-1) * key_norm_lut.unsqueeze(
                            -1) * expanded_values.unsqueeze(-2), dim=2)  # sum(masked_key_norm * values)
                             / torch.sum(merge_mask.to(dtype=keys.dtype).unsqueeze(-1) * key_norm_lut.unsqueeze(-1),
                                         dim=2)))  # / sum(masked_key_norm)
        del expanded_keys, expanded_values
        keys.scatter_(dim=2, index=idx_tomerge.unsqueeze(-1).repeat(1, 1, 1, head_dim), src=keys[:, :, -tomerge_size:, :])
        values.scatter_(dim=2, index=idx_tomerge.unsqueeze(-1).repeat(1, 1, 1, head_dim), src=values[:, :, -tomerge_size:, :])
        keys = keys[:, :, :-tomerge_size, :]
        values = values[:, :, :-tomerge_size, :]

        # 根据max_seq_len来evict pos_lut和self.seq_score
        evict_num = self.seq_score.shape[2] - self.max_seq_len
        if evict_num > 0:
            assert evict_num == tomerge_size
            _, idx_toevict = torch.topk(-self.seq_score[:, :, self.sink_size:self.sink_size + self.hh_size],
                                        k=tomerge_size, dim=-1)
            mask = torch.ones_like(pos_lut, dtype=torch.bool, device=device)
            mask.scatter_(dim=2, index=idx_toevict, src=torch.zeros_like(idx_toevict, dtype=torch.bool, device=device))
            pos_lut = pos_lut[mask].view(bsz, num_heads, -1)
            key_norm_lut = key_norm_lut[mask].view(bsz, num_heads, -1, 1)
            self.seq_score = torch.cat((
                self.seq_score[:, :, :self.sink_size],
                self.seq_score[:, :, self.sink_size:- self.recent_size][mask].view(bsz, num_heads, -1),
                self.seq_score[:, :, -self.recent_size:]
            ), dim=-1)

        os.makedirs('./tmp_compare', exist_ok=True)
        file_name = './tmp_compare/kv_log.txt'
        with open(file_name, 'a') as f:
            f.write(str(keys[0, 0, :, 0]))
            f.write('\n')
            f.write(str(values[0, 0, :, 0]))
            f.write('\n')
            f.write(str(pos_lut[0, 0, :]))
            f.write('\n')
            f.write(str(key_norm_lut[0, 0, :, 0]))
            f.write('\n')
            f.write('\n')

        # 补充sink和recent (ok)
        keys = torch.cat((key_sink, keys, key_recent), dim=-2)
        values = torch.cat((value_sink, values, value_recent), dim=-2)
        # pos_lut = pos_lut + torch.ones_like(pos_lut) * self.sink_size

        return (keys, values), pos_lut, key_norm_lut

    def evict_for_space(self, past_key_values, num_coming):
        if past_key_values is None:
            return None
        seq_len = past_key_values[0][0].size(self.k_seq_dim)
        if seq_len + num_coming <= self.cache_size:
            return past_key_values

        # hh-selection
        bsz, num_heads, _, head_dim = past_key_values[0].shape # [0]表示 k or v

        select_seq_scores = self.seq_score[:, :seq_len - self.recent_size + num_coming]
        _, keep_topk = torch.topk(select_seq_scores, self.hh_size, dim=-1)
        keep_topk = keep_topk.sort().values

        # keep_recent = torch.arange(seq_len - self.recent_size, seq_len).expand(keep_topk.shape[0], 1).to(keep_topk.device)
        keep_recent = torch.arange(seq_len - self.recent_size + num_coming, seq_len, device=keep_topk.device).repeat(keep_topk.shape[0], 1)
        keep_idx = torch.cat([keep_topk, keep_recent], dim=-1)

        mask = torch.zeros(self.seq_score.shape, dtype=torch.bool).to(past_key_values[0].device)
        mask = mask.scatter(-1, keep_idx, 1)

        k_hh_recent = past_key_values[0].squeeze()[mask].view(bsz, num_heads, -1, head_dim)
        v_hh_recent = past_key_values[1].squeeze()[mask].view(bsz, num_heads, -1, head_dim)

        self.seq_score = self.seq_score[mask].view(num_heads, self.cache_size)

        return (k_hh_recent, v_hh_recent)

    def _update_seq_score(self, attn_score_cache):

        num_new_tokens = attn_score_cache.shape[2]

        if self.seq_score is None:
            self.seq_score = attn_score_cache.sum(2)  # 在q_len维度求和
        else:
            attn_score_cache = attn_score_cache.sum(2)  # 新生成tokens的accumulated attention score
            attn_score_cache[:, :, :-num_new_tokens] += self.seq_score  # 除了新的token，其他token要把新计算出来的分数与过去分数相加
            self.seq_score = attn_score_cache

    def _clean_scores(self):
        self.seq_score = None
        self.first_compression = True


class MyAlgLlamaAttention_streaming(nn.Module):  # 这里是一个layer
    """Multi-headed attention from 'Attention Is All You Need' paper"""

    def __init__(self, config: LlamaConfig):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.hidden_size // self.num_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.max_position_embeddings = config.max_position_embeddings
        if config.rope_theta == None:
            config.rope_theta = 10000.0
        self.rope_theta = config.rope_theta

        if (self.head_dim * self.num_heads) != self.hidden_size:
            raise ValueError(
                f"hidden_size must be divisible by num_heads (got `hidden_size`: {self.hidden_size}"
                f" and `num_heads`: {self.num_heads})."
            )
        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)
        self._init_rope()
        self.decoded_num = 0
        self.redo_pe = config.redo_pe

        self.kv_cache = MergeKVCache_LayerWise2(
            sink_size=config.sink_size,
            hh_size=config.hh_size,
            recent_size=config.recent_size,
            max_seq_len=config.max_seq_len,
            k_seq_dim=2,
            v_seq_dim=2,
        )
        self.sink_size = config.sink_size
        self.hh_size = config.hh_size
        self.recent_size = config.recent_size
        self.cache_size = config.sink_size + config.hh_size + config.recent_size
        self.pos_lut = None
        self.key_norm = None

    def _init_rope(self):
        if self.config.rope_scaling is None:
            self.rotary_emb = LlamaRotaryEmbedding(
                self.head_dim,
                max_position_embeddings=self.max_position_embeddings,
                base=self.rope_theta,
            )
        else:
            scaling_type = self.config.rope_scaling["type"]
            scaling_factor = self.config.rope_scaling["factor"]
            if scaling_type == "linear":
                self.rotary_emb = LlamaLinearScalingRotaryEmbedding(
                    self.head_dim,
                    max_position_embeddings=self.max_position_embeddings,
                    scaling_factor=scaling_factor,
                    base=self.rope_theta,
                )
            elif scaling_type == "dynamic":
                self.rotary_emb = LlamaDynamicNTKScalingRotaryEmbedding(
                    self.head_dim,
                    max_position_embeddings=self.max_position_embeddings,
                    scaling_factor=scaling_factor,
                    base=self.rope_theta,
                )
            else:
                raise ValueError(f"Unknown RoPE scaling type {scaling_type}")

    def _shape(self, tensor: torch.Tensor, seq_len: int, bsz: int):
        return tensor.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2).contiguous()

    def _clean_cache(self):
        self.kv_cache._clean_scores()
        self.decoded_num = 0
        self.pos_lut = None
        self.key_norm = None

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

        if self.config.pretraining_tp > 1:
            key_value_slicing = (
                                        self.num_key_value_heads * self.head_dim
                                ) // self.config.pretraining_tp
            query_slices = self.q_proj.weight.split(
                (self.num_heads * self.head_dim) // self.config.pretraining_tp, dim=0
            )
            key_slices = self.k_proj.weight.split(key_value_slicing, dim=0)
            value_slices = self.v_proj.weight.split(key_value_slicing, dim=0)

            query_states = [
                F.linear(hidden_states, query_slices[i])
                for i in range(self.config.pretraining_tp)
            ]
            query_states = torch.cat(query_states, dim=-1)

            key_states = [
                F.linear(hidden_states, key_slices[i])
                for i in range(self.config.pretraining_tp)
            ]
            key_states = torch.cat(key_states, dim=-1)

            value_states = [
                F.linear(hidden_states, value_slices[i])
                for i in range(self.config.pretraining_tp)
            ]
            value_states = torch.cat(value_states, dim=-1)

        else:
            query_states = self.q_proj(hidden_states)
            key_states = self.k_proj(hidden_states)
            value_states = self.v_proj(hidden_states)

        query_states = query_states.view(
            bsz, q_len, self.num_heads, self.head_dim
        ).transpose(1, 2)
        key_states = key_states.view(
            bsz, q_len, self.num_key_value_heads, self.head_dim
        ).transpose(1, 2)
        value_states = value_states.view(
            bsz, q_len, self.num_key_value_heads, self.head_dim
        ).transpose(1, 2)

        # remake causal mask
        if self.redo_pe:
            past_key_values_length = past_key_value[0].shape[-2] if past_key_value is not None else 0
            if past_key_values_length >= self.cache_size and self.pos_lut is not None:
                past_key_values_length = self.pos_lut.shape[-1] + self.sink_size + self.recent_size  # 因为重新做位置编码要展开
        else:
            past_key_values_length = past_key_value[0].shape[-2] if past_key_value is not None else 0
        attention_mask = _make_causal_mask(
            bsz=bsz,
            tgt_len=q_len,
            past_key_values_length=past_key_values_length,
            dtype=query_states.dtype,
            device=query_states.device,
        )  # (tgt_len, tgt_len + past_key_values_length)

        seq_len = key_states.shape[-2]
        kv_seq_len = key_states.shape[-2]
        if past_key_value is not None:
            seq_len = seq_len + self.decoded_num
            kv_seq_len += past_key_values_length
        self.decoded_num = self.decoded_num + key_states.shape[-2]

        # query (& key) PE
        if self.redo_pe:
            cos, sin = self.rotary_emb(value_states, seq_len=kv_seq_len)
            query_position_ids = torch.arange(kv_seq_len - q_len, kv_seq_len, device=position_ids.device).unsqueeze(0)
            query_states = apply_rotary_pos_emb_single(query_states, cos, sin, query_position_ids)
        else:
            if not position_ids.nelement() > 1:
                position_ids[0][0] = seq_len - 1
            cos, sin = self.rotary_emb(value_states, seq_len=seq_len)
            query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin, position_ids)

        # todo: 2) test time for key, value states expand
        time2_start = time.time()
        # update key_states, value_states, past_key_value
        if self.redo_pe:
            if past_key_value is not None:
                # reuse k, v, self_attention
                # KV按照self.pos_lut展开
                if past_key_value[0].shape[-2] >= self.cache_size and self.pos_lut is not None:
                    # 用于past_key_values
                    key_states_ = torch.cat((past_key_value[0], key_states), dim=2)
                    value_states_ = torch.cat((past_key_value[1], value_states), dim=2)
                    # 用于计算
                    key_states = torch.cat((
                        past_key_value[0][:, :, :self.sink_size, :],
                        self.key_norm * torch.gather(past_key_value[0][:, :, self.sink_size:-self.recent_size, :], 2,
                                                self.pos_lut.unsqueeze(-1).expand(-1, -1, -1, self.head_dim).long()),
                        past_key_value[0][:, :, -self.recent_size:, :],
                        key_states), dim=2)
                    value_states = torch.cat((
                        past_key_value[1][:, :, :self.sink_size, :],
                        torch.gather(past_key_value[1][:, :, self.sink_size:-self.recent_size, :], 2,
                                     self.pos_lut.unsqueeze(-1).expand(-1, -1, -1, self.head_dim).long()),
                        past_key_value[1][:, :, -self.recent_size:, :],
                        value_states), dim=2)

                    os.makedirs('./tmp_compare', exist_ok=True)
                    file_name = './tmp_compare/kv_log_exp.txt'
                    with open(file_name, 'a') as f:
                        f.write(str(key_states[0, 0, self.sink_size:-self.recent_size, 0]))
                        f.write('\n')
                        f.write(str(value_states[0, 0, self.sink_size:-self.recent_size, 0]))
                        f.write('\n')

                    past_key_value = (key_states_, value_states_) if use_cache else None
                else:
                    key_states = torch.cat((past_key_value[0], key_states), dim=2)
                    value_states = torch.cat((past_key_value[1], value_states), dim=2)
                    past_key_value = (key_states, value_states) if use_cache else None
            else:
                past_key_value = (key_states, value_states) if use_cache else None
        else:
            if past_key_value is not None:
                key_states = torch.cat((past_key_value[0], key_states), dim=2)
                value_states = torch.cat((past_key_value[1], value_states), dim=2)
            past_key_value = (key_states, value_states) if use_cache else None
        time2_end = time.time()
        time2 = time2_end - time2_start

        # todo: 3) test pe, attn computation time
        time3_start = time.time()
        # key PE
        if self.redo_pe:
            ### Shift Pos: key pos is the pos in cache (Rolling KV Cache and using relative pos emb)
            key_position_ids = torch.arange(kv_seq_len, device=position_ids.device).unsqueeze(0)  # 编码位置为0到kv_seq_len-1
            key_states = apply_rotary_pos_emb_single(key_states, cos, sin, key_position_ids)

        # repeat k/v heads if n_kv_heads < n_heads
        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)

        attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(
            self.head_dim
        )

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
            attn_weights = attn_weights + attention_mask

        # upcast attention to fp32
        attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(
            query_states.dtype
        )

        # todo: 1) test time for self.kv_cache
        time1_start = time.time()
        past_key_value, self.pos_lut, self.key_norm = (
            self.kv_cache(past_key_value, attn_weights.detach().clone(), self.pos_lut, self.key_norm))
        time1_end = time.time()
        time1 = time1_end - time1_start

        attn_output = torch.matmul(attn_weights, value_states)

        if attn_output.size() != (bsz, self.num_heads, q_len, self.head_dim):
            raise ValueError(
                f"`attn_output` should be of size {(bsz, self.num_heads, q_len, self.head_dim)}, but is"
                f" {attn_output.size()}"
            )

        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.reshape(bsz, q_len, self.hidden_size)

        if self.config.pretraining_tp > 1:
            attn_output = attn_output.split(
                self.hidden_size // self.config.pretraining_tp, dim=2
            )
            o_proj_slices = self.o_proj.weight.split(
                self.hidden_size // self.config.pretraining_tp, dim=1
            )
            attn_output = sum(
                [
                    F.linear(attn_output[i], o_proj_slices[i])
                    for i in range(self.config.pretraining_tp)
                ]
            )
        else:
            attn_output = self.o_proj(attn_output)

        time3_end = time.time()
        time3 = time3_end - time3_start

        # 打开一个文件，将time1,2,3输出到文件
        time_output_path = f'./outputs/time/MyAlg_time_analysis.txt'
        if not os.path.exists(os.path.dirname(time_output_path)):
            os.makedirs(os.path.dirname(time_output_path))
        with open(time_output_path, "a") as f:
            f.write(f"{time1}, {time2}, {time3}\n")

        if not output_attentions:
            attn_weights = None

        # assert not torch.any(torch.isnan(key_states)), f'{key_states} has nan!'
        # assert not torch.any(torch.isinf(key_states)), f'{key_states} has isinf!'
        # assert not torch.any(torch.isnan(value_states)), f'{value_states} has nan!'
        # assert not torch.any(torch.isinf(value_states)), f'{value_states} has isinf!'
        # assert not torch.any(torch.isnan(query_states)), f'{query_states} has nan!'
        # assert not torch.any(torch.isinf(query_states)), f'{query_states} has isinf!'
        # if attn_weights is not None:
        #     assert not torch.any(torch.isnan(attn_weights)), f'{attn_weights} has nan!'
        #     assert not torch.any(torch.isinf(attn_weights)), f'{attn_weights} has isinf!'
        # assert not torch.any(torch.isnan(attn_output)), f'{attn_output} has nan!'
        # assert not torch.any(torch.isinf(attn_output)), f'{attn_output} has isinf!'

        return attn_output, attn_weights, past_key_value


idx = 31


def convert_kvcache_llama_MyAlg(model, config, assign_idx=None):
    global idx
    for name, module in reversed(model._modules.items()):

        if len(list(module.children())) > 0:
            model._modules[name] = convert_kvcache_llama_MyAlg(module, config, assign_idx)

        if isinstance(module, LlamaAttention):
            # model._modules[name] = LlamaAttention_heavy_hitter(config)
            config1 = copy.deepcopy(config)
            # if assign_idx != None and idx != assign_idx: # 只有指定层设置有cache budget，按照H2O进行压缩
            if assign_idx != None and idx == assign_idx:  # 只有指定层设置没有cache budget，不按照H2O进行压缩
                # config1.sink_size = 0 # sink_size 不做处理
                config1.recent_size = 10000
                config1.hh_size = 10000
            model._modules[name] = MyAlgLlamaAttention_streaming(config1)
            print(
                f'idx: {idx}, hh_size: {config1.hh_size}, recent_size: {config1.recent_size}, assign_idx: {assign_idx}')
            idx = idx - 1

    return model