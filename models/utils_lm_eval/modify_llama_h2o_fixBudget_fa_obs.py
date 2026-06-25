import os
import pdb
import copy
import time
import warnings

import math
import numpy as np 
from dataclasses import dataclass
from typing import Optional, Tuple, Union

import torch
from torch import nn
import torch.utils.checkpoint
import torch.nn.functional as F

from transformers.models.llama.configuration_llama import LlamaConfig
from transformers.utils import is_flash_attn_2_available, is_flash_attn_greater_or_equal_2_10
from transformers.cache_utils import Cache, DynamicCache
if is_flash_attn_2_available():
    from flash_attn import flash_attn_func, flash_attn_varlen_func
    from flash_attn.bert_padding import index_first_axis, pad_input, unpad_input  # noqa
from transformers.utils import is_flash_attn_greater_or_equal_2_10

__all__ = ['convert_kvcache_llama_heavy_recent', 'convert_kvcache_llama_heavy_recent']

sample_idx = 0
enter_times = 0
decoding_times = 0
decoding_layer = 0

sink_records = []
h2o_records = []
snapkv_records = []
myalg_records = []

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

    for token_index in range(heavy_budget+padding_length, seq_length):

        tmp_attn_index = nn.functional.softmax(attn_weights[:,:,token_index,:], dim=-1, dtype=torch.float32).to(dtype_attn_weights)
        _, tmp_topk_index = accumulated_attention_score.topk(k=heavy_budget-1, dim=-1)
        zeros_index = torch.zeros_like(tmp_attn_index, dtype=torch.bool)
        mask_bottom_index = zeros_index.scatter(-1, tmp_topk_index, True) #(head, keys)
        mask_bottom_index[:,:, token_index] = True

        mask_bottom[:,:,token_index,:] = mask_bottom_index
        accumulated_attention_score += tmp_attn_index
        accumulated_attention_score = accumulated_attention_score * mask_bottom_index

    return mask_bottom

# def _get_unpad_data(attention_mask):
#     seqlens_in_batch = attention_mask.sum(dim=-1, dtype=torch.int32)
#     indices = torch.nonzero(attention_mask.flatten(), as_tuple=False).flatten()
#     max_seqlen_in_batch = seqlens_in_batch.max().item()
#     cu_seqlens = F.pad(torch.cumsum(seqlens_in_batch, dim=0, dtype=torch.torch.int32), (1, 0))
#     return (
#         indices,
#         cu_seqlens,
#         max_seqlen_in_batch,
#     )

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
    _get_unpad_data,
    LlamaFlashAttention2,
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
    mask = torch.full((tgt_len, tgt_len), torch.finfo(dtype).min, device=device) # 创建一个 `tgt_len x tgt_len` 的矩阵，其中所有的值都是 `dtype` 类型的最小值
    mask_cond = torch.arange(mask.size(-1), device=device) # 创建一个从 0 到 `tgt_len-1` 的序列，用于后续的条件判断
    mask.masked_fill_(mask_cond < (mask_cond + 1).view(mask.size(-1), 1), 0) # 将掩码矩阵的对角线及其下方的所有值设置为 0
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

class H2OKVCache_LayerWise:
    def __init__(
        self,
        sink_size=0,
        hh_size=128,
        recent_size=128,
        k_seq_dim=2,
        v_seq_dim=2,
    ):
        # print(f"H2OKVCache-LayerWise: {hh_size}, {recent_size}")
        self.sink_size = sink_size
        self.hh_size = hh_size
        self.recent_size = recent_size
        self.cache_size = sink_size + hh_size + recent_size
        self.k_seq_dim = k_seq_dim
        self.v_seq_dim = v_seq_dim
        self.hh_score = None
        # print(f'cache budget: {self.cache_size} ({self.hh_size} + {self.recent_size})')

        self.kernel_size = 7
        self.recent_win = 32
        self.recent_acc_num = 0

        self.sink_sel_first = None
        self.h2o_sel_first = None
        self.snapkv_sel_first = None
        self.myalg_sel_first = None
        self.sink_sel = None
        self.h2o_sel = None
        self.snapkv_sel = None
        self.myalg_sel = None

        self.global_score = None
        self.past_local_score = None
        self.cur_local_score = None
        self.glo_loc_score = None

        self.sink_ratio_records = []
        self.h2o_ratio_records = []
        self.snapkv_ratio_records = []
        self.myalg_ratio_records = []

    def update_scores(self, attn_score_cache):

        bsz, num_heads, num_new_tokens, seq_len = attn_score_cache.shape

        if self.global_score is None:
            assert seq_len > self.cache_size # for obs
            if seq_len > self.cache_size:
                recent_win = self.recent_win
                self.past_local_score = attn_score_cache[:, :, -recent_win:, :].sum(2) # add new

                self.cur_local_score = torch.zeros_like(self.past_local_score)
                self.recent_acc_num = 0

            self.global_score = attn_score_cache[:, :, :, :].sum(2)  # 在q_len维度求和

        else:
            import copy

            attn_score_cache = attn_score_cache.sum(2)
            attn_score_cache2 = copy.deepcopy(attn_score_cache)
            attn_score_cache3 = copy.deepcopy(attn_score_cache)

            attn_score_cache[:, :, :-num_new_tokens] += self.global_score
            self.global_score = attn_score_cache
            if self.past_local_score is None:
                if attn_score_cache.shape[-1] > self.cache_size - self.recent_size:
                    self.past_local_score = torch.zeros_like(self.global_score)
                    self.cur_local_score = torch.zeros_like(self.global_score)
                    self.recent_acc_num = 0
            else:
                attn_score_cache2[:, :, :-num_new_tokens] += self.past_local_score
                self.past_local_score = attn_score_cache2
                attn_score_cache3[:, :, :-num_new_tokens] += self.cur_local_score
                self.cur_local_score = attn_score_cache3

                self.recent_acc_num += 1
                if self.recent_acc_num == self.recent_win:
                    self.past_local_score = self.cur_local_score.clone()
                    self.cur_local_score = torch.zeros_like(self.cur_local_score)
                    self.recent_acc_num = 0

    def get3score(self):
        h2o_score = self.global_score
        # snapkv_score = F.avg_pool1d(self.past_local_score, kernel_size=self.kernel_size, padding=self.kernel_size // 2, stride=1)
        snapkv_score = self.past_local_score

        ratio = (torch.mean(self.past_local_score[:, :, self.sink_size:-self.recent_size], dim=-1, keepdim=True) /
                 torch.mean(self.global_score[:, :, self.sink_size:-self.recent_size], dim=-1, keepdim=True))
        myalg_score = torch.max(self.past_local_score, self.global_score * ratio)
        # myalg_score = F.avg_pool1d(myalg_score, kernel_size=self.kernel_size, padding=self.kernel_size // 2, stride=1)

        return h2o_score, snapkv_score, myalg_score

    def get_sink_mask(self, seq_len, total_budget, recent_size):
        keep_sink = torch.arange(0, 4, device=self.global_score.device).view(1, 1, -1).repeat(1, 32, 1)
        keep_recent = torch.arange(seq_len - recent_size, seq_len, device=self.global_score.device).view(1, 1, -1).repeat(1, 32, 1)
        keep_idx = torch.cat([keep_sink, keep_recent], dim=-1)
        mask = torch.zeros(self.global_score.shape, dtype=torch.bool).to(self.global_score.device)
        mask = mask.scatter(-1, keep_idx, 1)
        return mask

    def get_h2o_mask(self, prefilling, score, seq_len, total_budget, recent_size):
        if prefilling: # 选topk之前，应该先和mask相乘
            select_hh_scores = score[:, :, :-recent_size]
        else:
            select_hh_scores = score[:, :, :-recent_size] * self.h2o_sel[:, :, :-recent_size+1]
        _, keep_topk = torch.topk(select_hh_scores, total_budget - recent_size, dim=-1)
        keep_topk = keep_topk.sort().values
        keep_recent = torch.arange(seq_len - recent_size, seq_len, device=keep_topk.device).view(1, 1, -1).repeat(1, 32, 1)
        keep_idx = torch.cat([keep_topk, keep_recent], dim=-1)
        mask = torch.zeros(self.global_score.shape, dtype=torch.bool).to(score.device)
        mask = mask.scatter(-1, keep_idx, 1) # 根据 keep_idx 索引在 mask 的最后一个维度（由 -1 指定）上设置值为 1
        return mask

    def get_snapkv_mask(self, prefilling, score, seq_len, total_budget, recent_win): # snapkv, myalg通用
        if prefilling:  # 选topk之前，应该先和mask相乘
            select_hh_scores = score[:, :, :-recent_win]
        else:
            select_hh_scores = score[:, :, :-recent_win] * self.snapkv_sel[:, :, :-recent_win+1]
        _, keep_topk = torch.topk(select_hh_scores, total_budget - recent_win, dim=-1)
        keep_topk = keep_topk.sort().values
        keep_recent = torch.arange(seq_len - recent_win, seq_len, device=keep_topk.device).view(1, 1, -1).repeat(1, 32, 1)
        keep_idx = torch.cat([keep_topk, keep_recent], dim=-1)
        mask = torch.zeros(self.global_score.shape, dtype=torch.bool).to(score.device)
        mask = mask.scatter(-1, keep_idx, 1)  # 根据 keep_idx 索引在 mask 的最后一个维度（由 -1 指定）上设置值为 1
        return mask

    def get_myalg_mask(self, prefilling, score, seq_len, total_budget, recent_win): # snapkv, myalg通用
        if prefilling:  # 选topk之前，应该先和mask相乘
            select_hh_scores = score[:, :, :-recent_win]
        else:
            select_hh_scores = score[:, :, :-recent_win] * self.myalg_sel[:, :, :-recent_win+1]
        _, keep_topk = torch.topk(select_hh_scores, total_budget - recent_win, dim=-1)
        keep_topk = keep_topk.sort().values
        keep_recent = torch.arange(seq_len - recent_win, seq_len, device=keep_topk.device).view(1, 1, -1).repeat(1, 32, 1)
        keep_idx = torch.cat([keep_topk, keep_recent], dim=-1)
        mask = torch.zeros(self.global_score.shape, dtype=torch.bool).to(score.device)
        mask = mask.scatter(-1, keep_idx, 1)  # 根据 keep_idx 索引在 mask 的最后一个维度（由 -1 指定）上设置值为 1
        return mask

    def update_selected_mask(self, prefilling, h2o_score, snapkv_score, myalg_score):
        seq_len = self.global_score.shape[2]
        total_budget = self.cache_size  # 这里可以自己指定
        recent_win = self.recent_win
        self.sink_sel = self.get_sink_mask(seq_len, total_budget, total_budget - 4)
        self.h2o_sel = self.get_h2o_mask(prefilling, h2o_score, seq_len, total_budget, int(total_budget / 2))
        self.snapkv_sel = self.get_snapkv_mask(prefilling, snapkv_score, seq_len, total_budget, recent_win)
        self.myalg_sel = self.get_myalg_mask(prefilling, myalg_score, seq_len, total_budget, recent_win)
        if prefilling:
            self.sink_sel_first = self.sink_sel
            self.h2o_sel_first = self.h2o_sel
            self.snapkv_sel_first = self.snapkv_sel
            self.myalg_sel_first = self.myalg_sel
        else:
            self.sink_sel_first = torch.concat(
                (self.sink_sel_first,
                 torch.zeros((1, 32, 1), device=self.sink_sel_first.device, dtype=self.sink_sel_first.dtype)), dim=2)
            self.h2o_sel_first = torch.concat(
                (self.h2o_sel_first,
                 torch.zeros((1, 32, 1), device=self.h2o_sel_first.device, dtype=self.h2o_sel_first.dtype)), dim=2)
            self.snapkv_sel_first = torch.concat(
                (self.snapkv_sel_first,
                 torch.zeros((1, 32, 1), device=self.snapkv_sel_first.device, dtype=self.snapkv_sel_first.dtype)),
                dim=2)
            self.myalg_sel_first = torch.concat(
                (self.myalg_sel_first,
                 torch.zeros((1, 32, 1), device=self.myalg_sel_first.device, dtype=self.myalg_sel_first.dtype)), dim=2)

    def update_selected_records(self, attn_score_cache):
        all_sumed = torch.sum(attn_score_cache, dim=2)

        masked_sink = attn_score_cache * self.sink_sel  # sink
        sink_ratio = torch.mean((torch.sum(masked_sink, dim=2) / all_sumed)[0, :])
        self.sink_ratio_records.append(sink_ratio)

        masked_h2o = attn_score_cache * self.h2o_sel  # h2o
        h2o_ratio = torch.mean((torch.sum(masked_h2o, dim=2) / all_sumed)[0, :])
        self.h2o_ratio_records.append(h2o_ratio)

        masked_snapkv = attn_score_cache * self.snapkv_sel  # snapkv
        snapkv_ratio = torch.mean((torch.sum(masked_snapkv, dim=2) / all_sumed)[0, :])
        self.snapkv_ratio_records.append(snapkv_ratio)

        masked_myalg = attn_score_cache * self.myalg_sel  # myalg
        myalg_ratio = torch.mean((torch.sum(masked_myalg, dim=2) / all_sumed)[0, :])
        self.myalg_ratio_records.append(myalg_ratio)

    def __call__(self, past_key_values, attn_score_cache):

        prefilling = True if self.global_score is None else False

        self.update_scores(attn_score_cache.clone())
        h2o_score, snapkv_score, myalg_score = self.get3score()

        self.update_selected_mask(prefilling, h2o_score, snapkv_score, myalg_score)
        self.update_selected_records(attn_score_cache[:, :, -1, :])

        # 先打印下来看看吧
        # if self.myalg_ratio_records[-1] > self.snapkv_ratio_records[-1]:
        #     print(f'D{decoding_times} - L{decoding_layer}, sink_ratio: {self.sink_ratio_records[-1]}')
        #     print(f'D{decoding_times} - L{decoding_layer}, h2o_ratio: {self.h2o_ratio_records[-1]}')
        #     print(f'D{decoding_times} - L{decoding_layer}, snapkv_ratio: {self.snapkv_ratio_records[-1]}')
        #     print(f'D{decoding_times} - L{decoding_layer}, myalg_ratio: {self.myalg_ratio_records[-1]}')
        #     print('')

        if decoding_layer == 0:
            sink_records.append(0)
            h2o_records.append(0)
            snapkv_records.append(0)
            myalg_records.append(0)
        sink_records[-1] += self.sink_ratio_records[-1].cpu().numpy()
        h2o_records[-1] += self.h2o_ratio_records[-1].cpu().numpy()
        snapkv_records[-1] += self.snapkv_ratio_records[-1].cpu().numpy()
        myalg_records[-1] += self.myalg_ratio_records[-1].cpu().numpy()

        if decoding_layer == 31:
            sink_records[-1] = sink_records[-1] / 32
            h2o_records[-1] = h2o_records[-1] / 32
            snapkv_records[-1] = snapkv_records[-1] / 32
            myalg_records[-1] = myalg_records[-1] / 32
            if myalg_records[-1] > snapkv_records[-1]:
                print(f'D{decoding_times} - L{decoding_layer}, sink_ratio: {sink_records[-1]}')
                print(f'D{decoding_times} - L{decoding_layer}, h2o_ratio: {h2o_records[-1]}')
                print(f'D{decoding_times} - L{decoding_layer}, snapkv_ratio: {snapkv_records[-1]}')
                print(f'D{decoding_times} - L{decoding_layer}, myalg_ratio: {myalg_records[-1]}')
                print('')

        return past_key_values # 仅用于观测图，不做压缩，FULL作为oracle

        # self._update_hh_score(attn_score_cache.clone())  # 根据attention score更新hh score
        # # assert past_key_values is not None
        # if past_key_values is None:
        #     return None
        # seq_len = past_key_values[0].size(self.k_seq_dim) # k的长度就是seq_len
        # # print(f'seq_len: {seq_len}') # 1
        # if seq_len <= self.cache_size: # 如果没超过 cache size，就直接返回。这里cache size=local_window + hh
        #     return past_key_values
        #
        # # hh-selection
        # bsz, num_heads, _, head_dim = past_key_values[0].shape
        #
        # select_hh_scores = self.hh_score[:, self.sink_size:seq_len - self.recent_size]
        # _, keep_topk = torch.topk(select_hh_scores, self.hh_size, dim=-1)
        # keep_topk = keep_topk.sort().values
        # keep_topk = keep_topk + self.sink_size
        #
        # # keep_recent = torch.arange(seq_len - self.recent_size, seq_len).expand(keep_topk.shape[0], 1).to(keep_topk.device)
        # keep_sink = torch.arange(0, self.sink_size, device=keep_topk.device).repeat(keep_topk.shape[0], 1)
        # keep_recent = torch.arange(seq_len - self.recent_size, seq_len, device=keep_topk.device).repeat(keep_topk.shape[0], 1)
        # keep_idx = torch.cat([keep_sink, keep_topk, keep_recent], dim=-1)
        #
        # mask = torch.zeros(self.hh_score.shape, dtype=torch.bool).to(past_key_values[0].device)
        # mask = mask.scatter(-1, keep_idx, 1) # 根据 keep_idx 索引在 mask 的最后一个维度（由 -1 指定）上设置值为 1
        #
        # k_hh_recent = past_key_values[0].squeeze()[mask].view(bsz, num_heads, -1, head_dim) # [1, 32, 50, 128]
        # v_hh_recent = past_key_values[1].squeeze()[mask].view(bsz, num_heads, -1, head_dim)
        # self.hh_score= self.hh_score[mask].view(num_heads, self.cache_size)
        #
        # # mask = mask.view(1, num_heads, -1, 1).repeat(1, 1, 1, head_dim)
        # # k_hh_recent = past_key_values[0] * mask
        # # v_hh_recent = past_key_values[1] * mask
        # # self.hh_score = self.hh_score * mask[0, :, :, 0]
        #
        # return (k_hh_recent, v_hh_recent)

    def evict_for_space(self, past_key_values, num_coming):
        if past_key_values is None:
            return None
        seq_len = past_key_values[0][0].size(self.k_seq_dim)
        if seq_len + num_coming <= self.cache_size:
            return past_key_values

        # hh-selection
        bsz, num_heads, _, head_dim = past_key_values[0].shape # [0]表示 k or v

        select_hh_scores = self.hh_score[:, :seq_len - self.recent_size + num_coming]
        _, keep_topk = torch.topk(select_hh_scores, self.hh_size, dim=-1)
        keep_topk = keep_topk.sort().values

        # keep_recent = torch.arange(seq_len - self.recent_size, seq_len).expand(keep_topk.shape[0], 1).to(keep_topk.device)
        keep_recent = torch.arange(seq_len - self.recent_size + num_coming, seq_len, device=keep_topk.device).repeat(keep_topk.shape[0], 1)
        keep_idx = torch.cat([keep_topk, keep_recent], dim=-1)

        mask = torch.zeros(self.hh_score.shape, dtype=torch.bool).to(past_key_values[0].device)
        mask = mask.scatter(-1, keep_idx, 1)

        k_hh_recent = past_key_values[0].squeeze()[mask].view(bsz, num_heads, -1, head_dim)
        v_hh_recent = past_key_values[1].squeeze()[mask].view(bsz, num_heads, -1, head_dim)

        self.hh_score= self.hh_score[mask].view(num_heads, self.cache_size)

        return (k_hh_recent, v_hh_recent)

    def _update_hh_score(self, attn_score_cache):

        num_new_tokens = attn_score_cache.shape[2]

        if self.hh_score is None:
            self.hh_score = attn_score_cache.sum(0).sum(1)
        else:
            attn_score_cache = attn_score_cache.sum(0).sum(1) # 这个相当于一个历史accumulated attention score
            attn_score_cache[:, :-num_new_tokens] += self.hh_score # 除了新的token，其他token要把新计算出来的分数与过去分数相加
            self.hh_score = attn_score_cache

    def _clean_scores(self):
        self.hh_score = None

        save_path = f'./outputs/new_heavy_selection/method_records/'
        os.makedirs(save_path, exist_ok=True)
        np.save(f'{save_path}sink_records.npy', np.array(sink_records))
        np.save(f'{save_path}h2o_records.npy', np.array(h2o_records))
        np.save(f'{save_path}snapkv_records.npy', np.array(snapkv_records))
        np.save(f'{save_path}myalg_records.npy', np.array(myalg_records))
        exit()

class H2OLlamaAttention_streaming(nn.Module):
    """Multi-headed attention from 'Attention Is All You Need' paper"""

    def __init__(self, config: LlamaConfig, layer_idx: Optional[int] = None):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.hidden_size // self.num_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.max_position_embeddings = config.max_position_embeddings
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
        self.redo_pe = config.redo_pe
        self.model_name = config.model_name

        self.kv_cache = H2OKVCache_LayerWise(
            sink_size=config.sink_size,
            hh_size=config.hh_size,
            recent_size=config.recent_size,
            k_seq_dim=2,
            v_seq_dim=2,
        )

        self.decoded_num = 0

        self._flash_attn_uses_top_left_mask = not is_flash_attn_greater_or_equal_2_10()
        self.is_causal = True

    def _init_rope(self): # 和原来的modeling_llama保持一致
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
        self.decoded_num = 0
        self.kv_cache._clean_scores()
        global sample_idx, enter_times, decoding_times, decoding_layer
        sample_idx += 1
        enter_times = 0
        decoding_times = 0
        decoding_layer = 0

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        # past_key_value: Optional[Tuple[torch.Tensor]] = None,
        past_key_value: Optional[Cache] = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        **kwargs,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:

        # self-implemented for debug
        global enter_times, decoding_times, decoding_layer
        decoding_times += enter_times // 32
        enter_times = enter_times % 32
        decoding_layer = enter_times
        enter_times += 1

        padding_mask = attention_mask.clone() if attention_mask is not None else None
        if "padding_mask" in kwargs:
            warnings.warn(
                "Passing `padding_mask` is deprecated and will be removed in v4.37. Please make sure use `attention_mask` instead.`"
            )
            # overwrite attention_mask with padding_mask
            padding_mask = kwargs.pop("padding_mask")

        output_attentions = False

        bsz, q_len, _ = hidden_states.size()

        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

        # Flash attention requires the input to have the shape
        # batch_size x seq_length x head_dim x hidden_dim
        # therefore we just need to keep the original shape
        query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

        seq_len = q_len
        kv_seq_len = q_len
        past_key_values_length = past_key_value.get_usable_length(q_len, self.layer_idx) if past_key_value is not None else 0
        if past_key_value is not None:
            seq_len = seq_len + self.decoded_num
            kv_seq_len += past_key_values_length
        self.decoded_num = self.decoded_num + q_len

        # remake causal mask
        attention_mask = _make_causal_mask(
            bsz=bsz,
            tgt_len=q_len,
            past_key_values_length=past_key_values_length,
            dtype=query_states.dtype,
            device=query_states.device,
        ) # (tgt_len, tgt_len + past_key_values_length)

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
        # time2_start = time.time()
        if past_key_values_length != 0:
            past_key_value_tuple = past_key_value[self.layer_idx] # 设备不一致问题
            past_key_value_tuple = (past_key_value_tuple[0].to(key_states.device), past_key_value_tuple[1].to(key_states.device))
            key_states = torch.cat([past_key_value_tuple[0], key_states], dim=2)
            value_states = torch.cat([past_key_value_tuple[1], value_states], dim=2)
            past_key_value_tuple = (key_states, value_states)
        else:
            past_key_value_tuple = (key_states, value_states) if use_cache else None
        # time2_end = time.time()
        # time2 = time2_end - time2_start

        # todo: 3) test pe, attn computation time
        # time3_start = time.time()
        if self.redo_pe:
            key_position_ids = torch.arange(kv_seq_len, device=position_ids.device).unsqueeze(0) # 编码位置为0到kv_seq_len-1
            key_states = apply_rotary_pos_emb_single(key_states, cos, sin, key_position_ids)

        # repeat k/v heads if n_kv_heads < n_heads
        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)

        # 根据model类型来设置这两个参数
        # if self.model_name == 'longchat-7b-v1.5-32k':
        if 'instruct' in self.model_name.lower() or 'longchat' in self.model_name.lower():
            # sample_step = 16 # 单卡40G能设置到10，双卡应该能设置到8
            # intercept_len = 7500
            intercept_len = 8000
            if past_key_values_length == 0:
                self.sample_step = int(q_len * q_len / 8000 / 8000) + 1
            sample_step = self.sample_step
        else: # 'Llama-2-7b-chat-hf', 'Meta-Llama-3-8B-Instruct'
            sample_step = 1
            intercept_len = 100000
        if past_key_values_length == 0:
            if q_len <= intercept_len: # small prefilling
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

                attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(
                    query_states.dtype
                )
            else: # large prefilling
                # intercept_len = int(q_len // sample_step)
                intercept_len = int(q_len // (q_len * q_len / 8000 / 8000))
                attn_weights = torch.matmul(
                    torch.cat((query_states[:, :, :intercept_len // 2, :], query_states[:, :, -intercept_len // 2:, :]),
                              dim=2),
                    key_states[:, :, :, :].transpose(2, 3)) / math.sqrt(self.head_dim)
                attn_weights = attn_weights + torch.cat(
                    (attention_mask[:, :, :intercept_len // 2, :], attention_mask[:, :, -intercept_len // 2:, :]),
                    dim=2)

                # attn_weights = torch.matmul(query_states[:, :, -intercept_len:, :],
                #                             key_states[:, :, :, :].transpose(2, 3)) / math.sqrt(self.head_dim)
                # attn_weights = attn_weights + attention_mask[:, :, -intercept_len:, :]

                # attn_weights = torch.matmul(query_states[:, :, ::sample_step, :],
                #                             key_states[:, :, :, :].transpose(2, 3)) / math.sqrt(self.head_dim)
                # attn_weights = attn_weights + attention_mask[:, :, ::sample_step, :]

                attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
        else: # decoding
            attn_weights = torch.matmul(query_states, key_states[:, :, :, :].transpose(2, 3)) / math.sqrt(self.head_dim)
            attn_weights = attn_weights + attention_mask
            attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)

        # todo: 1) test time for self.kv_cache
        # time1_start = time.time()
        if use_cache:
            past_key_value_tuple = self.kv_cache(past_key_value_tuple, attn_weights.detach().clone()[:, 0::self.num_key_value_groups, :, :])
            cache_kwargs = {"sin": sin, "cos": cos, 'set_seen_tokens': kv_seq_len}
            past_key_value.update(past_key_value_tuple[0], past_key_value_tuple[1], self.layer_idx, cache_kwargs)
        # time1_end = time.time()
        # time1 = time1_end - time1_start

        if past_key_values_length != 0:
            attn_output = torch.matmul(attn_weights, value_states)
            if attn_output.size() != (bsz, self.num_heads, q_len, self.head_dim):
                raise ValueError(
                    f"`attn_output` should be of size {(bsz, self.num_heads, q_len, self.head_dim)}, but is"
                    f" {attn_output.size()}"
                )
            attn_output = attn_output.transpose(1, 2).contiguous()
            attn_output = attn_output.reshape(bsz, q_len, self.hidden_size)
        else:
            dropout_rate = self.attention_dropout if self.training else 0.0
            query_states = query_states.transpose(1, 2)
            key_states = key_states.transpose(1, 2)
            value_states = value_states.transpose(1, 2)
            attn_output = self._flash_attention_forward(
                query_states, key_states, value_states, padding_mask, q_len, dropout=dropout_rate
            )
            attn_output = attn_output.reshape(bsz, q_len, self.hidden_size).contiguous()

        attn_output = self.o_proj(attn_output)
        if not output_attentions:
            attn_weights = None

        # time3_end = time.time()
        # time3 = time3_end - time3_start

        # 打开一个文件，将time1,2,3输出到文件
        # time_output_path = f'./outputs/time/H2O_time_analysis.txt'
        # if not os.path.exists(os.path.dirname(time_output_path)):
        #     os.makedirs(os.path.dirname(time_output_path))
        # with open(time_output_path, "a") as f:
        #     f.write(f"{time1}, {time2}, {time3}\n")

        return attn_output, attn_weights, past_key_value

    def _flash_attention_forward(
        self, query_states, key_states, value_states, attention_mask, query_length, dropout=0.0, softmax_scale=None
    ):
        """
        Calls the forward method of Flash Attention - if the input hidden states contain at least one padding token
        first unpad the input, then computes the attention scores and pad the final attention scores.

        Args:
            query_states (`torch.Tensor`):
                Input query states to be passed to Flash Attention API
            key_states (`torch.Tensor`):
                Input key states to be passed to Flash Attention API
            value_states (`torch.Tensor`):
                Input value states to be passed to Flash Attention API
            attention_mask (`torch.Tensor`):
                The padding mask - corresponds to a tensor of size `(batch_size, seq_len)` where 0 stands for the
                position of padding tokens and 1 for the position of non-padding tokens.
            dropout (`int`, *optional*):
                Attention dropout
            softmax_scale (`float`, *optional*):
                The scaling of QK^T before applying softmax. Default to 1 / sqrt(head_dim)
        """
        if not self._flash_attn_uses_top_left_mask:
            causal = self.is_causal
        else:
            # TODO: Remove the `query_length != 1` check once Flash Attention for RoCm is bumped to 2.1. For details, please see the comment in LlamaFlashAttention2 __init__.
            causal = self.is_causal and query_length != 1

        # Contains at least one padding token in the sequence
        if attention_mask is not None:
            batch_size = query_states.shape[0]
            query_states, key_states, value_states, indices_q, cu_seq_lens, max_seq_lens = self._upad_input(
                query_states, key_states, value_states, attention_mask, query_length
            )

            cu_seqlens_q, cu_seqlens_k = cu_seq_lens
            max_seqlen_in_batch_q, max_seqlen_in_batch_k = max_seq_lens

            attn_output_unpad = flash_attn_varlen_func(
                query_states,
                key_states,
                value_states,
                cu_seqlens_q=cu_seqlens_q,
                cu_seqlens_k=cu_seqlens_k,
                max_seqlen_q=max_seqlen_in_batch_q,
                max_seqlen_k=max_seqlen_in_batch_k,
                dropout_p=dropout,
                softmax_scale=softmax_scale,
                causal=causal,
            )

            attn_output = pad_input(attn_output_unpad, indices_q, batch_size, query_length)
        else:
            attn_output = flash_attn_func(
                query_states, key_states, value_states, dropout, softmax_scale=softmax_scale, causal=causal
            )

        return attn_output

    def _upad_input(self, query_layer, key_layer, value_layer, attention_mask, query_length):
        indices_k, cu_seqlens_k, max_seqlen_in_batch_k = _get_unpad_data(attention_mask)
        batch_size, num_key_value_heads, kv_seq_len, head_dim = key_layer.shape

        key_layer = index_first_axis(
            key_layer.reshape(batch_size * kv_seq_len, num_key_value_heads, head_dim), indices_k
        )
        value_layer = index_first_axis(
            value_layer.reshape(batch_size * kv_seq_len, num_key_value_heads, head_dim), indices_k
        )
        if query_length == kv_seq_len:
            query_layer = index_first_axis(
                query_layer.reshape(batch_size * kv_seq_len, self.num_heads, head_dim), indices_k
            )
            cu_seqlens_q = cu_seqlens_k
            max_seqlen_in_batch_q = max_seqlen_in_batch_k
            indices_q = indices_k
        elif query_length == 1:
            max_seqlen_in_batch_q = 1
            cu_seqlens_q = torch.arange(
                batch_size + 1, dtype=torch.int32, device=query_layer.device
            )  # There is a memcpy here, that is very bad.
            indices_q = cu_seqlens_q[:-1]
            query_layer = query_layer.squeeze(1)
        else:
            # The -q_len: slice assumes left padding.
            attention_mask = attention_mask[:, -query_length:]
            query_layer, indices_q, cu_seqlens_q, max_seqlen_in_batch_q = unpad_input(query_layer, attention_mask)

        return (
            query_layer,
            key_layer,
            value_layer,
            indices_q,
            (cu_seqlens_q, cu_seqlens_k),
            (max_seqlen_in_batch_q, max_seqlen_in_batch_k),
        )


idx = 31
def convert_kvcache_llama_heavy_recent(model, config, assign_idx=None):

    global idx
    for name, module in reversed(model._modules.items()):
        if len(list(module.children())) > 0:
            model._modules[name] = convert_kvcache_llama_heavy_recent(module, config, assign_idx)

        if isinstance(module, LlamaAttention):
            config1 = copy.deepcopy(config)
            if assign_idx != None and idx == assign_idx: # 只有指定层设置没有cache budget，不按照H2O进行压缩
                # config1.sink_size = 0 # sink_size 不做处理
                config1.recent_size = 10000
                config1.hh_size = 10000
            model._modules[name] = H2OLlamaAttention_streaming(config1, idx)
            print(f'idx: {idx}, hh_size: {config1.hh_size}, recent_size: {config1.recent_size}, assign_idx: {assign_idx}')
            idx = idx - 1

    return model
