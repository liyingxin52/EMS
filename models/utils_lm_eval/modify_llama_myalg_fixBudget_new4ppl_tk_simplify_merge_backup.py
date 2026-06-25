# copy from modify_llama_myalg_fixBudget_new4ppl_fa_simplify2.py
# cal using triton attn score func, 优化了merge内部
# 暂时没有做gqa的兼容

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
import triton
from torch import nn
import torch.utils.checkpoint
import torch.nn.functional as F
from torch.cuda.amp import autocast
from torch.nn import BCEWithLogitsLoss, CrossEntropyLoss, MSELoss

from transformers.models.llama.configuration_llama import LlamaConfig
from transformers.utils import is_flash_attn_2_available, is_flash_attn_greater_or_equal_2_10
from transformers.cache_utils import Cache, DynamicCache
if is_flash_attn_2_available():
    from flash_attn import flash_attn_func, flash_attn_varlen_func
    from flash_attn.bert_padding import index_first_axis, pad_input, unpad_input  # noqa
from transformers.utils import is_flash_attn_greater_or_equal_2_10

from kernel.flash_attn_score import _flash_attn_forward, flash_attn_func_tk , _flash_attn_forward_score, flash_attn_score_func_tk # tk means triton kernel

one_decode_time_list1 = []
cal_decode_avgtime_list1 = []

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
    _get_unpad_data,
)

# 希望获得一些layer信息
sample_idx = 0
enter_times = 0
decoding_times = 0
decoding_layer = 0
init_decoding_layer = 0

record1_1 = []
record1_2 = []
record2_1 = []
record2_2 = []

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
            hh_size=128,
            recent_size=128,
            max_seq_len=1000,
            sim_thrd=0,
            protect_size=0,
            recent_win=32,
            kernel_size=7,
    ):
        # print(f"H2OKVCache-LayerWise: {hh_size}, {recent_size}")
        self.hh_size = hh_size
        self.recent_size = recent_size
        self.cache_size = hh_size + recent_size  # not consider sink here
        self.sim_thrd = sim_thrd
        self.protect_size = protect_size
        self.recent_win = recent_win
        self.max_seq_len = max_seq_len
        self.expand_size = self.max_seq_len - self.cache_size
        self.glo_score = None
        self.past_loc_score = None
        self.cur_loc_score = None
        self.cur_loc_num = 0
        self.kernel_size = kernel_size

        self.pool_layer = nn.AvgPool1d(kernel_size=self.kernel_size, padding=self.kernel_size // 2, stride=1)


    def __call__(self, past_key_values, attn_score, pos_lut, key_norm):

        if past_key_values is None:
            return None, None, None

        # if sample_idx >= 2:
        #     ###### start test time 1 ###################
        #     start_event_total = torch.cuda.Event(enable_timing=True)
        #     end_event_total = torch.cuda.Event(enable_timing=True)
        #     torch.cuda.synchronize()
        #     start_event_total.record()
        #     ###### start test time 1 ###################

        self._update_attn_score(attn_score)
        new_score = self._cal_new_score()

        prefilling = True if pos_lut is None else False

        bsz, num_heads, input_kv_len, head_dim = past_key_values[0].shape
        tomerge_size = input_kv_len - self.cache_size
        self.expand_size = min(self.glo_score.shape[2], self.max_seq_len) - self.cache_size
        if tomerge_size <= 0 or (self.expand_size <= 0 and self.max_seq_len != self.cache_size):  # 如果还在kv_cache范围内，直接跳过
            return past_key_values, None, None

        keys = past_key_values[0][:, :, :-self.recent_size, :]
        values = past_key_values[1][:, :, :-self.recent_size, :]
        key_recent = past_key_values[0][:, :, -self.recent_size:, :]
        value_recent = past_key_values[1][:, :, -self.recent_size:, :]
        kv = torch.stack((keys, values), dim=0)

        # if sample_idx >= 2:
        #     ###### end test time 1 ###################
        #     torch.cuda.synchronize()
        #     end_event_total.record()
        #     torch.cuda.synchronize()
        #     time = start_event_total.elapsed_time(end_event_total)
        #     global one_decode_time_list1
        #     global cal_decode_avgtime_list1
        #     one_decode_time_list1.append(time)
        #     if len(one_decode_time_list1) == 32:
        #         # print(f"======={len(cal_decode_avgtime_list1)}: {sum(one_decode_time_list1) / len(one_decode_time_list1)}====================")
        #         # print(one_decode_time_list1)
        #         avgtime1 = sum(one_decode_time_list1) / len(one_decode_time_list1)
        #         cal_decode_avgtime_list1.append(avgtime1)
        #
        #         if len(cal_decode_avgtime_list1) == 1:
        #             print(f'++++++++++++++++++++++++')
        #             print(len(one_decode_time_list1), one_decode_time_list1)
        #             print(f"avg prefilling time: {avgtime1} ms")
        #
        #         # if len(cal_decode_avgtime_list1) == 2:
        #         #     print(len(one_decode_time_list1), one_decode_time_list1)
        #
        #         if len(cal_decode_avgtime_list1) == 5:
        #             final_avgtime1 = sum(cal_decode_avgtime_list1[3:5]) / len(cal_decode_avgtime_list1[3:5])
        #             print(f'++++++++++++++++++++++++')
        #             print(f"avg decoding time: {final_avgtime1} ms")
        #             exit()
        #         one_decode_time_list1 = []
        #         ###### end test time 1 ###################

        # if prefilling and tomerge_size > self.expand_size:
        if prefilling:  # kv level prune 仅针对 Prefilling 阶段 # todo: 不知道为什么一定要进这个函数才正常输出
            kv, new_score = self._kv_level_prune(kv, new_score)
            tomerge_size = self.expand_size

        if prefilling:  # prefilling
            kv, key_norm = self._init_compress_var(kv)
        else:  # decoding
            kv, key_norm, pos_lut = self._append_compress_var(kv, key_norm, pos_lut, tomerge_size)

        if tomerge_size != 0:
            pos_lut, key_norm = self._seq_level_prune(pos_lut, key_norm, new_score)
        recent_kv_score, new_kv_score = self._cal_kv_score(pos_lut, tomerge_size, new_score)
        # recent_kv_score除以times
        if self.cur_loc_num != 0:  # todo: 不知道是不是由于精度影响的？
            recent_kv_score /= (self.recent_win + self.cur_loc_num)



        kv, pos_lut, recent_kv_score, new_kv_score = (
            self._add_zero_class(kv, pos_lut, recent_kv_score, new_kv_score))
        if prefilling:
            # kv, pos_lut = self._kv_level_merge2(tomerge_size, kv, pos_lut, recent_kv_score, new_kv_score)
            kv, pos_lut = self._kv_level_merge_prefilling(tomerge_size, kv, pos_lut, recent_kv_score, new_kv_score)
            # kv, pos_lut = self._remove_zero_class(kv, pos_lut)
        else:
            kv, pos_lut = self._kv_level_merge_prefilling(tomerge_size, kv, pos_lut, recent_kv_score, new_kv_score)
            # kv, pos_lut = self._remove_zero_class(kv, pos_lut)

        keys = torch.cat((kv[0, ...], key_recent), dim=-2)
        values = torch.cat((kv[1, ...], value_recent), dim=-2)

        return (keys, values), pos_lut, key_norm


    # def _update_attn_score_snapkv(self, attn_score_cache):
    #     self.past_loc_score_snapkv = attn_score_cache[:, :, -self.recent_win:, :].sum(2)
    #
    # def _cal_new_score_snapkv(self):
    #     self.new_score_snapkv = self.pool_layer(self.past_loc_score_snapkv)

    def _update_attn_score(self, attn_score):
        glo_score, loc_score = attn_score
        bsz, num_heads, seq_len = glo_score.shape

        if self.glo_score is None:
            self.glo_score = glo_score
            self.past_loc_score = loc_score
            self.cur_loc_score = torch.zeros_like(self.past_loc_score)
            # self.cur_loc_num = 0
        else:
            glo_score[:, :, :-1] += self.glo_score
            self.glo_score = glo_score

            loc_score_copy = loc_score.clone()
            loc_score[:, :, :-1] += self.past_loc_score
            self.past_loc_score = loc_score

            loc_score_copy[:, :, :-1] += self.cur_loc_score
            self.cur_loc_score = loc_score_copy

            self.cur_loc_num += 1
            if self.cur_loc_num == self.recent_win:
                self.past_loc_score.copy_(self.cur_loc_score)
                self.cur_loc_score.zero_()
                self.cur_loc_num = 0

    def _cal_new_score(self):
        ratio = (torch.mean(self.past_loc_score[:, :, :-self.recent_size], dim=-1, keepdim=True) /
                 torch.mean(self.glo_score[:, :, :-self.recent_size], dim=-1, keepdim=True))
        new_score = torch.where(self.past_loc_score > self.glo_score * ratio, self.past_loc_score,
                                self.glo_score * ratio)
        # ###### start test time 1 ###################
        # start_event_total = torch.cuda.Event(enable_timing=True)
        # end_event_total = torch.cuda.Event(enable_timing=True)
        # torch.cuda.synchronize()
        # start_event_total.record()

        # new_score = F.avg_pool1d(new_score, kernel_size=self.kernel_size, padding=self.kernel_size // 2, stride=1)
        new_score = self.pool_layer(new_score)


        # ###### end test time 1 ###################
        # torch.cuda.synchronize()
        # end_event_total.record()
        # torch.cuda.synchronize()
        # time = start_event_total.elapsed_time(end_event_total)



        # global one_decode_time_list1
        # global cal_decode_avgtime_list1
        # one_decode_time_list1.append(time)
        # if len(one_decode_time_list1) == 32:
        #     # print(f"======={len(cal_decode_avgtime_list1)}: {sum(one_decode_time_list1) / len(one_decode_time_list1)}====================")
        #     print(one_decode_time_list1)
        #     avgtime1 = sum(one_decode_time_list1) / len(one_decode_time_list1)
        #     cal_decode_avgtime_list1.append(avgtime1)
        #
        #     if len(cal_decode_avgtime_list1) == 1:
        #         print(f'++++++++++++++++++++++++')
        #         # avgtime1 = sum(one_decode_time_list1[1:]) / len(one_decode_time_list1[1:])
        #         print(f"avg prefilling time: {avgtime1} ms")
        #
        #     if len(cal_decode_avgtime_list1) == 10:
        #         final_avgtime1 = sum(cal_decode_avgtime_list1[5:]) / len(cal_decode_avgtime_list1[5:])
        #         print(f'++++++++++++++++++++++++')
        #         print(f"avg decoding time: {final_avgtime1} ms")
        #     one_decode_time_list1 = []

        return new_score

    def _kv_level_prune(self, kv, new_score):
        idx_keep = torch.topk(input=new_score[:, :, :-self.recent_size],
                                  k=self.hh_size + self.expand_size)[1].sort(dim=-1)[0].long()

        stacked_scores = torch.stack((
            self.glo_score[:, :, :-self.recent_size],
            self.past_loc_score[:, :, :-self.recent_size],
            self.cur_loc_score[:, :, :-self.recent_size],
            new_score[:, :, :-self.recent_size]
        ), dim=0)
        gathered_scores = torch.gather(stacked_scores, 3, idx_keep.unsqueeze(0).expand(4, -1, -1, -1))
        self.glo_score = torch.cat((gathered_scores[0], self.glo_score[:, :, -self.recent_size:]), dim=-1)
        self.past_loc_score = torch.cat((gathered_scores[1], self.past_loc_score[:, :, -self.recent_size:]), dim=-1)
        self.cur_loc_score = torch.cat((gathered_scores[2], self.cur_loc_score[:, :, -self.recent_size:]), dim=-1)
        new_score = torch.cat((gathered_scores[3], new_score[:, :, -self.recent_size:]), dim=-1)

        kv = torch.gather(kv, 3, idx_keep.unsqueeze(-1).unsqueeze(0).expand(2, -1, -1, -1, kv.shape[-1]))

        return kv, new_score

    def _init_compress_var(self, kv):  # prefilling
        _, bsz, num_heads, _, _ = kv.shape
        key_norm = torch.norm(kv[0, ...], dim=-1, keepdim=True)
        kv[0, ...].div_(key_norm)

        return kv, key_norm

    def _append_compress_var(self, kv, key_norm, pos_lut, tomerge_size):  # decoding
        # assert tomerge_size == 1
        pos_lut = torch.cat((pos_lut, torch.ones_like(pos_lut[:, :, 0:1]) * self.hh_size), dim=2)
        key_norm = torch.cat((key_norm, torch.norm(kv[0, :, :, -tomerge_size:, :], dim=-1, keepdim=True)), dim=2)
        kv[0, :, :, -tomerge_size:, :].div_(key_norm[:, :, -tomerge_size:, :])

        return kv, key_norm, pos_lut

    def _cal_kv_score(self, pos_lut, tomerge_size, new_score):
        # update seq_score

        bsz, num_heads, seq_len = self.glo_score.shape
        if pos_lut is None:
            # recent_kv_score = self.past_loc_score[:, :, :-self.recent_size]
            # new_kv_score = new_score[:, :, :-self.recent_size]

            recent_kv_score = (torch.cat((torch.zeros_like(self.past_loc_score[:, :, 0:1]),
                                          self.past_loc_score[:, :, :-self.recent_size]), dim=2)
                               + torch.finfo(self.past_loc_score.dtype).tiny)
            new_kv_score = (torch.cat((torch.zeros_like(new_score[:, :, 0:1]),
                                       new_score[:, :, :-self.recent_size]), dim=2)
                            + torch.finfo(new_score.dtype).tiny)
        else:
            recent_kv_score = torch.zeros((bsz, num_heads, self.hh_size + tomerge_size + 1),
                                   device=self.past_loc_score.device, dtype=self.past_loc_score.dtype)
            recent_kv_score.scatter_add_(dim=2, index=(pos_lut + 1).long(),
                                  src=self.past_loc_score[:, :, :-self.recent_size])
            new_kv_score = torch.zeros((bsz, num_heads, self.hh_size + tomerge_size + 1),
                                   device=new_score.device, dtype=new_score.dtype)
            new_kv_score.scatter_add_(dim=2, index=(pos_lut + 1).long(),
                                      src=new_score[:, :, :-self.recent_size])

            # new_kv_score = new_kv_score[:, :, 1:]
            # recent_kv_score = recent_kv_score[:, :, 1:]

        return recent_kv_score, new_kv_score

    def _add_zero_class(self, kv, pos_lut, recent_kv_score, new_kv_score):
        kv = torch.cat((torch.zeros_like(kv[:, :, :, 0:1, :]), kv), dim=3)

        # keys = torch.cat((torch.zeros_like(keys[:, :, 0:1, :]), keys), dim=2)
        # values = torch.cat((torch.zeros_like(values[:, :, 0:1, :]), values), dim=2)

        pos_lut = pos_lut + 1 if pos_lut is not None else None

        recent_kv_score += (torch.finfo(recent_kv_score.dtype).tiny) # 在前面已经add了
        new_kv_score += (torch.finfo(new_kv_score.dtype).tiny)

        # recent_kv_score = torch.cat((torch.zeros_like(recent_kv_score[:, :, 0:1]), recent_kv_score), dim=2) + torch.finfo(
        #     recent_kv_score.dtype).tiny
        # new_kv_score = torch.cat((torch.zeros_like(new_kv_score[:, :, 0:1]), new_kv_score), dim=2) + torch.finfo(
        #     recent_kv_score.dtype).tiny

        return kv, pos_lut, recent_kv_score, new_kv_score

    def _kv_level_merge(self, tomerge_size, kv, pos_lut, recent_kv_score, new_kv_score):
        _, bsz, num_heads, kv_len, head_dim = kv.shape



        idx_tomerge = torch.topk(-new_kv_score[:, :, 1:], k=tomerge_size, dim=-1)[1].sort(dim=-1)[0].long() + 1
        mask_tomerge = torch.zeros_like(kv[0, ..., 0], dtype=torch.bool, device=kv.device)
        mask_tomerge.scatter_(dim=2, index=idx_tomerge,
                              src=torch.ones_like(idx_tomerge, dtype=torch.bool, device=kv.device))
        mask_tomerge = mask_tomerge.unsqueeze(-1).expand(-1, -1, -1, head_dim)

        kv_tomerge = kv[mask_tomerge.unsqueeze(0).expand(2, -1, -1, -1, -1)].view(2, bsz, num_heads, -1, head_dim)
        recent_kv_score_tomerge = recent_kv_score[mask_tomerge[..., 0]].view(bsz, num_heads, -1, 1).unsqueeze(0)

        kv_heavy = kv[~mask_tomerge.unsqueeze(0).expand(2, -1, -1, -1, -1)].view(2, bsz, num_heads, -1, head_dim)
        recent_kv_score_heavy = recent_kv_score[~mask_tomerge[..., 0]].view(bsz, num_heads, -1)

        if sample_idx >= 2:
            ###### start test time 1 ###################
            start_event_total = torch.cuda.Event(enable_timing=True)
            end_event_total = torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize()
            start_event_total.record()
            ###### start test time 1 ###################

        def sim_idx_merged():
            # kv_sim = kv_tomerge @ kv_heavy.transpose(3,4)
            # keys_similarity = kv_sim[0, ...]
            # values_similarity = kv_sim[1, ...] # 这里v_sim又问题

            keys_similarity = kv_tomerge[0, ...] @ kv_heavy[0, ...].transpose(2, 3)
            values_similarity = ((kv_tomerge[1, ...] / torch.norm(kv_tomerge[1, ...], dim=-1, keepdim=True)) @
                                 (kv_heavy[1, ...] / torch.norm(kv_heavy[1, ...], dim=-1, keepdim=True)).transpose(2, 3))
            values_similarity[..., 0] = 0

            # # protect = False if self.protect_size == 0 or self.protect_size == self.recent_size else True
            # if self.protect_size != 0 and self.protect_size != self.recent_size:
            #     if self.protect_size==100:
            #         protect_mask = recent_kv_score_heavy > torch.mean(recent_kv_score_heavy, dim=-1, keepdim=True)
            #         keys_similarity[protect_mask.unsqueeze(2)] = 0
            #     else:
            #         idx_protect = torch.topk(recent_kv_score_heavy, k=self.protect_size+1, dim=-1)[1].sort(dim=-1)[0].long()
            #         keys_similarity.scatter_(dim=-1, index=idx_protect.unsqueeze(2).expand(-1,-1,keys_similarity.shape[2],-1),
            #                                  src=torch.zeros_like(idx_protect.unsqueeze(2).expand(-1,-1,keys_similarity.shape[2],-1), dtype=keys_similarity.dtype))

            max_key_sim, idx_merged = torch.max(keys_similarity * values_similarity, dim=-1)
            if self.sim_thrd != 0:
                sim_mask = max_key_sim > self.sim_thrd  # [bsz, heads, tomerge_size]
                idx_merged[~sim_mask] = 0
            return idx_merged

        idx_merged = sim_idx_merged().long()
        idx_merged_exp = idx_merged.unsqueeze(0).unsqueeze(-1).expand(2, -1, -1, -1, head_dim)

        prefilling = True if pos_lut is None else False

        # merge kv
        kv_merged = torch.gather(kv_heavy, 3, idx_merged_exp)
        recent_kv_score_merged = torch.gather(recent_kv_score_heavy, 2, idx_merged).unsqueeze(-1).unsqueeze(0)

        if tomerge_size == 1:
            kv_heavy.scatter_(dim=3, index=idx_merged_exp,
                              src=((recent_kv_score_merged * kv_merged + recent_kv_score_tomerge * kv_tomerge)
                                   / (recent_kv_score_merged + recent_kv_score_tomerge)))

        else:
            mask = (torch.arange(0, self.hh_size + 1).view(1, 1, -1, 1).expand(bsz, num_heads, -1, -1).to(kv.device)
                    == idx_merged.unsqueeze(2)).to(dtype=kv.dtype).unsqueeze(-1)
            recent_kv_all_heavy = torch.sum(mask * recent_kv_score_tomerge[0, ...].unsqueeze(2), dim=3)
            recent_kv_all = torch.gather(recent_kv_all_heavy[..., 0], dim=2, index=idx_merged).unsqueeze(-1).unsqueeze(0)

            kv_heavy.scatter_(dim=3, index=idx_merged_exp,
                              src=((recent_kv_score_merged * kv_merged) / (recent_kv_score_merged + recent_kv_all)))
            kv_heavy.scatter_add_(dim=3, index=idx_merged_exp,
                                  src=((recent_kv_score_tomerge * kv_tomerge) / (recent_kv_score_merged + recent_kv_all)))

        if sample_idx >= 2:
        ###### end test time 1 ###################
            torch.cuda.synchronize()
            end_event_total.record()
            torch.cuda.synchronize()
            time = start_event_total.elapsed_time(end_event_total)
            global one_decode_time_list1
            global cal_decode_avgtime_list1
            one_decode_time_list1.append(time)
            if len(one_decode_time_list1) == 32:
                # print(f"======={len(cal_decode_avgtime_list1)}: {sum(one_decode_time_list1) / len(one_decode_time_list1)}====================")
                # print(one_decode_time_list1)
                avgtime1 = sum(one_decode_time_list1) / len(one_decode_time_list1)
                cal_decode_avgtime_list1.append(avgtime1)

                if len(cal_decode_avgtime_list1) == 1:
                    print(f'++++++++++++++++++++++++')
                    print(len(one_decode_time_list1), one_decode_time_list1)
                    print(f"avg prefilling time: {avgtime1} ms")

                # if len(cal_decode_avgtime_list1) == 2:
                #     print(len(one_decode_time_list1), one_decode_time_list1)

                if len(cal_decode_avgtime_list1) == 5:
                    final_avgtime1 = sum(cal_decode_avgtime_list1[3:5]) / len(cal_decode_avgtime_list1[3:5])
                    print(f'++++++++++++++++++++++++')
                    print(f"avg decoding time: {final_avgtime1} ms")
                    exit()
                one_decode_time_list1 = []
                ###### end test time 1 ###################

        # update pos_lut
        if prefilling:
            pos_lut = torch.zeros((bsz, num_heads, self.hh_size + self.expand_size), dtype=torch.int, device=kv.device)
            all_idx = torch.arange(0, kv_len).view(1, 1, -1).expand(bsz, num_heads, -1).to(kv.device)
            idx_heavy = all_idx[~mask_tomerge[..., 0]].view(bsz, num_heads, -1)[:, :, 1:]
            pos_lut.scatter_(dim=2, index=idx_heavy-1, src=torch.arange(1, self.hh_size + 1, device=kv.device,
                                                   dtype=torch.int).view(1, 1, -1).expand(bsz, num_heads, -1))
            pos_lut.scatter_(dim=2, index=idx_tomerge-1, src=idx_merged.to(pos_lut.dtype))
        else:
            # assert  tomerge_size == 1
            mask1 = (pos_lut == idx_tomerge)
            pos_lut = torch.where(mask1, idx_merged, pos_lut)
            mask2 = (pos_lut > idx_tomerge)
            pos_lut = torch.where(mask2 & ~mask1, pos_lut * mask2 - torch.tensor(1), pos_lut)

        kv_heavy, pos_lut = self._remove_zero_class(kv_heavy, pos_lut)

        return kv_heavy, pos_lut

    def _kv_level_merge_prefilling(self, tomerge_size, kv, pos_lut, recent_kv_score, new_kv_score):
        _, bsz, num_heads, kv_len, head_dim = kv.shape

        # if sample_idx >= 2:
        #     ###### start test time 1 ###################
        #     start_event_total = torch.cuda.Event(enable_timing=True)
        #     end_event_total = torch.cuda.Event(enable_timing=True)
        #     torch.cuda.synchronize()
        #     start_event_total.record()
        #     ###### start test time 1 ###################

        # @torch.jit.script
        # def warmup_op(a, b):
        #     recent_kv_score_heavy = b[a]
        #
        # a = torch.zeros(32, device=kv.device, dtype=torch.bool)
        # b = torch.zeros(32, device=kv.device, dtype=torch.bool)
        # warmup_op(a, b)

        # if sample_idx >= 2:
        # ###### end test time 1 ###################
        #     torch.cuda.synchronize()
        #     end_event_total.record()
        #     torch.cuda.synchronize()
        #     time = start_event_total.elapsed_time(end_event_total)
        #     global one_decode_time_list1
        #     global cal_decode_avgtime_list1
        #     one_decode_time_list1.append(time)
        #     if len(one_decode_time_list1) == 32:
        #         # print(f"======={len(cal_decode_avgtime_list1)}: {sum(one_decode_time_list1) / len(one_decode_time_list1)}====================")
        #         # print(one_decode_time_list1)
        #         avgtime1 = sum(one_decode_time_list1) / len(one_decode_time_list1)
        #         cal_decode_avgtime_list1.append(avgtime1)
        #
        #         if len(cal_decode_avgtime_list1) == 1:
        #             print(f'++++++++++++++++++++++++')
        #             print(len(one_decode_time_list1), one_decode_time_list1)
        #             print(f"avg prefilling time: {avgtime1} ms")
        #
        #         # if len(cal_decode_avgtime_list1) == 2:
        #         #     print(len(one_decode_time_list1), one_decode_time_list1)
        #
        #         if len(cal_decode_avgtime_list1) == 5:
        #             final_avgtime1 = sum(cal_decode_avgtime_list1[3:5]) / len(cal_decode_avgtime_list1[3:5])
        #             print(f'++++++++++++++++++++++++')
        #             print(f"avg decoding time: {final_avgtime1} ms")
        #             exit()
        #         one_decode_time_list1 = []
        #         ###### end test time 1 ###################

        new_kv_score[:, :, 0] = torch.finfo(new_kv_score.dtype).max
        sorted_indices = torch.argsort(new_kv_score, dim=-1, descending=True)
        k = self.hh_size + 1
        idx_heavy = sorted_indices[..., :k].sort(dim=-1)[0].long()
        idx_tomerge = sorted_indices[..., k:].sort(dim=-1)[0].long()
        kv_heavy = torch.gather(kv, 3, idx_heavy.unsqueeze(0).unsqueeze(-1).expand(2, -1, -1, -1, head_dim))
        kv_tomerge = torch.gather(kv, 3, idx_tomerge.unsqueeze(0).unsqueeze(-1).expand(2, -1, -1, -1, head_dim))
        recent_kv_score_heavy = torch.gather(recent_kv_score, 2, idx_heavy)
        recent_kv_score_tomerge = torch.gather(recent_kv_score, 2, idx_tomerge).unsqueeze(0).unsqueeze(-1)

        # mask_tomerge = torch.zeros_like(kv[0, ..., 0], dtype=torch.bool, device=kv.device)
        # mask_tomerge.scatter_(dim=2, index=idx_tomerge,
        #                       src=torch.ones_like(idx_tomerge, dtype=torch.bool, device=kv.device))
        # mask_tomerge = mask_tomerge.unsqueeze(-1).expand(-1, -1, -1, head_dim)
        # recent_kv_score_heavy = recent_kv_score[~mask_tomerge[..., 0]].view(bsz, num_heads, -1)



        # if sample_idx >= 2:
        #     ###### start test time 1 ###################
        #     start_event_total = torch.cuda.Event(enable_timing=True)
        #     end_event_total = torch.cuda.Event(enable_timing=True)
        #     torch.cuda.synchronize()
        #     start_event_total.record()
        #     ###### start test time 1 ###################


        def sim_idx_merged():
            # kv_sim = kv_tomerge @ kv_heavy.transpose(3,4)
            # keys_similarity = kv_sim[0, ...]
            # values_similarity = kv_sim[1, ...] # 这里v_sim又问题

            keys_similarity = kv_tomerge[0, ...] @ kv_heavy[0, ...].transpose(2, 3)
            values_similarity = ((kv_tomerge[1, ...] / torch.norm(kv_tomerge[1, ...], dim=-1, keepdim=True)) @
                                 (kv_heavy[1, ...] / torch.norm(kv_heavy[1, ...], dim=-1, keepdim=True)).transpose(2, 3))
            values_similarity[..., 0] = 0

            # # protect = False if self.protect_size == 0 or self.protect_size == self.recent_size else True
            # if self.protect_size != 0 and self.protect_size != self.recent_size:
            #     if self.protect_size==100:
            #         protect_mask = recent_kv_score_heavy > torch.mean(recent_kv_score_heavy, dim=-1, keepdim=True)
            #         keys_similarity[protect_mask.unsqueeze(2)] = 0
            #     else:
            #         idx_protect = torch.topk(recent_kv_score_heavy, k=self.protect_size+1, dim=-1)[1].sort(dim=-1)[0].long()
            #         keys_similarity.scatter_(dim=-1, index=idx_protect.unsqueeze(2).expand(-1,-1,keys_similarity.shape[2],-1),
            #                                  src=torch.zeros_like(idx_protect.unsqueeze(2).expand(-1,-1,keys_similarity.shape[2],-1), dtype=keys_similarity.dtype))

            max_key_sim, idx_merged = torch.max(keys_similarity * values_similarity, dim=-1)
            if self.sim_thrd != 0:
                sim_mask = max_key_sim > self.sim_thrd  # [bsz, heads, tomerge_size]
                idx_merged[~sim_mask] = 0
            return idx_merged

        idx_merged = sim_idx_merged().long()
        idx_merged_exp = idx_merged.unsqueeze(0).unsqueeze(-1).expand(2, -1, -1, -1, head_dim)

        prefilling = True if pos_lut is None else False

        # merge kv
        kv_merged = torch.gather(kv_heavy, 3, idx_merged_exp)
        recent_kv_score_merged = torch.gather(recent_kv_score_heavy, 2, idx_merged).unsqueeze(-1).unsqueeze(0)

        if tomerge_size == 1:
            kv_heavy.scatter_(dim=3, index=idx_merged_exp,
                              src=((recent_kv_score_merged * kv_merged + recent_kv_score_tomerge * kv_tomerge)
                                   / (recent_kv_score_merged + recent_kv_score_tomerge)))

        else:
            mask = (torch.arange(0, self.hh_size + 1).view(1, 1, -1, 1).expand(bsz, num_heads, -1, -1).to(kv.device) # [bsz, num_heads, hh_size+1, 1]
                    == idx_merged.unsqueeze(2)).to(dtype=kv.dtype).unsqueeze(-1) # [bsz, num_heads, 1, ]
            recent_kv_all_heavy = torch.sum(mask * recent_kv_score_tomerge[0, ...].unsqueeze(2), dim=3)
            recent_kv_all = torch.gather(recent_kv_all_heavy[..., 0], dim=2, index=idx_merged).unsqueeze(-1).unsqueeze(0)

            kv_heavy.scatter_(dim=3, index=idx_merged_exp,
                              src=((recent_kv_score_merged * kv_merged) / (recent_kv_score_merged + recent_kv_all)))
            kv_heavy.scatter_add_(dim=3, index=idx_merged_exp,
                                  src=((recent_kv_score_tomerge * kv_tomerge) / (recent_kv_score_merged + recent_kv_all)))

        # if sample_idx >= 2:
        # ###### end test time 1 ###################
        #     torch.cuda.synchronize()
        #     end_event_total.record()
        #     torch.cuda.synchronize()
        #     time = start_event_total.elapsed_time(end_event_total)
        #     global one_decode_time_list1
        #     global cal_decode_avgtime_list1
        #     one_decode_time_list1.append(time)
        #     if len(one_decode_time_list1) == 32:
        #         # print(f"======={len(cal_decode_avgtime_list1)}: {sum(one_decode_time_list1) / len(one_decode_time_list1)}====================")
        #         # print(one_decode_time_list1)
        #         avgtime1 = sum(one_decode_time_list1) / len(one_decode_time_list1)
        #         cal_decode_avgtime_list1.append(avgtime1)
        #
        #         if len(cal_decode_avgtime_list1) == 1:
        #             print(f'++++++++++++++++++++++++')
        #             print(len(one_decode_time_list1), one_decode_time_list1)
        #             print(f"avg prefilling time: {avgtime1} ms")
        #
        #         # if len(cal_decode_avgtime_list1) == 2:
        #         #     print(len(one_decode_time_list1), one_decode_time_list1)
        #
        #         if len(cal_decode_avgtime_list1) == 5:
        #             final_avgtime1 = sum(cal_decode_avgtime_list1[3:5]) / len(cal_decode_avgtime_list1[3:5])
        #             print(f'++++++++++++++++++++++++')
        #             print(f"avg decoding time: {final_avgtime1} ms")
        #             exit()
        #         one_decode_time_list1 = []
        #         ###### end test time 1 ###################



        # if sample_idx >= 2:
        #     ###### start test time 1 ###################
        #     start_event_total = torch.cuda.Event(enable_timing=True)
        #     end_event_total = torch.cuda.Event(enable_timing=True)
        #     torch.cuda.synchronize()
        #     start_event_total.record()
        #     ###### start test time 1 ###################

        # update pos_lut
        if prefilling:
            pos_lut = torch.zeros((bsz, num_heads, self.hh_size + self.expand_size), dtype=torch.int, device=kv.device)
            # all_idx = torch.arange(0, kv_len).view(1, 1, -1).expand(bsz, num_heads, -1).to(kv.device)
            # idx_heavy = all_idx[~mask_tomerge[..., 0]].view(bsz, num_heads, -1)
            # pos_lut.scatter_(dim=2, index=idx_heavy[:, :, 1:] - 1, src=torch.arange(1, self.hh_size + 1, device=kv.device,
            #                                   dtype=torch.int).view(1, 1, -1).expand(bsz, num_heads, -1))
            pos_lut.scatter_(dim=2, index=idx_heavy[:, :, 1:] - 1, src=torch.arange(1, self.hh_size + 1, device=kv.device,
                                                        dtype=torch.int).view(1, 1, -1).expand(bsz, num_heads, -1))
            pos_lut.scatter_(dim=2, index=idx_tomerge - 1, src=idx_merged.to(pos_lut.dtype))
        else:
            # assert  tomerge_size == 1
            mask1 = (pos_lut == idx_tomerge)
            pos_lut = torch.where(mask1, idx_merged, pos_lut)
            mask2 = (pos_lut > idx_tomerge)
            pos_lut = torch.where(mask2 & ~mask1, pos_lut * mask2 - torch.tensor(1), pos_lut)

        # if sample_idx >= 2:
        # ###### end test time 1 ###################
        #     torch.cuda.synchronize()
        #     end_event_total.record()
        #     torch.cuda.synchronize()
        #     time = start_event_total.elapsed_time(end_event_total)
        #     global one_decode_time_list1
        #     global cal_decode_avgtime_list1
        #     one_decode_time_list1.append(time)
        #     if len(one_decode_time_list1) == 32:
        #         # print(f"======={len(cal_decode_avgtime_list1)}: {sum(one_decode_time_list1) / len(one_decode_time_list1)}====================")
        #         # print(one_decode_time_list1)
        #         avgtime1 = sum(one_decode_time_list1) / len(one_decode_time_list1)
        #         cal_decode_avgtime_list1.append(avgtime1)
        #
        #         if len(cal_decode_avgtime_list1) == 1:
        #             print(f'++++++++++++++++++++++++')
        #             print(len(one_decode_time_list1), one_decode_time_list1)
        #             print(f"avg prefilling time: {avgtime1} ms")
        #
        #         # if len(cal_decode_avgtime_list1) == 2:
        #         #     print(len(one_decode_time_list1), one_decode_time_list1)
        #
        #         if len(cal_decode_avgtime_list1) == 5:
        #             final_avgtime1 = sum(cal_decode_avgtime_list1[3:5]) / len(cal_decode_avgtime_list1[3:5])
        #             print(f'++++++++++++++++++++++++')
        #             print(f"avg decoding time: {final_avgtime1} ms")
        #             exit()
        #         one_decode_time_list1 = []
        #         ###### end test time 1 ###################

        kv_heavy, pos_lut = self._remove_zero_class(kv_heavy, pos_lut)

        return kv_heavy, pos_lut

    def _kv_level_merge2(self, tomerge_size, kv, pos_lut, recent_kv_score, new_kv_score):
        _, bsz, num_heads, kv_len, head_dim = kv.shape
        prefilling = True if pos_lut is None else False

        if sample_idx >= 2:
            ###### start test time 1 ###################
            start_event_total = torch.cuda.Event(enable_timing=True)
            end_event_total = torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize()
            start_event_total.record()
            ###### start test time 1 ###################

        # # 只保留 kv_heavy
        # new_kv_score[:, :, 0] = torch.finfo(new_kv_score.dtype).max
        # idx_heavy = torch.topk(new_kv_score, k=self.hh_size+1, dim=-1, sorted=False)[1].sort(dim=-1)[0] # [bsz, num_heads, k]
        # k = self.hh_size + 1
        # all_indices = torch.arange(kv_len, dtype=idx_heavy.dtype, device=idx_heavy.device).expand(bsz, num_heads, -1)
        # mask = ~torch.isin(all_indices, idx_heavy)
        # idx_tomerge = all_indices[mask].view(bsz, num_heads, -1)
        # kv_heavy = torch.gather(kv, 3, idx_heavy.long().unsqueeze(0).unsqueeze(-1).expand(2, -1, -1, -1, head_dim))
        # kv_tomerge = torch.gather(kv, 3, idx_tomerge.long().unsqueeze(0).unsqueeze(-1).expand(2, -1, -1, -1, head_dim))

        # 这个非常快，只要0.2ms
        sorted_indices = torch.argsort(new_kv_score, dim=-1, descending=True)
        k = self.hh_size + 1
        idx_heavy = sorted_indices[..., :k].sort(dim=-1)[0]
        idx_tomerge = sorted_indices[..., k:].sort(dim=-1)[0]
        kv_heavy = torch.gather(kv, 3, idx_heavy.long().unsqueeze(0).unsqueeze(-1).expand(2, -1, -1, -1, head_dim))
        kv_tomerge = torch.gather(kv, 3, idx_tomerge.long().unsqueeze(0).unsqueeze(-1).expand(2, -1, -1, -1, head_dim))

        if sample_idx >= 2:
        ###### end test time 1 ###################
            torch.cuda.synchronize()
            end_event_total.record()
            torch.cuda.synchronize()
            time = start_event_total.elapsed_time(end_event_total)
            global one_decode_time_list1
            global cal_decode_avgtime_list1
            one_decode_time_list1.append(time)
            if len(one_decode_time_list1) == 32:
                # print(f"======={len(cal_decode_avgtime_list1)}: {sum(one_decode_time_list1) / len(one_decode_time_list1)}====================")
                # print(one_decode_time_list1)
                avgtime1 = sum(one_decode_time_list1) / len(one_decode_time_list1)
                cal_decode_avgtime_list1.append(avgtime1)

                if len(cal_decode_avgtime_list1) == 1:
                    print(f'++++++++++++++++++++++++')
                    print(len(one_decode_time_list1), one_decode_time_list1)
                    print(f"avg prefilling time: {avgtime1} ms")
                    exit()

                # if len(cal_decode_avgtime_list1) == 2:
                #     print(len(one_decode_time_list1), one_decode_time_list1)

                if len(cal_decode_avgtime_list1) == 5:
                    final_avgtime1 = sum(cal_decode_avgtime_list1[3:5]) / len(cal_decode_avgtime_list1[3:5])
                    print(f'++++++++++++++++++++++++')
                    print(f"avg decoding time: {final_avgtime1} ms")
                    exit()
                one_decode_time_list1 = []
                ###### end test time 1 ###################


        # 这种非常慢！
        # new_kv_score[:, :, 0] = torch.finfo(new_kv_score.dtype).max
        # idx_heavy = torch.topk(new_kv_score[:, :, :], k=self.hh_size + 1, dim=-1)[1].sort(dim=-1)[0].long()
        # mask_heavy = torch.zeros_like(kv[0, ..., 0], dtype=torch.bool, device=kv.device)
        # mask_heavy.scatter_(dim=2, index=idx_heavy,
        #                       src=torch.ones_like(idx_heavy, dtype=torch.bool, device=kv.device))
        # mask_heavy = mask_heavy.unsqueeze(-1).expand(-1, -1, -1, head_dim).unsqueeze(0).expand(2, -1, -1, -1, -1)
        # kv_heavy3 = kv[mask_heavy].view(2, bsz, num_heads, -1, head_dim)


        # idx_tomerge = torch.topk(-new_kv_score[:, :, 1:], k=tomerge_size, dim=-1)[1].sort(dim=-1)[0].long() + 1
        # mask_tomerge = torch.zeros_like(kv[0, ..., 0], dtype=torch.bool, device=kv.device)
        # mask_tomerge.scatter_(dim=2, index=idx_tomerge,
        #                       src=torch.ones_like(idx_tomerge, dtype=torch.bool, device=kv.device))
        # mask_tomerge = mask_tomerge.unsqueeze(-1).expand(-1, -1, -1, head_dim)
        #
        # kv_tomerge = kv[mask_tomerge.unsqueeze(0).expand(2, -1, -1, -1, -1)].view(2, bsz, num_heads, -1, head_dim)
        # recent_kv_score_tomerge = recent_kv_score[mask_tomerge[..., 0]].view(bsz, num_heads, -1, 1).unsqueeze(0)
        #
        # kv_heavy = kv[~mask_tomerge.unsqueeze(0).expand(2, -1, -1, -1, -1)].view(2, bsz, num_heads, -1, head_dim)
        # recent_kv_score_heavy = recent_kv_score[~mask_tomerge[..., 0]].view(bsz, num_heads, -1)
        #
        # # triton.testing.assert_close(kv_heavy2, kv_heavy) # 3.5%的差异，因为取topk和mink会因为精度有一定重叠


        keys_similarity = kv[0, ...] @ kv_heavy[0, ...].transpose(2, 3)
        values_similarity = ((kv[1, ...] / torch.norm(kv[1, ...], dim=-1, keepdim=True)) @
                             (kv_heavy[1, ...] / torch.norm(kv_heavy[1, ...], dim=-1, keepdim=True)).transpose(2, 3))
        values_similarity[..., 0] = 0
        max_kv_sim, idx_merged = torch.max(keys_similarity * values_similarity, dim=-1)
        if self.sim_thrd != 0:
            sim_mask = max_kv_sim <= self.sim_thrd  # [bsz, heads, tomerge_size]
            idx_merged[sim_mask] = 0




        # merge use mask and reduce sum
        mask = ( # [bsz, num_heads, kv_len, hh_size]
                idx_merged.unsqueeze(-1) == # [bsz, num_heads, kv_len, None]
                torch.arange(0+1, self.hh_size+1, device=idx_merged.device, dtype=idx_merged.dtype).unsqueeze(0).unsqueeze(0).unsqueeze(0) # [None, None, None, hh_size]
        ).to(kv.dtype)#.unsqueeze(0).unsqueeze(-1)
        # mask                                           [1, bsz, num_heads, kv_len, hh_size, 1]
        # kv.unsqueeze(-2)                               [2, bsz, num_heads, kv_len, 1,       hidden_dim]
        # score.unsqueeze(0).unsqueeze(-1).unsqueeze(-1) [1, bsz, num_heads, kv_len, 1,       1]
        # weighted_kv = mask * kv.unsqueeze(-2) * recent_kv_score.unsqueeze(0).unsqueeze(-1).unsqueeze(-1) # 这一句开销过大
        # weighted_score = mask * recent_kv_score.unsqueeze(0).unsqueeze(-1).unsqueeze(-1)
        # kv_heavy = torch.sum(weighted_kv, dim=3) / torch.sum(weighted_score, dim=3)

        weighted_score = (mask * recent_kv_score.unsqueeze(-1)).sum(dim=2)
        weighted_kv = ((mask.unsqueeze(0).unsqueeze(-1) * recent_kv_score.unsqueeze(0).unsqueeze(-1).unsqueeze(
            -1)) * kv.unsqueeze(-2)).sum(dim=3)
        kv_heavy = weighted_kv / weighted_score.unsqueeze(0).unsqueeze(-1)

        # idx_merged_exp = idx_merged.unsqueeze(0).unsqueeze(-1).expand(2, -1, -1, -1, head_dim)
        # print('=' * 100)
        # print(idx_merged.shape)
        # print(idx_merged[0, 0, :])
        # print(idx_merged[0, 1, :])
        # print(idx_merged.flatten())
        # print(idx_merged.flatten().shape)
        # kv_tomerge = torch.index_select(kv, dim=3, index=idx_merged.flatten()).view(2, bsz, num_heads, -1, head_dim)
        # recent_kv_score_tomerge = torch.index_select(recent_kv_score, dim=2, index=idx_merged.flatten()).view(
        #     bsz, num_heads, -1, 1).unsqueeze(0)
        # # 计算新的 merged 值
        # merged_kv = kv_tomerge / recent_kv_score_tomerge
        # # 使用 scatter_reduce 避免多次 gather+scatter
        # kv_heavy.scatter_reduce_(dim=3, index=idx_merged_exp, src=merged_kv, reduce="sum")

        # 这个太慢了
        # weighted_kv = torch.einsum('bhlk, pbhld, bhl -> p b h k d', mask, kv, recent_kv_score)
        # weighted_score = torch.einsum('bhlk, bhl -> b h k', mask, recent_kv_score)
        # kv_heavy = weighted_kv / weighted_score.unsqueeze(0).unsqueeze(-1)



        # update pos_lut
        if prefilling:
            pos_lut = idx_merged[:, :, 1:] - 1
        else: # 还没想
            assert  tomerge_size == 1
            idx_tomerge = torch.topk(-new_kv_score, k=1, dim=-1)[1].long()
            mask1 = (pos_lut == idx_tomerge)
            pos_lut = torch.where(mask1, idx_merged, pos_lut)
            mask2 = (pos_lut > idx_tomerge)
            pos_lut = torch.where(mask2 & ~mask1, pos_lut * mask2 - torch.tensor(1), pos_lut)

        return kv_heavy, pos_lut

    def _seq_level_prune(self, pos_lut, key_norm, new_score):
        if pos_lut is None:
            return pos_lut, key_norm

        bsz, num_heads, len = pos_lut.shape # [bsz, num_heads, seq_len]

        evict_num = self.glo_score.shape[2] - self.max_seq_len
        if evict_num > 0:
            idx_toevict = torch.topk(new_score[:, :, :-self.recent_size], k=len - evict_num, dim=-1)[1].sort(dim=-1)[0]

            stacked_scores = torch.stack((
                self.glo_score[:, :, :-self.recent_size],
                self.past_loc_score[:, :, :-self.recent_size],
                self.cur_loc_score[:, :, :-self.recent_size],
                pos_lut,
                key_norm[..., 0]
            ), dim=0)
            gathered_scores = torch.gather(stacked_scores, 3, idx_toevict.unsqueeze(0).expand(5, -1, -1, -1))
            self.glo_score = torch.cat((gathered_scores[0], self.glo_score[:, :, -self.recent_size:]), dim=-1)
            self.past_loc_score = torch.cat((gathered_scores[1], self.past_loc_score[:, :, -self.recent_size:]), dim=-1)
            self.cur_loc_score = torch.cat((gathered_scores[2], self.cur_loc_score[:, :, -self.recent_size:]), dim=-1)
            pos_lut = gathered_scores[3]
            key_norm = gathered_scores[4].unsqueeze(-1)

        return pos_lut, key_norm

    def _remove_zero_class(self, kv, pos_lut):
        kv = kv[:, :, :, 1:, :]
        pos_lut = pos_lut - 1
        return kv, pos_lut

    def _clean_scores(self):
        self.glo_score = None
        self.past_loc_score = None
        self.cur_loc_score = None
        self.cur_loc_num = 0


class MyAlgLlamaAttention_streaming(nn.Module):  # 这里是一个layer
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
        self.redo_pe = config.redo_pe
        self.model_name = config.model_name
        self.sim_thrd = config.sim_thrd
        if hasattr(config, 'protect_size'):
            self.protect_size = config.protect_size
        else:
            self.protect_size = 0
        if hasattr(config, 'recent_win'):
            self.recent_win = config.recent_win
        else:
            self.recent_win = 0

        self.hh_size = int(config.hh_size)
        self.recent_size = int(config.recent_size)
        self.cache_size = self.hh_size + self.recent_size
        self.max_seq_len = int(config.max_seq_len)
        self.protect_size = int(self.protect_size)
        self.pos_lut = None
        self.key_norm = None

        global init_decoding_layer
        self.init_decoding_layer = 32 - 1 - init_decoding_layer  # layer是倒序初始化的
        alloc_ratio = 1
        init_decoding_layer = (init_decoding_layer + 1) % 32

        self.kv_cache = MergeKVCache_LayerWise(
            hh_size=self.hh_size,
            recent_size=self.recent_size,
            max_seq_len=self.max_seq_len,
            sim_thrd=config.sim_thrd,
            protect_size=self.protect_size,
            recent_win=self.recent_win,
        )

        self.decoded_num = 0

        self._flash_attn_uses_top_left_mask = not is_flash_attn_greater_or_equal_2_10()
        self.is_causal = True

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

        global sample_idx, enter_times, decoding_times, decoding_layer
        # print('*' * 100, sample_idx, decoding_times, decoding_layer)
        if decoding_layer == 31:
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
        if past_key_values_length >= self.cache_size and self.pos_lut is not None:
            past_key_values_length = self.pos_lut.shape[-1] + self.recent_size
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
        )  # (tgt_len, tgt_len + past_key_values_length)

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
        # time2_start = time.time()
        # update key_states, value_states, past_key_value
        # if self.redo_pe:
        if past_key_values_length != 0:
            past_key_value_tuple = past_key_value[self.layer_idx]  # 设备不一致问题
            past_key_value_tuple = (past_key_value_tuple[0].to(key_states.device), past_key_value_tuple[1].to(key_states.device))
            # KV按照self.pos_lut展开
            if past_key_values_length >= self.cache_size and self.pos_lut is not None:
                # 用于past_key_values
                key_states_ = torch.cat((past_key_value_tuple[0], key_states), dim=2)
                value_states_ = torch.cat((past_key_value_tuple[1], value_states), dim=2)
                self.pos_lut = self.pos_lut + 1
                # 用于计算
                key_states = torch.cat((
                    self.key_norm * torch.gather(
                        torch.cat((torch.zeros_like(past_key_value_tuple[0][:, :, 0:1, :]), past_key_value_tuple[0][:, :, :-self.recent_size, :]), dim=2),
                        2, self.pos_lut.unsqueeze(-1).expand(-1, -1, -1, self.head_dim).long()),
                    past_key_value_tuple[0][:, :, -self.recent_size:, :],
                    key_states), dim=2)
                value_states = torch.cat((
                    torch.gather(
                        torch.cat((torch.zeros_like(past_key_value_tuple[1][:, :, 0:1, :]), past_key_value_tuple[1][:, :, :-self.recent_size, :]), dim=2),
                        2, self.pos_lut.unsqueeze(-1).expand(-1, -1, -1, self.head_dim).long()),
                    past_key_value_tuple[1][:, :, -self.recent_size:, :],
                    value_states), dim=2)
                self.pos_lut = self.pos_lut - 1
                past_key_value_tuple = (key_states_, value_states_) if use_cache else None

            else:
                key_states = torch.cat((past_key_value_tuple[0], key_states), dim=2)
                value_states = torch.cat((past_key_value_tuple[1], value_states), dim=2)
                past_key_value_tuple = (key_states, value_states) if use_cache else None
        else:
            past_key_value_tuple = (key_states, value_states) if use_cache else None
        # time2_end = time.time()
        # time2 = time2_end - time2_start



        # todo: 3) test pe, attn computation time
        # time3_start = time.time()
        if self.redo_pe:
            key_position_ids = torch.arange(kv_seq_len, device=position_ids.device).unsqueeze(0)  # 编码位置为0到kv_seq_len-1
            key_states = apply_rotary_pos_emb_single(key_states, cos, sin, key_position_ids)

        # repeat k/v heads if n_kv_heads < n_heads
        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)



        if past_key_values_length == 0: # prefilling
            # 现在不计算 attn_weights, 而是直接返回score
            query_states = query_states.transpose(1, 2)
            key_states = key_states.transpose(1, 2)
            value_states = value_states.transpose(1, 2)
            with torch.cuda.device(query_states.device):
                attn_output, attn_score = flash_attn_score_func_tk(query_states, key_states, value_states,
                                                                   None, True, None, 'glo&loc', self.recent_win)

            attn_score = (attn_score[0].to(query_states.dtype), attn_score[1].to(query_states.dtype))
            attn_weights = None
        else: # decoding # todo: decoding直接计算快，还是fa快？ -- 还不能用fa，因为有展开为0问题
            # 直接计算
            attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(self.head_dim)
            mask = ((value_states[..., 0:1] == 0) & (value_states[..., 1:2] == 0)).transpose(2, 3)
            mask = mask * torch.full_like(attn_weights, torch.finfo(attn_weights.dtype).min)
            attn_weights = attn_weights + mask
            attn_weights = attn_weights + attention_mask
            attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
            attn_score = (attn_weights[:, :, 0, :].clone(), attn_weights[:, :, 0, :].clone())

            attn_output = torch.matmul(attn_weights, value_states)
            if attn_output.size() != (bsz, self.num_heads, q_len, self.head_dim):
                raise ValueError(
                    f"`attn_output` should be of size {(bsz, self.num_heads, q_len, self.head_dim)}, but is"
                    f" {attn_output.size()}"
                )
            attn_output = attn_output.transpose(1, 2).contiguous()



        if use_cache:
            if self.num_key_value_groups != 1:
                attn_score = (attn_score[0][:, 0::self.num_key_value_groups, :], attn_score[1][:, 0::self.num_key_value_groups, :])
            past_key_value_tuple, self.pos_lut, self.key_norm = self.kv_cache(
                past_key_value_tuple, attn_score, self.pos_lut, self.key_norm)
            cache_kwargs = {"sin": sin, "cos": cos, 'set_seen_tokens': kv_seq_len}
            past_key_value.update(past_key_value_tuple[0], past_key_value_tuple[1], self.layer_idx, cache_kwargs)



        attn_output = attn_output.reshape(bsz, q_len, self.hidden_size).contiguous()
        attn_output = self.o_proj(attn_output)
        if not output_attentions:
            attn_weights = None

        # time3_end = time.time()
        # time3 = time3_end - time3_start

        # # 打开一个文件，将time1,2,3输出到文件
        # time_output_path = f'./outputs/time/MyAlg_time_analysis.txt'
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
            model._modules[name] = MyAlgLlamaAttention_streaming(config1, idx)
            print(
                f'idx: {idx}, hh_size: {config1.hh_size}, recent_size: {config1.recent_size}, assign_idx: {assign_idx}')
            idx = idx - 1

    return model