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
from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding, LlamaAttention, apply_rotary_pos_emb

__all__ = ['convert_kvcache_llama_cam', 'CAMLlamaAttention_streaming']


sample_idx = 0
enter_times = 0
decoding_times = 0
decoding_layer = 0


def local_cam_mask2(past_key_value,attn_weights,start_budget,recent_budget):
    key_states, value_states = past_key_value

    seq_length = attn_weights.shape[-1]
    padding_length = 0
    # merge_budget = math.ceil(recent_budget/2)
    merge_budget = recent_budget
    for token_index in range(start_budget + padding_length + recent_budget, seq_length):
        attn_score = torch.mean(attn_weights[:, :, :token_index, :token_index], dim=-2)
        mean_attn = torch.max(torch.cat((attn_score[0, :, :start_budget],
                       attn_score[0, :, token_index - recent_budget:token_index]), dim=-1), dim=-1)[0]
        merge_prob = attn_score[0, :, token_index - recent_budget] / mean_attn
        if torch.isnan(merge_prob).any(): merge_prob[torch.isnan(merge_prob)] = 0
        if torch.isinf(merge_prob).any(): merge_prob[torch.isnan(merge_prob)] = 1
        merge_mask = torch.bernoulli(merge_prob.clamp(min=0, max=1))
        score1 = value_states[:, :, token_index - recent_budget, ...].clone() * merge_mask.unsqueeze(-1) / merge_budget
        value_states[:, :, token_index - recent_budget + 1:token_index - recent_budget + merge_budget + 1,:] += score1.unsqueeze(2)

    key_states = torch.cat((key_states[..., :start_budget, :], key_states[..., -recent_budget:, :]), dim=-2)
    value_states = torch.cat((value_states[..., :start_budget, :], value_states[..., -recent_budget:, :]), dim=-2)
    return (key_states, value_states)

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


class CAMKVCache_LayerWise:
    def __init__(
        self,
        sink_size=0,
        recent_size=512,
        k_seq_dim=2,
        v_seq_dim=2,
    ):
        # print(f"H2OKVCache-LayerWise: {hh_size}, {recent_size}")
        self.sink_size = sink_size
        self.recent_size = recent_size
        self.cache_size = sink_size + recent_size
        self.k_seq_dim = k_seq_dim
        self.v_seq_dim = v_seq_dim
        self.hh_score = None
        # print(f'cache budget: {self.cache_size} ({self.hh_size} + {self.recent_size})')

    def _local_cam_mask(self, value_states,attn_score,start_budget,recent_budget):
        # merge_budget = 32
        merge_budget = recent_budget
        #(1,nhead,k-token-1)
        token_index = attn_score.shape[-1]
        attn_score = attn_score.squeeze(0).squeeze(1)
        # mean_attn=torch.mean(attn_score[:,token_index-recent_budget+2:token_index+1],dim=-1)
        mean_attn=torch.mean(attn_score[:,token_index-recent_budget:], dim=-1)
        # merge_prob=attn_score[:,token_index-recent_budget+1]/mean_attn
        merge_prob=attn_score[:,token_index-recent_budget-1]/mean_attn
        if torch.isnan(merge_prob).any(): merge_prob[torch.isnan(merge_prob)] = 0
        if torch.isinf(merge_prob).any(): merge_prob[torch.isnan(merge_prob)] = 1
        merge_mask = torch.bernoulli(merge_prob.clamp(min=0,max=1))
        # score1=value_states[:,:,token_index-recent_budget+1,...].clone()*merge_mask.unsqueeze(-1)/merge_budget
        score1=value_states[:,:,token_index-recent_budget-1,...].clone()*merge_mask.unsqueeze(-1)/merge_budget
        # value_states[:,:,token_index-recent_budget+2:token_index-recent_budget+merge_budget+2,:]+=score1.unsqueeze(2)
        value_states[:,:,token_index-recent_budget:,:]+=score1.unsqueeze(2)

        return value_states

    def _local_cam_mask_ori(self, past_key_value, attn_score, start_budget, recent_budget):
        key_states, value_states = past_key_value

        merge_budget = 16
        # (1,nhead,k-token-1)
        token_index = attn_score.shape[-1]
        attn_score = attn_score.squeeze(0).squeeze(1)
        mean_attn = torch.mean(attn_score[:, token_index - recent_budget + 2:token_index + 1], dim=-1)
        merge_prob = attn_score[:, token_index - recent_budget + 1] / mean_attn
        if torch.isnan(merge_prob).any(): merge_prob[torch.isnan(merge_prob)] = 0
        if torch.isinf(merge_prob).any(): merge_prob[torch.isinf(merge_prob)] = 1
        merge_mask = torch.bernoulli(merge_prob.clamp(min=0, max=1))
        score1 = value_states[:, :, token_index - recent_budget + 1, ...].clone() * merge_mask.unsqueeze(
            -1) / merge_budget
        value_states[:, :, token_index - recent_budget + 2:token_index - recent_budget + merge_budget + 2, :] += score1.unsqueeze(2)

        key_states = torch.cat((key_states[..., :start_budget, :], key_states[..., -recent_budget:, :]), dim=-2)
        value_states = torch.cat((value_states[..., :start_budget, :], value_states[..., -recent_budget:, :]), dim=-2)
        return (key_states, value_states)

    def _local_cam_mask_ori_streaming(self, past_key_value, attn_score, start_budget, recent_budget):
        key_states, value_states = past_key_value
        start = start_budget + 1

        merge_num = 16
        # merge_num = recent_budget
        # merge_prob = accum_attn[..., start-1]/torch.max(accum_attn[..., start+merge_num:start+merge_num+merge_num], dim=-1)[0]
        merge_prob = attn_score[..., start - 1] / torch.mean(attn_score[..., start:start + merge_num], dim=-1)
        # merge_prob = attn_weights[...,start-1]/torch.mean(attn_weights[...,start:start+merge_num], dim=-1)
        if torch.isnan(merge_prob).any(): merge_prob[torch.isnan(merge_prob)] = 0
        if torch.isinf(merge_prob).any(): merge_prob[torch.isinf(merge_prob)] = 1
        merge_mask = torch.bernoulli(merge_prob.clamp(min=0, max=1))
        to_merge = value_states[:, :, start - 1, ...] * merge_mask / merge_num
        # x[:,:,start+merge_num:start+merge_num+merge_num, ...] += to_merge.unsqueeze(2)
        value_states[:, :, start:start + merge_num, ...] += to_merge.unsqueeze(2)

        # attn_score = torch.cat([attn_score[..., :start - 1], attn_score[..., start:]], dim=-1)

        key_states = torch.cat((key_states[..., :start_budget, :], key_states[..., -recent_budget:, :]), dim=-2)
        value_states = torch.cat((value_states[..., :start_budget, :], value_states[..., -recent_budget:, :]), dim=-2)
        return (key_states, value_states)

    def __call__(self, past_key_values, attn_score_cache):

        self._update_hh_score(attn_score_cache) # 根据attention score更新hh score

        # assert past_key_values is not None
        if past_key_values is None:
            return None
        seq_len = past_key_values[0].size(self.k_seq_dim) # k的长度就是seq_len
        # print(f'seq_len: {seq_len}') # 1
        if seq_len <= self.cache_size: # 如果没超过 cache size，就直接返回。这里cache size=local_window + hh
            return past_key_values

        # past_key_values = self._local_cam_mask_ori(past_key_values, attn_score_cache, self.sink_size, self.recent_size)  # 这里再调一下

        # past_key_values = local_cam_mask2(past_key_values, self.hh_score.unsqueeze(1).unsqueeze(0), self.sink_size, self.recent_size) # 这里再调一下

        # key_states = torch.cat((key_states[:, :, :self.sink_size, :],
        #                         key_states[:, :, -self.recent_size:, :]), dim=2)
        # value_states = torch.cat((value_states[:, :, :self.sink_size, :],
        #                           value_states[:, :, -self.recent_size:, :]), dim=2)

        past_key_values = self._local_cam_mask_ori_streaming(past_key_values, self.hh_score, self.sink_size, self.recent_size)
        self.hh_score = torch.cat((self.hh_score[:, :self.sink_size],
                                   self.hh_score[:, -self.recent_size:]), dim=1)

        # return (key_states, value_states)
        return past_key_values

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


class CAMLlamaAttention_streaming(nn.Module):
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
        self.start_size = config.sink_size
        self.recent_size = config.recent_size
        self.cache_size = self.start_size + self.recent_size

        self.kv_cache = CAMKVCache_LayerWise(
            sink_size=config.sink_size,
            recent_size=config.recent_size,
            k_seq_dim=2,
            v_seq_dim=2,
        )

        self.decoded_num = 0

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
        past_key_value: Optional[Tuple[torch.Tensor]] = None,
        output_attentions: bool = False,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:

        bsz, q_len, _ = hidden_states.size()

        global enter_times, decoding_times, decoding_layer
        decoding_times += enter_times // 32
        enter_times = enter_times % 32
        decoding_layer = enter_times
        enter_times += 1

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
        past_key_values_length = past_key_value[0].shape[-2] if past_key_value is not None else 0
        attention_mask = _make_causal_mask(
            bsz=bsz,
            tgt_len=q_len,
            past_key_values_length=past_key_values_length,
            dtype=query_states.dtype,
            device=query_states.device,
        ) # (tgt_len, tgt_len + past_key_values_length)

        seq_len = key_states.shape[-2] # seq_len修改
        kv_seq_len = key_states.shape[-2]
        if past_key_value is not None:
            seq_len = seq_len + self.decoded_num
            kv_seq_len += past_key_values_length
        self.decoded_num = self.decoded_num + key_states.shape[-2]

        ### Shift Pos: query pos is min(cache_size, idx)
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
        if past_key_value is not None:
            # reuse k, v, self_attention
            key_states = torch.cat([past_key_value[0], key_states], dim=2)
            value_states = torch.cat([past_key_value[1], value_states], dim=2)

        past_key_value = (key_states, value_states) if use_cache else None
        # time2_end = time.time()
        # time2 = time2_end - time2_start

        # todo: 3) test pe, attn computation time
        # time3_start = time.time()
        ### Shift Pos: key pos is the pos in cache (Rolling KV Cache and using relative pos emb)
        if self.redo_pe:
            # 找到那些等于0的
            # mask = (key_states[..., 0:1] == 0)
            # cos = cos * mask
            # sin = sin * mask
            key_position_ids = torch.arange(kv_seq_len, device=position_ids.device).unsqueeze(0) # 编码位置为0到kv_seq_len-1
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
            attn_weights = torch.max(attn_weights, torch.tensor(torch.finfo(attn_weights.dtype).min))

        # upcast attention to fp32
        attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(
            query_states.dtype
        )

        # todo: 1) test time for self.kv_cache
        # time1_start = time.time()
        past_key_value = self.kv_cache(past_key_value, attn_weights.detach().clone()[:, 0::self.num_key_value_groups, :, :])
        # time1_end = time.time()
        # time1 = time1_end - time1_start

        attn_output = torch.matmul(attn_weights, value_states)

        # if use_cache:
        #     past_key_value = local_cam_mask2(past_key_value, attn_weights, self.start_size, self.recent_size)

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

        # time3_end = time.time()
        # time3 = time3_end - time3_start

        # 打开一个文件，将time1,2,3输出到文件
        # time_output_path = f'./outputs/time/H2O_time_analysis.txt'
        # if not os.path.exists(os.path.dirname(time_output_path)):
        #     os.makedirs(os.path.dirname(time_output_path))
        # with open(time_output_path, "a") as f:
        #     f.write(f"{time1}, {time2}, {time3}\n")

        if not output_attentions:
            attn_weights = None

        return attn_output, attn_weights, past_key_value

idx = 31
def convert_kvcache_llama_cam(model, config, assign_idx=None):

    global idx
    for name, module in reversed(model._modules.items()):

        if len(list(module.children())) > 0:
            model._modules[name] = convert_kvcache_llama_cam(module, config, assign_idx)

        if isinstance(module, LlamaAttention):
            # model._modules[name] = LlamaAttention_heavy_hitter(config)
            config1 = copy.deepcopy(config)
            # if assign_idx != None and idx != assign_idx: # 只有指定层设置有cache budget，按照H2O进行压缩
            if assign_idx != None and idx == assign_idx: # 只有指定层设置没有cache budget，不按照H2O进行压缩
                # config1.sink_size = 0 # sink_size 不做处理
                config1.recent_size = 10000
            model._modules[name] = CAMLlamaAttention_streaming(config1)
            print(f'idx: {idx}, recent_size: {config1.recent_size}, assign_idx: {assign_idx}')
            idx = idx - 1

    return model
