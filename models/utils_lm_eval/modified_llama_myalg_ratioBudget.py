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
from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding, LlamaAttention, apply_rotary_pos_emb, \
    LlamaLinearScalingRotaryEmbedding, LlamaDynamicNTKScalingRotaryEmbedding

import torch.utils.checkpoint

from transformers.models.llama.modeling_llama import (
    LlamaAttention,
    rotate_half,
    apply_rotary_pos_emb,
    repeat_kv,
)
import types


__all__ = ['convert_kvcache_llama_MyAlg', 'LlamaAttention_MyAlg']

def convert_kvcache_llama_MyAlg(model, config):

    for name, module in reversed(model._modules.items()):

        if len(list(module.children())) > 0:
            model._modules[name] = convert_kvcache_llama_MyAlg(module, config)

        if isinstance(module, LlamaAttention):
            model._modules[name] = LlamaAttention_MyAlg(config)

    return model

def apply_rotary_pos_emb_single(x, cos, sin, position_ids):
    # The first two dimensions of cos and sin are always 1, so we can `squeeze` them.
    cos = cos.squeeze(1).squeeze(0)  # [seq_len, dim]
    sin = sin.squeeze(1).squeeze(0)  # [seq_len, dim]
    cos = cos[position_ids].unsqueeze(1)  # [bs, 1, seq_len, dim]
    sin = sin[position_ids].unsqueeze(1)  # [bs, 1, seq_len, dim]
    x_embed = (x * cos) + (rotate_half(x) * sin)
    return x_embed


def top_k_keep_order(matrix, k):
    result = []
    for row in matrix:
        # 将每行的值及其索引组成元组列表
        row_with_index = [(val, idx) for idx, val in enumerate(row)]
        # 按值对元组列表进行排序
        sorted_row = sorted(row_with_index, key=lambda x: x[0], reverse=True)
        # 取出排序后的前k个元素
        top_k_sorted = sorted_row[:k]
        # 按原始索引排序
        top_k_sorted.sort(key=lambda x: x[1])
        # 仅保留值
        top_k_values = [val for val, _ in top_k_sorted]
        result.append(top_k_values)
    return torch.tensor(result).to(matrix.device)

def tensor_evict_id_minus1(matrix, id):
    if id == 0:
        matrix[..., :-1] = matrix[..., 1:]
    else:
        matrix[..., :-1] = torch.cat([matrix[..., :id-1], matrix[..., id:]], 1)
    return matrix

def tensor_evict_id_minus2(matrix, id):
    if id == 0:
        matrix[..., :-1, :] = matrix[..., 1:, :]
    else:
        matrix[..., :-1, :] = torch.cat([matrix[..., :id - 1, :], matrix[..., id:, :]], 1)
    return matrix

class LlamaAttention_MyAlg(nn.Module):
    def __init__(self, config: LlamaConfig):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = config.hidden_size // self.num_heads
        self.num_key_value_heads = config.num_key_value_heads  # GQA
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads  # GQA
        self.max_position_embeddings = config.max_position_embeddings

        if (self.head_dim * self.num_heads) != self.hidden_size:
            raise ValueError(
                f"hidden_size must be divisible by num_heads (got `hidden_size`: {self.hidden_size}"
                f" and `num_heads`: {self.num_heads})."
            )

        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)
        self._init_rope()  # 这里和原来代码、attention+sink保持一致，方便后面重新做位置编码

        # -----------额外的参数--------------
        # config传入的参数
        self.heavy_budget_ratio = config.heavy_ratio
        self.recent_budget_ratio = config.recent_ratio
        self.unimp_thrd = config.unimp_thrd
        self.sim_thrd = config.sim_thrd
        # 可以计算的budget
        self.heavy_budget = None
        self.recent_budget = None
        self.cache_budget = None
        self.heavy_budget_per_head = None
        self.recent_budget_per_head = None
        self.cache_budget_per_head = None
        # 每个attention需要的内部存储结构
        self.unimp_scoreboard = None
        self.kv_lens = None
        # 记录项
        self.input_length = []
        self.cache_budget_records = []

    def _reset_masks(self):
        self.attention_masks_next = None
        self.heavy_budget = None
        self.recent_budget = None
        self.cache_budget = None
        self.previous_scores = None

    def _init_rope(self):
        if self.config.rope_scaling is None:
            self.rotary_emb = LlamaRotaryEmbedding(self.head_dim, max_position_embeddings=self.max_position_embeddings)
        else:
            scaling_type = self.config.rope_scaling["type"]
            scaling_factor = self.config.rope_scaling["factor"]
            if scaling_type == "linear":
                self.rotary_emb = LlamaLinearScalingRotaryEmbedding(
                    self.head_dim, max_position_embeddings=self.max_position_embeddings, scaling_factor=scaling_factor
                )
            elif scaling_type == "dynamic":
                self.rotary_emb = LlamaDynamicNTKScalingRotaryEmbedding(
                    self.head_dim, max_position_embeddings=self.max_position_embeddings, scaling_factor=scaling_factor
                )
            else:
                raise ValueError(f"Unknown RoPE scaling type {scaling_type}")

    def _shape(self, tensor: torch.Tensor, seq_len: int, bsz: int):
        return tensor.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2).contiguous()

    def forward(
            self,
            hidden_states: torch.Tensor,
            attention_mask: Optional[torch.Tensor] = None,
            position_ids: Optional[torch.LongTensor] = None,
            past_key_value: Optional[Tuple[torch.Tensor]] = None,  # 这里最好不要改
            output_attentions: bool = False,
            use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
        bsz, q_len, _ = hidden_states.size()

        # 对hidden_states做QKV映射
        if self.config.pretraining_tp > 1:  # 预训练过程中使用的线程数（或称为并行化因子）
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
            query_states = self.q_proj(hidden_states)  # 除了最初的prompt，此后都是一个token一个token的处理
            key_states = self.k_proj(hidden_states)  # 这里q、k、v都是对单个token进行处理
            value_states = self.v_proj(hidden_states)


        # QKV变换形状
        query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        # (bsz, q_len, heads, head_dim)
        # q_len, q的长度(初始为prompt长度 or 后续为1)

        # 更新kv序列长度：当前长度+过去长度
        kv_seq_len = key_states.shape[-2]
        if past_key_value is not None:
            kv_seq_len += past_key_value[0].shape[-2]

        # 对q做位置编码
        cos, sin = self.rotary_emb(value_states, seq_len=kv_seq_len)
        query_states = apply_rotary_pos_emb_single(query_states, cos, sin, position_ids)
        # 这里 position_ids = torch.arange(past_key_values_length, seq_length + past_key_values_length)

        # 合并kv，更新kv
        if past_key_value is not None:  # reuse k, v, self_attention. KV要和此前的KV合并
            key_states = torch.cat([past_key_value[0], key_states], dim=2)
            value_states = torch.cat([past_key_value[1], value_states], dim=2)
            # TODO: 在这里更新kv应该不太合适吧，在kv管理完成后再更更新

        # 对k做位置编码
        key_position_ids = torch.arange(kv_seq_len, device=position_ids.device).unsqueeze(0)
        key_states = apply_rotary_pos_emb_single(key_states, cos, sin, key_position_ids)  # 对K cache重新做位置编码

        # repeat k/v heads if n_kv_heads < n_heads (GQA)
        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)

        attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(self.head_dim)
        # query_states: (bsz, num_heads, q_len, head_dim)
        # key_states:   (bsz, num_heads, kv_seq_len, head_dim).transpose(2, 3)
        # attn_weights: (bsz, num_heads, q_len, kv_seq_len)

        if attn_weights.size() != (bsz, self.num_heads, q_len, kv_seq_len):
            raise ValueError(
                f"Attention weights should be of size {(bsz, self.num_heads, q_len, kv_seq_len)}, but is"
                f" {attn_weights.size()}"
            )

        if attention_mask is not None:  # 这个不知道是怎么用的
            if attention_mask.size() != (bsz, 1, q_len, kv_seq_len):
                raise ValueError(
                    f"Attention mask should be of size {(bsz, 1, q_len, kv_seq_len)}, but is {attention_mask.size()}"
                )
            attn_weights = attn_weights + attention_mask

        # softmax: upcast attention to fp32.  Flash Attention 优化的就是这里
        attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
        attn_output = torch.matmul(attn_weights, value_states)

        if attn_output.size() != (bsz, self.num_heads, q_len, self.head_dim):
            raise ValueError(
                f"`attn_output` should be of size {(bsz, self.num_heads, q_len, self.head_dim)}, but is"
                f" {attn_output.size()}"
            )

        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.reshape(bsz, q_len, self.hidden_size)

        if self.config.pretraining_tp > 1:
            attn_output = attn_output.split(self.hidden_size // self.config.pretraining_tp, dim=2)
            o_proj_slices = self.o_proj.weight.split(self.hidden_size // self.config.pretraining_tp, dim=1)
            attn_output = sum([F.linear(attn_output[i], o_proj_slices[i]) for i in range(self.config.pretraining_tp)])
        else:
            attn_output = self.o_proj(attn_output)

        # =============== kv管理的实现 =========================
        if self.unimp_scoreboard == None:
            # cache budget
            self.heavy_budget = int(self.heavy_budget_ratio * attn_weights.shape[-1])
            self.recent_budget = int(self.recent_budget_ratio * attn_weights.shape[-1])
            self.cache_budget = self.heavy_budget + self.recent_budget
            self.heavy_budget_per_head = self.heavy_budget // self.num_heads
            self.recent_budget_per_head = self.recent_budget // self.num_heads
            self.cache_budget_per_head = self.cache_budget // self.num_heads
            # attention内部存储结构
            self.unimp_scoreboard = torch.zeros((self.num_heads, self.cache_budget_per_head), dtype=torch.int)
            self.kv_lens = torch.zeros((self.num_heads, 1), dtype=torch.int)
            # 记录项
            self.cache_budget_records.append(self.cache_budget)
            self.input_length.append(attn_weights.shape[-1])

            # 初始不做替换
            # 如果unimp超过最大长度(self.cache_budget_per_head)，就选择top-K个
            # 用H2O定义的ratio，肯定会超过，这里直接取top-K个, TODO: 改成其他方法
            self.unimp_scoreboard[:, :-1] = torch.where(
                top_k_keep_order(attn_weights.mean(0).mean(1), self.cache_budget_per_head - 1) > self.unimp_thrd,
                torch.tensor(0, dtype=torch.int), torch.tensor(1, dtype=torch.int))
        else:
            # 待决策token
            decision_token_id = self.heavy_budget - 1

            # importance # todo: 也许改成分数更好
            unimp = torch.where(attn_weights.mean(0).mean(1) > self.unimp_thrd,
                                torch.tensor(0, dtype=torch.int), torch.tensor(1, dtype=torch.int))
            self.unimp_scoreboard = unimp + self.unimp_scoreboard

            # similarity
            sim = torch.matmul(key_states[:, :, decision_token_id, :], key_states.transpose(2, 3))
            sim[:, :, :, decision_token_id] = torch.finfo(sim.dtype).min
            max_sim, max_sim_idx = torch.max(sim, dim=-1)

            for head in range(self.num_heads):
                # 衡量 importance
                if self.unimp_scoreboard[decision_token_id] < self.unimp_thrd:
                    # (1) prune
                    self.unimp_scoreboard[:, :-1] = tensor_evict_id_minus1(self.unimp_scoreboard, decision_token_id)
                    key_states[:, head, :, :] = tensor_evict_id_minus2(key_states[:, head, :, :], decision_token_id)
                    value_states[:, head, :, :] = tensor_evict_id_minus2(value_states[:, head, :, :], decision_token_id)
                else:
                    # 衡量similarity，已知bsz=1
                    if max_sim[0, head, 0] > self.sim_thrd:
                        # (2) merge
                        m1 = min(decision_token_id, max_sim_idx)
                        m2 = max(decision_token_id, max_sim_idx)
                        key_states[:, head, m2, :] = key_states[:, head, m2, :] + key_states[:, head, m1, :]
                        value_states[:, head, m2, :] = (value_states[:, head, m2, :] + value_states[:, head, m1, :]) / 2
                        key_states[:, head, m1, :] = 0
                        value_states[:, head, m1, :] = 0
                    else:
                        # (3) replace，找到最不重要的token进行替换
                        min_imp, min_imp_idx = torch.max(self.unimp_scoreboard[head,:], dim=-1)
                        key_states[:, head, :, :] = tensor_evict_id_minus2(key_states[:, head, :, :], min_imp_idx)
                        value_states[:, head, :, :] = tensor_evict_id_minus2(value_states[:, head, :, :], min_imp_idx)

        # update kv cache
        past_key_value = (key_states, value_states) if use_cache else None


        if not output_attentions:
            attn_weights = None

        return attn_output, attn_weights, past_key_value