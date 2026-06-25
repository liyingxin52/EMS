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
from torch.cuda.amp import autocast
from torch.nn import BCEWithLogitsLoss, CrossEntropyLoss, MSELoss

from transformers.models.llama.configuration_llama import LlamaConfig
from transformers.utils import is_flash_attn_2_available, is_flash_attn_greater_or_equal_2_10
from transformers.cache_utils import Cache, DynamicCache
if is_flash_attn_2_available():
    from flash_attn import flash_attn_func, flash_attn_varlen_func
    from flash_attn.bert_padding import index_first_axis, pad_input, unpad_input  # noqa
from transformers.utils import is_flash_attn_greater_or_equal_2_10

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

def get_layer_alloc(layer_idx, heavy_layer_ratio=4, heavy_layer_num=3, layer_num=32):
    one_layer_alloc = layer_num / (layer_num + heavy_layer_num * (heavy_layer_ratio - 1))
    if layer_idx < heavy_layer_num:
        return heavy_layer_ratio * one_layer_alloc
    else:
        return one_layer_alloc

class MergeKVCache_LayerWise:
    def __init__(
            self,
            sink_size=0,
            hh_size=128,
            recent_size=128,
            max_seq_len=1000,
            sim_thrd=0,
            class_sel=1,
            k_merge_sel=1,
            v_merge_sel=3,
            protect_size=0,
            recent_win=32,
            kernel_size=7,
            pooling='mean',
            v_only_prune=False,
            k_seq_dim=2,
            v_seq_dim=2,
    ):
        # print(f"H2OKVCache-LayerWise: {hh_size}, {recent_size}")
        self.sink_size = sink_size
        self.hh_size = hh_size
        self.recent_size = recent_size
        self.cache_size = sink_size + hh_size + recent_size  # not consider sink here
        self.sim_thrd = sim_thrd
        self.class_sel = class_sel
        self.k_merge_sel = k_merge_sel
        self.v_merge_sel = v_merge_sel
        self.protect_size = protect_size
        self.recent_win = recent_win
        self.v_only_prune = v_only_prune
        self.max_seq_len = max_seq_len
        self.expand_size = self.max_seq_len - self.cache_size
        self.k_seq_dim = k_seq_dim
        self.v_seq_dim = v_seq_dim
        self.seq_score = None
        self.seq_score_times = None
        self.past_recent_score = None
        self.past_recent_score_times = None
        self.cur_recent_score = None
        self.cur_recent_score_times = None
        self.recent_acc_num = None
        self.kernel_size = kernel_size
        self.pooling = pooling
        self.N_merge = None

    def _update_seq_score(self, attn_score_cache):
        # update seq_score

        bsz, num_heads, num_new_tokens, seq_len = attn_score_cache.shape

        if self.seq_score is None:
            # 只有超过了cachebudget才需要计算self.past_recent_score
            if seq_len > self.cache_size:
                recent_win = self.recent_win
                self.past_recent_score = attn_score_cache[:, :, -recent_win:, :].sum(2) # add new
                mask = torch.tril(torch.ones((recent_win, seq_len), dtype=torch.int), diagonal=seq_len-recent_win)
                self.past_recent_score_times = torch.sum(mask, dim=0).repeat(bsz, num_heads, 1).to(
                    self.past_recent_score.device)

                self.cur_recent_score = torch.zeros_like(self.past_recent_score)
                self.cur_recent_score_times = torch.zeros_like(self.past_recent_score_times)
                self.recent_acc_num = 0

            former_win = self.hh_size + self.expand_size
            recent_win = self.recent_size

            if self.class_sel == 1: # global attn score
                # self.seq_score = attn_score_cache.sum(2)  # 在q_len维度求和
                self.seq_score = attn_score_cache[:, :, :, :].sum(2)  # 在q_len维度求和
                self.seq_score_times = torch.arange(num_new_tokens, 0, -1).repeat(bsz, num_heads, 1).to(self.seq_score.device)
            elif self.class_sel == 2: # former attn score
                self.seq_score = attn_score_cache[:, :, :former_win, :].sum(2)
                mask = torch.tril(torch.ones(seq_len,seq_len), diagonal=0).to(self.seq_score.dtype)
                self.seq_score_times = torch.sum(mask[:former_win, :], dim=0).repeat(bsz, num_heads, 1).to(self.seq_score.device)
            elif self.class_sel == 3: # recent attn score
                recent_win = self.recent_win
                self.seq_score = attn_score_cache[:, :, -recent_win:, :].sum(2)
                mask = torch.tril(torch.ones(seq_len, seq_len), diagonal=0).to(self.seq_score.dtype)
                self.seq_score_times = torch.sum(mask[-recent_win:, :], dim=0).repeat(bsz, num_heads, 1).to(self.seq_score.device)
            elif self.class_sel == 4: # former + recent attn score
                former_win = self.hh_size
                # ratio = former_win / recent_win
                ratio = 1
                self.seq_score = torch.cat((attn_score_cache[:, :, :former_win, :] / ratio,
                                            attn_score_cache[:, :, -recent_win:, :]), dim=2).sum(2)
                mask = torch.tril(torch.ones(seq_len, seq_len), diagonal=0).to(self.seq_score.dtype)
                self.seq_score_times = torch.sum(torch.cat((mask[:former_win, :], mask[-recent_win:, :]), dim=0),
                                                 dim=0).repeat(bsz, num_heads, 1).to(self.seq_score.device)
            elif self.class_sel == 5:
                former_win = self.recent_win
                ratio = former_win / recent_win
                # ratio = 1
                self.seq_score = torch.cat((attn_score_cache[:, :, :former_win, :] / ratio,
                                            attn_score_cache[:, :, -recent_win:, :]), dim=2).sum(2)
                mask = torch.tril(torch.ones(seq_len, seq_len), diagonal=0).to(self.seq_score.dtype)
                self.seq_score_times = torch.sum(torch.cat((mask[:former_win, :], mask[-recent_win:, :]), dim=0),
                                                 dim=0).repeat(bsz, num_heads, 1).to(self.seq_score.device)

                # # former/2 + recent/2 attn score
                # # former_win = recent_win
                # ratio = former_win / recent_win
                # # self.seq_score = torch.cat((attn_score_cache[:, :, :former_win, :] / ratio,
                # #                             attn_score_cache[:, :, -recent_win:, :]), dim=2).sum(2)
                # # self.seq_score[..., :former_win] = self.seq_score[..., :former_win] / 2
                # self.seq_score = torch.max(attn_score_cache[:, :, :former_win, :].sum(2) / ratio,
                #                            attn_score_cache[:, :, -recent_win:, :].sum(2))
                # mask = torch.tril(torch.ones(seq_len, seq_len), diagonal=0).to(self.seq_score.dtype)
                self.seq_score_times = torch.sum(mask[-recent_win:, :], dim=0).repeat(bsz, num_heads, 1).to(self.seq_score.device)
            elif self.class_sel == 6:
                # kernel_size = 7
                # self.recent_seq_score = F.avg_pool1d(self.recent_seq_score, kernel_size=kernel_size, padding=kernel_size//2, stride=1)
                self.seq_score = attn_score_cache[:, :, :, :].sum(2)  # 在q_len维度求和
                # self.seq_score_times = torch.arange(num_new_tokens, 0, -1).repeat(bsz, num_heads, 1).to(self.seq_score.device)
                mask = torch.tril(torch.ones((num_new_tokens, seq_len), dtype=torch.int), diagonal=seq_len-num_new_tokens)
                self.seq_score_times = torch.sum(mask, dim=0).repeat(bsz, num_heads, 1).to(self.seq_score.device)

                # self.seq_score = attn_score_cache[:, :, :, :].sum(2)
                # mask = torch.tril(torch.ones(seq_len, seq_len), diagonal=0).to(self.seq_score.dtype)
                # self.seq_score_times = torch.sum(mask[:former_win, :], dim=0).repeat(bsz, num_heads, 1).to(self.seq_score.device)
                # self.seq_score[:, :, recent_win:] = 0
                # self.seq_score_times[:, :, recent_win:] = 0
            elif self.class_sel == 7:
                recent_win = self.recent_win
                self.seq_score = attn_score_cache[:, :, -recent_win:, :].sum(2) # [bsz, heads, seq_len]
                # 取一个最大池化
                def mean_pool(x, step=7):
                    hs = (step - 1) // 2
                    bsz, heads, seq_len = x.shape
                    y = torch.zeros((bsz, heads, step, seq_len+step-1), device=x.device, dtype=x.dtype)
                    for i in range(step):
                        y[:, :, i, i:i+seq_len] = x
                    y = torch.mean(y, dim=2)
                    y = y[:, :, hs:-hs]
                    return y
                self.seq_score = mean_pool(self.seq_score)
                mask = torch.tril(torch.ones(seq_len, seq_len), diagonal=0).to(self.seq_score.dtype)
                self.seq_score_times = torch.sum(mask[-recent_win:, :], dim=0).repeat(bsz, num_heads, 1).to(
                    self.seq_score.device)

            # 在此分析不同类中心选择方法选出的token分布, top-(hh+exp), top-(hh)
            def class_analysis(attn_score_cache):
                # 1
                seq_score1 = attn_score_cache[:, :, :, :].sum(2)  # [bsz, num_heads, seq_len]
                idx_keep1 = torch.topk(input=seq_score1[:, :, self.sink_size:-self.recent_size],
                                       k=self.hh_size + self.expand_size)[1].sort(dim=-1)[0] # [bsz, num_heads, hh_size + expand_size]
                mask_keep1 = torch.zeros_like(self.seq_score, dtype=torch.bool, device=self.seq_score.device)
                mask_keep1.scatter_(dim=2, index=idx_keep1, src=torch.ones_like(idx_keep1, dtype=torch.bool, device=self.seq_score.device))
                idx_heavy1 = torch.topk(input=seq_score1[:, :, self.sink_size:-self.recent_size],
                                        k=self.hh_size)[1].sort(dim=-1)[0] # [bsz, num_heads, hh_size]
                mask_heavy1 = torch.zeros_like(self.seq_score, dtype=torch.bool, device=self.seq_score.device)
                mask_heavy1.scatter_(dim=2, index=idx_heavy1, src=torch.ones_like(idx_heavy1, dtype=torch.bool, device=self.seq_score.device))
                mask_keep1 = torch.where(mask_keep1, seq_score1, mask_keep1)
                mask_heavy1 = torch.where(mask_heavy1, seq_score1, mask_heavy1)

                # 2
                seq_score2 = attn_score_cache[:, :, :former_win, :].sum(2)
                idx_keep2 = torch.topk(input=seq_score2[:, :, self.sink_size:-self.recent_size],
                                       k=self.hh_size + self.expand_size)[1].sort(dim=-1)[0]
                mask_keep2 = torch.zeros_like(self.seq_score, dtype=torch.bool, device=self.seq_score.device)
                mask_keep2.scatter_(dim=2, index=idx_keep2,
                                    src=torch.ones_like(idx_keep2, dtype=torch.bool, device=self.seq_score.device))
                idx_heavy2 = torch.topk(input=seq_score2[:, :, self.sink_size:-self.recent_size],
                                        k=self.hh_size)[1].sort(dim=-1)[0]
                mask_heavy2 = torch.zeros_like(self.seq_score, dtype=torch.bool, device=self.seq_score.device)
                mask_heavy2.scatter_(dim=2, index=idx_heavy2,
                                     src=torch.ones_like(idx_heavy2, dtype=torch.bool, device=self.seq_score.device))
                mask_keep2 = torch.where(mask_keep2, seq_score2, mask_keep2)
                mask_heavy2 = torch.where(mask_heavy2, seq_score2, mask_heavy2)

                # 3
                seq_score3 = attn_score_cache[:, :, -recent_win:, :].sum(2)
                idx_keep3 = torch.topk(input=seq_score3[:, :, self.sink_size:-self.recent_size],
                                       k=self.hh_size + self.expand_size)[1].sort(dim=-1)[0]
                mask_keep3 = torch.zeros_like(self.seq_score, dtype=torch.bool, device=self.seq_score.device)
                mask_keep3.scatter_(dim=2, index=idx_keep3,
                                    src=torch.ones_like(idx_keep3, dtype=torch.bool, device=self.seq_score.device))
                idx_heavy3 = torch.topk(input=seq_score3[:, :, self.sink_size:-self.recent_size],
                                        k=self.hh_size)[1].sort(dim=-1)[0]
                mask_heavy3 = torch.zeros_like(self.seq_score, dtype=torch.bool, device=self.seq_score.device)
                mask_heavy3.scatter_(dim=2, index=idx_heavy3,
                                     src=torch.ones_like(idx_heavy3, dtype=torch.bool, device=self.seq_score.device))
                mask_keep3 = torch.where(mask_keep3, seq_score3, mask_keep3)
                mask_heavy3 = torch.where(mask_heavy3, seq_score3, mask_heavy3)

                # 4
                seq_score4 = torch.cat((attn_score_cache[:, :, :former_win, :],
                                        attn_score_cache[:, :, -recent_win:, :]), dim=2).sum(2)
                idx_keep4 = torch.topk(input=seq_score4[:, :, self.sink_size:-self.recent_size],
                                       k=self.hh_size + self.expand_size)[1].sort(dim=-1)[0]
                mask_keep4 = torch.zeros_like(self.seq_score, dtype=torch.bool, device=self.seq_score.device)
                mask_keep4.scatter_(dim=2, index=idx_keep4,
                                    src=torch.ones_like(idx_keep4, dtype=torch.bool, device=self.seq_score.device))
                idx_heavy4 = torch.topk(input=seq_score4[:, :, self.sink_size:-self.recent_size],
                                        k=self.hh_size)[1].sort(dim=-1)[0]
                mask_heavy4 = torch.zeros_like(self.seq_score, dtype=torch.bool, device=self.seq_score.device)
                mask_heavy4.scatter_(dim=2, index=idx_heavy4,
                                     src=torch.ones_like(idx_heavy4, dtype=torch.bool, device=self.seq_score.device))
                mask_keep4 = torch.where(mask_keep4, seq_score4, mask_keep4)
                mask_heavy4 = torch.where(mask_heavy4, seq_score4, mask_heavy4)

                def conv_4(mask, step=8):
                    mask_re = torch.zeros_like(mask.view(mask.shape[0], -1, step))
                    for i in range(mask_re.shape[-1]):
                        mask_re[:, :, i] = mask[:, i::step]
                    mask_ret = torch.sum(mask_re, dim=-1)
                    return mask_ret

                import matplotlib.pyplot as plt
                from matplotlib.colors import Normalize

                # # draw1
                # save_path = f'./outputs/heavy_center/triviaqa_0_512_score/'
                # os.makedirs(save_path, exist_ok=True)
                # norm = Normalize(vmin=0, vmax=50)
                # plt.figure()
                # plt.suptitle(f'{decoding_times}-{decoding_layer}')
                # cbar_ax = plt.axes([0.92, 0.15, 0.02, 0.7])
                # plt.subplot(4, 1, 1)
                # # plt.imshow(torch.cat((mask_keep1, mask_heavy1), dim=1)[0, ...].cpu().numpy(), cmap='Reds', norm=norm)
                # plt.imshow(conv_4(torch.cat((mask_keep1, mask_heavy1), dim=1)[0, ...]).cpu().numpy(), cmap='Reds', norm=norm)
                # plt.title('global attn score')
                # plt.subplot(4, 1, 2)
                # # plt.imshow(torch.cat((mask_keep2, mask_heavy2), dim=1)[0, ...].cpu().numpy(), cmap='Reds', norm=norm)
                # plt.imshow(conv_4(torch.cat((mask_keep2, mask_heavy2), dim=1)[0, ...]).cpu().numpy(), cmap='Reds', norm=norm)
                # plt.title('former attn score')
                # plt.subplot(4, 1, 3)
                # # plt.imshow(torch.cat((mask_keep3, mask_heavy3), dim=1)[0, ...].cpu().numpy(), cmap='Reds', norm=norm)
                # plt.imshow(conv_4(torch.cat((mask_keep3, mask_heavy3), dim=1)[0, ...]).cpu().numpy(), cmap='Reds', norm=norm)
                # plt.title('recent attn score')
                # plt.subplot(4, 1, 4)
                # # plt.imshow(torch.cat((mask_keep4, mask_heavy4), dim=1)[0, ...].cpu().numpy(), cmap='Reds', norm=norm)
                # plt.imshow(conv_4(torch.cat((mask_keep4, mask_heavy4), dim=1)[0, ...]).cpu().numpy(), cmap='Reds', norm=norm)
                # plt.title('former + recent attn score')
                # plt.colorbar(plt.cm.ScalarMappable(norm=norm, cmap='Reds'), cax=cbar_ax)
                # plt.savefig(f'{save_path}L{decoding_layer}.png')

                # draw2
                save_path = f'./outputs/heavy_center/segment/'
                os.makedirs(save_path, exist_ok=True)
                win_size = 256 # & conv 8
                attn_score_cache = attn_score_cache[..., :4096, :4096]
                self.seq_score = self.seq_score[..., :4096]
                mask_keep_all = None
                mask_heavy_all = None
                for i in range(int(4096 / win_size)):
                    seq_score_tmp = attn_score_cache[:, :, i*win_size:(i+1)*win_size, :].sum(2)
                    idx_keep = torch.topk(input=seq_score_tmp[:, :, self.sink_size:-self.recent_size],
                                           k=self.hh_size + self.expand_size)[1].sort(dim=-1)[
                        0]  # [bsz, num_heads, hh_size + expand_size]
                    mask_keep = torch.zeros_like(self.seq_score, dtype=torch.bool, device=self.seq_score.device)
                    mask_keep.scatter_(dim=2, index=idx_keep,
                                        src=torch.ones_like(idx_keep, dtype=torch.bool, device=self.seq_score.device))
                    idx_heavy = torch.topk(input=seq_score_tmp[:, :, self.sink_size:-self.recent_size],
                                            k=self.hh_size)[1].sort(dim=-1)[0]  # [bsz, num_heads, hh_size]
                    mask_heavy = torch.zeros_like(self.seq_score, dtype=torch.bool, device=self.seq_score.device)
                    mask_heavy.scatter_(dim=2, index=idx_heavy, src=torch.ones_like(idx_heavy, dtype=torch.bool,
                                                                                      device=self.seq_score.device))
                    mask_keep = torch.where(mask_keep, seq_score_tmp, mask_keep)
                    mask_heavy = torch.where(mask_heavy, seq_score_tmp, mask_heavy)
                    if i == 0:
                        mask_keep_all = mask_keep
                        mask_heavy_all = mask_heavy
                    else:
                        mask_keep_all = torch.cat((mask_keep_all, mask_keep), dim=1)
                        mask_heavy_all = torch.cat((mask_heavy_all, mask_heavy), dim=1)

                norm = Normalize(vmin=0, vmax=1)
                plt.figure()
                plt.imshow(conv_4(mask_keep_all[0, ...]).cpu().numpy(), cmap='Reds', norm=norm)
                plt.title('hh + recent')
                plt.colorbar(plt.cm.ScalarMappable(norm=norm, cmap='Reds'))
                plt.savefig(f'{save_path}L{decoding_layer}_keep.png')
                plt.close()

                plt.figure()
                plt.imshow(conv_4(mask_heavy_all[0, ...]).cpu().numpy(), cmap='Reds', norm=norm)
                plt.title('hh')
                plt.colorbar(plt.cm.ScalarMappable(norm=norm, cmap='Reds'))
                plt.savefig(f'{save_path}L{decoding_layer}_heavy.png')
                plt.close()

                if decoding_times == 0 and decoding_layer == 31:
                    exit()
            # if (sample_idx//32) == 0:
            #     class_analysis(attn_score_cache)

        else:
            # 在此分析attn_score_cache
            def deocoding_score_analysis(attn_score_cache):
                sink_size=0
                recent_size=128
                hh_size=128
                expand_size=128*3
                seq_score1 = attn_score_cache[:, :, :, :4096-128].sum(2)  # [bsz, num_heads, seq_len]
                idx_keep1 = torch.topk(input=seq_score1[:, :, sink_size:],
                                       k=hh_size + expand_size)[1].sort(dim=-1)[0] # [bsz, num_heads, hh_size + expand_size]
                mask_keep1 = torch.zeros_like(seq_score1, dtype=torch.bool, device=attn_score_cache.device)
                mask_keep1.scatter_(dim=2, index=idx_keep1, src=torch.ones_like(idx_keep1, dtype=torch.bool, device=attn_score_cache.device))
                idx_heavy1 = torch.topk(input=seq_score1[:, :, sink_size:],
                                        k=hh_size)[1].sort(dim=-1)[0] # [bsz, num_heads, hh_size]
                mask_heavy1 = torch.zeros_like(seq_score1, dtype=torch.bool, device=attn_score_cache.device)
                mask_heavy1.scatter_(dim=2, index=idx_heavy1, src=torch.ones_like(idx_heavy1, dtype=torch.bool, device=attn_score_cache.device))

                import matplotlib.pyplot as plt
                from matplotlib.colors import Normalize

                def conv_4(mask, step=8):
                    mask_re = torch.zeros_like(mask.view(mask.shape[0], -1, step))
                    for i in range(mask_re.shape[-1]):
                        mask_re[:, :, i] = mask[:, i::step]
                    mask_ret = torch.sum(mask_re, dim=-1)
                    return mask_ret

                save_path = f'./outputs/decoding_center/0/'
                os.makedirs(save_path, exist_ok=True)
                plt.figure()
                plt.suptitle(f'{decoding_times}-{decoding_layer}')
                plt.subplot(3, 1, 1)
                plt.imshow(conv_4(torch.cat((mask_keep1, mask_heavy1), dim=1)[0, ...]).cpu().numpy(), cmap='Reds', norm=Normalize(vmin=0, vmax=4))
                plt.title('mask')
                plt.colorbar()

                mask_keep1 = torch.where(mask_keep1, seq_score1, mask_keep1)
                mask_heavy1 = torch.where(mask_heavy1, seq_score1, mask_heavy1)
                plt.subplot(3, 1, 2)
                plt.imshow(conv_4(torch.cat((mask_keep1, mask_heavy1), dim=1)[0, ...]).cpu().numpy(), cmap='Reds', norm=Normalize(vmin=0, vmax=0.01))
                plt.title('masked score')
                plt.colorbar()

                plt.subplot(3, 1, 3)
                plt.imshow(conv_4(seq_score1[0, ...]).cpu().numpy(), cmap='Reds', norm=Normalize(vmin=0, vmax=0.01))
                plt.title('score')
                plt.colorbar()

                plt.savefig(f'{save_path}{decoding_times}_L{decoding_layer}.png')
                print(f'{sample_idx} -- {decoding_times}-{decoding_layer}')
                plt.close()

            # if sample_idx >= 32:
            #     exit()
            # deocoding_score_analysis(attn_score_cache)

            import copy

            attn_score_cache = attn_score_cache.sum(2)  # 新生成tokens的accumulated attention score
            new_seq_score_times = torch.ones_like(attn_score_cache, dtype=torch.int)

            attn_score_cache2 = copy.deepcopy(attn_score_cache)
            attn_score_cache3 = copy.deepcopy(attn_score_cache)
            new_seq_score_times2 = copy.deepcopy(new_seq_score_times)
            new_seq_score_times3 = copy.deepcopy(new_seq_score_times)

            attn_score_cache[:, :, :-num_new_tokens] += self.seq_score  # 除了新的token，其他token要把新计算出来的分数与过去分数相加
            self.seq_score = attn_score_cache
            new_seq_score_times[:, :, :-num_new_tokens] += self.seq_score_times
            self.seq_score_times = new_seq_score_times

            # if decoding_layer == 0:
            #     print(f'{decoding_times}-{decoding_layer}')

            if self.past_recent_score is None:
                if attn_score_cache.shape[-1] > self.cache_size - self.recent_size: # 0初始化 todo: 怎么判断max_seq_len=10000这种特殊情况？应该改成大于cache_budget?
                    self.past_recent_score = torch.zeros_like(self.seq_score) # todo: 这里有问题，不能直接这样，还是随着更新一直维护吧
                    self.past_recent_score_times = torch.zeros_like(self.seq_score, dtype=torch.int)
                    self.cur_recent_score = torch.zeros_like(self.seq_score)
                    self.cur_recent_score_times = torch.zeros_like(self.seq_score, dtype=torch.int)
                    self.recent_acc_num = 0
            else:
                # past_recent_score, 在decoding时更新也累加做简单的更新
                attn_score_cache2[:, :, :-num_new_tokens] += self.past_recent_score  # 除了新的token，其他token要把新计算出来的分数与过去分数相加
                self.past_recent_score = attn_score_cache2
                new_seq_score_times2[:, :, :-num_new_tokens] += self.past_recent_score_times # todo: 这里维度不匹配
                self.past_recent_score_times = new_seq_score_times2

                attn_score_cache3[:, :, :-num_new_tokens] += self.cur_recent_score  # 除了新的token，其他token要把新计算出来的分数与过去分数相加
                self.cur_recent_score = attn_score_cache3
                new_seq_score_times3[:, :, :-num_new_tokens] += self.cur_recent_score_times
                self.cur_recent_score_times = new_seq_score_times3

                # 判断acc_num是否超过16，超过就替换、reset
                # acc_num范围0-15, 当达到16时要
                self.recent_acc_num += 1
                if self.recent_acc_num == self.recent_win:
                    self.past_recent_score = self.cur_recent_score.clone()
                    self.past_recent_score_times = self.cur_recent_score_times.clone()
                    self.cur_recent_score = torch.zeros_like(self.cur_recent_score)
                    self.cur_recent_score_times = torch.zeros_like(self.cur_recent_score_times)
                    self.recent_acc_num = 0




        # print(f'{decoding_layer}')

    def _cal_new_score(self, prefilling):
        if self.past_recent_score is None:
            print(f'{decoding_times}-{decoding_layer}  past_recent_score is None')
        ratio = (torch.mean(self.past_recent_score[:, :, self.sink_size:-self.recent_size], dim=-1, keepdim=True) /
                 torch.mean(self.seq_score[:, :, self.sink_size:-self.recent_size], dim=-1, keepdim=True))
        new_score = torch.max(self.past_recent_score, self.seq_score * ratio)
        # print(f"{torch.nonzero(new_score == self.past_recent_score).shape[0]} / {new_score.shape[1] * new_score.shape[2]} "
        #       f"= {torch.nonzero(new_score == self.seq_score).shape[0] / (new_score.shape[1] * new_score.shape[2])}")
        # kernel_size = 7

        # self.past_recent_score = new_score

        # ====== heavy token selection ====== (2024/8/21)
        def heavy_token_analysis(new_score):
            total = 128

            # h2o heavy [4096 top-512]
            recent_size = 64
            k = total - recent_size
            h2o_heavy_idx = torch.topk(input=self.seq_score[:, :, :-recent_size], k=k)[1].sort(dim=-1)[0]
            h2o_heavy_mask = torch.zeros_like(new_score)
            h2o_heavy_mask.scatter_(dim=2, index=h2o_heavy_idx.long(), src=torch.ones_like(h2o_heavy_idx, dtype=h2o_heavy_mask.dtype))
            h2o_heavy_mask[:, :, -recent_size:] = 1

            # snapkv heavy
            recent_win = 32
            k = total - recent_win
            snap_heavy_idx = torch.topk(input=self.past_recent_score[:, :, :-recent_win], k=k)[1].sort(dim=-1)[0]
            snap_heavy_mask = torch.zeros_like(new_score)
            snap_heavy_mask.scatter_(dim=2, index=snap_heavy_idx.long(),
                                    src=-torch.ones_like(snap_heavy_idx, dtype=snap_heavy_mask.dtype))
            snap_heavy_mask[:, :, -recent_win:] = -1

            # combined heavy
            recent_win = 32
            k = total - recent_win
            myalg_heavy_idx = torch.topk(input=new_score[:, :, :-recent_win], k=k)[1].sort(dim=-1)[0]
            myalg_heavy_mask = torch.zeros_like(new_score)
            myalg_heavy_mask.scatter_(dim=2, index=myalg_heavy_idx.long(),
                                     src=torch.ones_like(myalg_heavy_idx, dtype=myalg_heavy_mask.dtype))
            myalg_heavy_mask[:, :, -recent_win:] = 1

            from_snap_mask = torch.zeros_like(new_score)
            from_snap_mask[new_score == self.past_recent_score] = 1
            myalg_heavy_mask[(myalg_heavy_mask == from_snap_mask) & (myalg_heavy_mask == 1)] = -1

            num1 = torch.nonzero(myalg_heavy_mask == 1).shape[0]
            num2 = torch.nonzero(myalg_heavy_mask == -1).shape[0]
            record1_1.append(num1)
            record1_2.append(num2)

            from_snap_mask = -from_snap_mask
            from_snap_mask[from_snap_mask == 0] = 1

            num1 = torch.nonzero(from_snap_mask == 1).shape[0]
            num2 = torch.nonzero(from_snap_mask == -1).shape[0]
            record2_1.append(num1)
            record2_2.append(num2)

            def conv_4(mask, step=8):
                mask_re = torch.zeros_like(mask.view(mask.shape[0], -1, step))
                for i in range(mask_re.shape[-1]):
                    mask_re[:, :, i] = mask[:, i::step]
                mask_ret = torch.sum(mask_re, dim=-1) / step
                return mask_ret

            import matplotlib.pyplot as plt
            from matplotlib.colors import Normalize

            # draw1
            save_path = f'./outputs/new_heavy_selection/1/'
            os.makedirs(save_path, exist_ok=True)
            norm = Normalize(vmin=-1, vmax=1)
            plt.figure()
            plt.suptitle(f'{decoding_times}-{decoding_layer}')
            cbar_ax = plt.axes([0.92, 0.15, 0.02, 0.7])
            plt.subplot(4, 1, 1)
            plt.imshow((h2o_heavy_mask[0]).cpu().numpy(), cmap='coolwarm', norm=norm, interpolation='nearest')
            plt.title('heavy token based on global importance')
            plt.xticks(np.arange(1, 512+1, 128))
            plt.yticks(np.arange(1, 32 + 1, 32))
            plt.xlabel('token index')
            plt.ylabel('head')
            plt.subplot(4, 1, 2)
            plt.imshow((snap_heavy_mask[0]).cpu().numpy(), cmap='coolwarm', norm=norm, interpolation='nearest')
            plt.title('heavy token based on recent importance')
            plt.xticks(np.arange(1, 512 + 1, 128))
            plt.yticks(np.arange(1, 32 + 1, 32))
            plt.xlabel('token index')
            plt.ylabel('head')
            plt.subplot(4, 1, 3)
            plt.imshow((myalg_heavy_mask[0]).cpu().numpy(), cmap='coolwarm', norm=norm, interpolation='nearest')
            plt.title('heavy token based on combined importance')
            plt.xticks(np.arange(1, 512 + 1, 128))
            plt.yticks(np.arange(1, 32 + 1, 32))
            plt.xlabel('token index')
            plt.ylabel('head')
            plt.subplot(4, 1, 4)
            plt.imshow((from_snap_mask[0]).cpu().numpy(), cmap='coolwarm', norm=norm, interpolation='nearest')
            plt.title('combined importance source')
            plt.xticks(np.arange(1, 512 + 1, 128))
            plt.yticks(np.arange(1, 32 + 1, 32))
            plt.xlabel('token index')
            plt.ylabel('head')
            plt.colorbar(plt.cm.ScalarMappable(norm=norm, cmap='coolwarm'), cax=cbar_ax)
            plt.savefig(f'{save_path}L{decoding_layer}.png')
            plt.close()
        # heavy_token_analysis(new_score)
        # if prefilling and decoding_layer == 31:
        #     print(record1_1)
        #     print(record1_2)
        #     print(record2_1)
        #     print(record2_2)
        #     exit()

        if self.pooling == 'mean':
            new_score = F.avg_pool1d(new_score, kernel_size=self.kernel_size, padding=self.kernel_size // 2, stride=1)
        else:
            new_score = F.max_pool1d(new_score, kernel_size=self.kernel_size, padding=self.kernel_size // 2, stride=1)

        return new_score

    def _kv_level_prune(self, keys, values, new_score):
        head_dim = keys.shape[-1]
        # class_sel 6 比较特殊，按照seq_score和recent_seq_score的综合结果决策idx_keep
        if self.class_sel == 6:
            idx_keep = torch.topk(input=new_score[:, :, self.sink_size:-self.recent_size],
                                  k=self.hh_size + self.expand_size)[1].sort(dim=-1)[0]

        else:
            idx_keep = torch.topk(input=self.seq_score[:, :, self.sink_size:-self.recent_size],
                                  k=self.hh_size + self.expand_size)[1].sort(dim=-1)[0]
        keys = torch.gather(keys, 2, idx_keep.unsqueeze(-1).repeat(1, 1, 1, head_dim).long())
        values = torch.gather(values, 2, idx_keep.unsqueeze(-1).repeat(1, 1, 1, head_dim).long())
        self.seq_score = torch.cat((
            self.seq_score[:, :, :self.sink_size],
            torch.gather(self.seq_score[:, :, self.sink_size:-self.recent_size], 2, idx_keep.long()),
            self.seq_score[:, :, -self.recent_size:],
        ), dim=2)

        self.seq_score_times = torch.cat((
            self.seq_score_times[:, :, :self.sink_size],
            torch.gather(self.seq_score_times[:, :, self.sink_size:-self.recent_size], 2, idx_keep.long()),
            self.seq_score_times[:, :, -self.recent_size:],
        ), dim=2)

        self.past_recent_score = torch.cat((
            self.past_recent_score[:, :, :self.sink_size],
            torch.gather(self.past_recent_score[:, :, self.sink_size:-self.recent_size], 2, idx_keep.long()),
            self.past_recent_score[:, :, -self.recent_size:],
        ), dim=2)
        self.past_recent_score_times = torch.cat((
            self.past_recent_score_times[:, :, :self.sink_size],
            torch.gather(self.past_recent_score_times[:, :, self.sink_size:-self.recent_size], 2, idx_keep.long()),
            self.past_recent_score_times[:, :, -self.recent_size:],
        ), dim=2)

        self.cur_recent_score = torch.cat((
            self.cur_recent_score[:, :, :self.sink_size],
            torch.gather(self.cur_recent_score[:, :, self.sink_size:-self.recent_size], 2, idx_keep.long()),
            self.cur_recent_score[:, :, -self.recent_size:],
        ), dim=2)
        self.cur_recent_score_times = torch.cat((
            self.cur_recent_score_times[:, :, :self.sink_size],
            torch.gather(self.cur_recent_score_times[:, :, self.sink_size:-self.recent_size], 2, idx_keep.long()),
            self.cur_recent_score_times[:, :, -self.recent_size:],
        ), dim=2)

        new_score = torch.cat((
            new_score[:, :, :self.sink_size],
            torch.gather(new_score[:, :, self.sink_size:-self.recent_size], 2, idx_keep.long()),
            new_score[:, :, -self.recent_size:],
        ), dim=2)

        return keys, values, idx_keep, new_score

    def _init_compress_var(self, keys):  # prefilling
        # pos_lut, N_merge, key_norm
        bsz, num_heads, _, _ = keys.shape

        # pos_lut = torch.arange(0, self.seq_score.shape[2], dtype=torch.int, device=keys.device).view(1, 1, -1).repeat(bsz, num_heads, 1)
        key_norm = torch.norm(keys, dim=-1, keepdim=True)
        keys /= key_norm
        self.N_merge = torch.ones((bsz, num_heads, self.hh_size + self.expand_size), dtype=torch.int, device=keys.device)

        return keys, key_norm

    def _append_compress_var(self, keys, key_norm, pos_lut, tomerge_size):  # decoding
        # pos_lut, key_norm
        bsz, num_heads, kv_len, head_dim = keys.shape

        pos_lut = torch.cat((pos_lut, torch.arange(self.hh_size, self.hh_size + tomerge_size, device=keys.device,
                                                   dtype=torch.int).view(1, 1, -1).repeat(bsz, num_heads, 1)), dim=2)
        key_norm = torch.cat((key_norm, torch.norm(keys[:, :, -tomerge_size:, :], dim=-1, keepdim=True)), dim=2)
        keys[:, :, -tomerge_size:, :] /= key_norm[:, :, -tomerge_size:, :]
        self.N_merge = torch.cat((self.N_merge, torch.ones((bsz, num_heads, tomerge_size),
                                                           dtype=torch.int, device=keys.device)), dim=2)

        return keys, key_norm, pos_lut

    def _cal_kv_score(self, pos_lut, key_norm, tomerge_size, new_score):
        # update seq_score

        bsz, num_heads, seq_len = self.seq_score.shape
        if pos_lut is None:
            kv_score = self.seq_score[:, :, self.sink_size:-self.recent_size]
            recent_kv_score = self.past_recent_score[:, :, self.sink_size:-self.recent_size]
            new_kv_score = new_score[:, :, self.sink_size:-self.recent_size]
            key_norm_sum = key_norm
        else:
            kv_score = torch.zeros((bsz, num_heads, self.hh_size + tomerge_size + 1),
                                   device=self.seq_score.device, dtype=self.seq_score.dtype)
            kv_score.scatter_add_(dim=2, index=(pos_lut + 1).long(),
                                  src=self.seq_score[:, :, self.sink_size:-self.recent_size])
            recent_kv_score = torch.zeros((bsz, num_heads, self.hh_size + tomerge_size + 1),
                                   device=self.past_recent_score.device, dtype=self.past_recent_score.dtype)
            recent_kv_score.scatter_add_(dim=2, index=(pos_lut + 1).long(),
                                  src=self.past_recent_score[:, :, self.sink_size:-self.recent_size])
            new_kv_score = torch.zeros((bsz, num_heads, self.hh_size + tomerge_size + 1),
                                   device=new_score.device, dtype=new_score.dtype)
            new_kv_score.scatter_add_(dim=2, index=(pos_lut + 1).long(),
                                      src=new_score[:, :, self.sink_size:-self.recent_size])
            # kv_score.scatter_add_(dim=2, index=(pos_lut[:, :, :-tomerge_size] + 1).long(),
            #                       src=self.seq_score[:, :, self.sink_size:-self.recent_size - tomerge_size])
            # kv_score[:, :, -tomerge_size:] = self.seq_score[:, :, -self.recent_size - tomerge_size:-self.recent_size]

            key_norm_sum = torch.zeros((bsz, num_heads, self.hh_size + tomerge_size + 1),
                                       device=key_norm.device, dtype=key_norm.dtype)
            key_norm_sum.scatter_add_(dim=2, index=(pos_lut + 1).long(), src=key_norm[:, :, :, 0])
            # key_norm_sum.scatter_add_(dim=2, index=pos_lut[:, :, :-tomerge_size].long(), src=key_norm[:, :, :-tomerge_size, 0])
            # key_norm_sum[:, :, -tomerge_size:] = key_norm[:, :, -tomerge_size:, 0]
            key_norm_sum = key_norm_sum.unsqueeze(-1)

            kv_score = kv_score[:, :, 1:]
            new_kv_score = new_kv_score[:, :, 1:]
            recent_kv_score = recent_kv_score[:, :, 1:]
            key_norm_sum = key_norm_sum[:, :, 1:]

        return kv_score, recent_kv_score, new_kv_score, key_norm_sum

    def _cal_avg_kv_score(self, pos_lut, tomerge_size):
        avg_seq_score = self.seq_score / self.seq_score_times
        bsz, num_heads, seq_len = avg_seq_score.shape
        if pos_lut is None:
            avg_kv_score = avg_seq_score[:, :, self.sink_size:-self.recent_size]
        else:
            avg_kv_score = torch.zeros((bsz, num_heads, self.hh_size + tomerge_size + 1),
                                   device=avg_seq_score.device, dtype=avg_seq_score.dtype)
            avg_kv_score.scatter_add_(dim=2, index=(pos_lut + 1).long(),
                                      src=avg_seq_score[:, :, self.sink_size:-self.recent_size])
            avg_kv_score = avg_kv_score[:, :, 1:]

        recent_avg_seq_score = self.past_recent_score / self.past_recent_score_times
        bsz, num_heads, seq_len = recent_avg_seq_score.shape
        if pos_lut is None:
            recent_avg_kv_score = recent_avg_seq_score[:, :, self.sink_size:-self.recent_size]
        else:
            recent_avg_kv_score = torch.zeros((bsz, num_heads, self.hh_size + tomerge_size + 1),
                                       device=recent_avg_seq_score.device, dtype=recent_avg_seq_score.dtype)
            recent_avg_kv_score.scatter_add_(dim=2, index=(pos_lut + 1).long(),
                                      src=recent_avg_seq_score[:, :, self.sink_size:-self.recent_size])
            recent_avg_kv_score = recent_avg_kv_score[:, :, 1:]

        return avg_kv_score, recent_avg_kv_score

    def _add_zero_class(self, keys, key_norm_sum, values, pos_lut, kv_score, avg_kv_score, recent_kv_score, recent_avg_kv_score, new_kv_score):
        key_norm_sum = torch.cat((torch.zeros_like(key_norm_sum[:, :, 0:1, :]) + torch.finfo(key_norm_sum.dtype).tiny, key_norm_sum), dim=2)
        keys = torch.cat((torch.zeros_like(keys[:, :, 0:1, :]), keys), dim=2)
        values = torch.cat((torch.zeros_like(values[:, :, 0:1, :]), values), dim=2)

        # pos_lut = torch.cat((torch.zeros_like(pos_lut[:, :, 0:1]), pos_lut + 1), dim=2) if pos_lut is not None else None
        pos_lut = pos_lut + 1 if pos_lut is not None else None
        # self.seq_score
        self.N_merge = torch.cat((torch.ones_like(self.N_merge[:, :, 0:1]), self.N_merge), dim=2)
        kv_score = torch.cat((torch.zeros_like(kv_score[:, :, 0:1]), kv_score), dim=2) + torch.finfo(key_norm_sum.dtype).tiny
        avg_kv_score = torch.cat((torch.zeros_like(avg_kv_score[:, :, 0:1]), avg_kv_score), dim=2) + torch.finfo(key_norm_sum.dtype).tiny

        recent_kv_score = torch.cat((torch.zeros_like(recent_kv_score[:, :, 0:1]), recent_kv_score), dim=2) + torch.finfo(
            key_norm_sum.dtype).tiny # tiny加在0上应该更好？
        recent_avg_kv_score = torch.cat((torch.zeros_like(recent_avg_kv_score[:, :, 0:1]), recent_avg_kv_score), dim=2) + torch.finfo(
            key_norm_sum.dtype).tiny
        new_kv_score = torch.cat((torch.zeros_like(new_kv_score[:, :, 0:1]), new_kv_score), dim=2) + torch.finfo(
            key_norm_sum.dtype).tiny

        return keys, key_norm_sum, values, pos_lut, kv_score, avg_kv_score, recent_kv_score, recent_avg_kv_score, new_kv_score

    def _kv_level_merge(self, tomerge_size, kv_score, keys, values, key_norm_sum, pos_lut, avg_kv_score, recent_kv_score, recent_avg_kv_score, new_kv_score):
        # heavy_keys, heavy_values, pos_lut, N_merge
        bsz, num_heads, kv_len, head_dim = keys.shape

        # 根据N_merge设置idx_tomerge
        # kv_score [bsz, num_heads, kv_len]
        # N_merge  [bsz, num_heads, kv_len]
        # idx_0 = torch.nonzero(torch.eq(self.N_merge, 0))
        # kv_score.scatter_(dim=2, index=idx_0, src=torch.tensor(torch.finfo(kv_score.dtype).min, dtype=kv_score.dtype, device=kv_score.device).view(1,1,1))
        mask = torch.eq(self.N_merge, 0) # 这些是不用作为N_merge一起加到N_merge的
        kv_score = torch.where(mask, torch.full_like(kv_score, 0), kv_score)
        avg_kv_score = torch.where(mask, torch.full_like(avg_kv_score, 0), avg_kv_score)
        recent_kv_score = torch.where(mask, torch.full_like(recent_kv_score, 0), recent_kv_score)
        recent_avg_kv_score = torch.where(mask, torch.full_like(recent_avg_kv_score, 0), recent_avg_kv_score)
        # flag = torch.any(mask)
        # if flag:
        #     print(flag)

        # protect_size = 127
        protect = False if self.protect_size == 0 or self.protect_size == self.recent_size else True

        def get_idx_tomerge(candidate_num=0):
            if candidate_num == 0:
                if self.class_sel == 6:
                    # print(f'{decoding_times}-{decoding_layer}: times {self.recent_seq_score_times[0, 0, 0]}')
                    # avg_seq_score = self.seq_score / self.seq_score_times * self.recent_seq_score_times[0, 0, 0]
                    # # recent_avg_seq_score = self.recent_seq_score / self.recent_seq_score_times
                    # new_score = torch.max(avg_seq_score, self.recent_seq_score)

                    # new_score = torch.max(avg_kv_score * self.recent_seq_score_times[0, 0, 0], recent_kv_score)
                    # new_score = recent_kv_score
                    idx_tomerge = torch.topk(-new_kv_score[:, :, 1:], k=tomerge_size, dim=-1)[1].sort(dim=-1)[0].long() + 1
                    return idx_tomerge

                idx_tomerge = torch.topk(-kv_score[:, :, 1:], k=tomerge_size, dim=-1)[1].sort(dim=-1)[0].long() + 1
                # idx_tomerge = torch.topk(-recent_kv_score[:, :, 1:], k=tomerge_size, dim=-1)[1].sort(dim=-1)[0].long() + 1
                return idx_tomerge

            idx_tomerge = torch.topk(-kv_score[:, :, 1:], k=tomerge_size + candidate_num, dim=-1)[1].sort(dim=-1)[0].long() + 1
            mask_tomerge = torch.zeros_like(keys[..., 0], dtype=torch.bool, device=keys.device)
            mask_tomerge.scatter_(dim=2, index=idx_tomerge, src=torch.ones_like(
                idx_tomerge, dtype=torch.bool, device=keys.device))
            mask_tomerge = mask_tomerge.unsqueeze(-1).repeat(1, 1, 1, head_dim)
            keys_tomerge = keys[mask_tomerge].view(bsz, num_heads, -1, head_dim)

            # keys_similarity = keys_tomerge @ keys.transpose(2, 3)  # (bsz, num_head, tomerge_size + can_num, hh_size)
            max_key_sim = torch.topk(keys_tomerge @ keys.transpose(2, 3), k=2, dim=-1)[1][..., 1]
            idx_select = torch.topk(max_key_sim, k=tomerge_size, dim=2)[1].long()
            idx_tomerge = torch.gather(idx_tomerge, dim=2, index=idx_select)
            return idx_tomerge

        # 如果有多个虚空类中心，而且它们的相似性最大，就会出现两个分母相加为0的情况

        # idx_tomerge = torch.topk(-kv_score[:, :, 1:], k=tomerge_size, dim=-1)[1].long()
        idx_tomerge = get_idx_tomerge()
        mask_tomerge = torch.zeros_like(keys[..., 0], dtype=torch.bool, device=keys.device)
        mask_tomerge.scatter_(dim=2, index=idx_tomerge, src=torch.ones_like(
            idx_tomerge, dtype=torch.bool, device=keys.device))
        mask_tomerge = mask_tomerge.unsqueeze(-1).repeat(1, 1, 1, head_dim)

        keys_tomerge = keys[mask_tomerge].view(bsz, num_heads, -1, head_dim)
        values_tomerge = values[mask_tomerge].view(bsz, num_heads, -1, head_dim)
        key_norm_tomerge = key_norm_sum[mask_tomerge[..., 0:1]].view(bsz, num_heads, -1, 1)
        N_merge_tomerge = self.N_merge[mask_tomerge[..., 0]].view(bsz, num_heads, -1, 1)
        kv_score_tomerge = kv_score[mask_tomerge[..., 0]].view(bsz, num_heads, -1, 1)
        avg_kv_score_tomerge = avg_kv_score[mask_tomerge[..., 0]].view(bsz, num_heads, -1, 1)
        recent_kv_score_tomerge = recent_kv_score[mask_tomerge[..., 0]].view(bsz, num_heads, -1, 1)
        recent_avg_kv_score_tomerge = recent_avg_kv_score[mask_tomerge[..., 0]].view(bsz, num_heads, -1, 1)

        keys_heavy = keys[~mask_tomerge].view(bsz, num_heads, -1, head_dim)
        values_heavy = values[~mask_tomerge].view(bsz, num_heads, -1, head_dim)
        key_norm_heavy = key_norm_sum[~mask_tomerge[..., 0:1]].view(bsz, num_heads, -1, 1)
        self.N_merge = self.N_merge[~mask_tomerge[..., 0]].view(bsz, num_heads, -1)
        kv_score_heavy = kv_score[~mask_tomerge[..., 0]].view(bsz, num_heads, -1)
        avg_kv_score_heavy = avg_kv_score[~mask_tomerge[..., 0]].view(bsz, num_heads, -1)
        recent_kv_score_heavy = recent_kv_score[~mask_tomerge[..., 0]].view(bsz, num_heads, -1)
        recent_avg_kv_score_heavy = recent_avg_kv_score[~mask_tomerge[..., 0]].view(bsz, num_heads, -1)

        def sim_idx_merged():
            keys_similarity = keys_tomerge @ keys_heavy.transpose(2, 3)  # (bsz, num_head, tomerge_size, hh_size)
            values_similarity = ((values_tomerge / torch.norm(values_tomerge, dim=-1, keepdim=True)) @
                                 (values_heavy / torch.norm(values_heavy, dim=-1, keepdim=True)).transpose(2, 3))
            values_similarity[..., 0] = 0
            # print(f'{decoding_times} - {decoding_layer}')
            # print(f'    {torch.nonzero(torch.max(values_similarity[..., 1:] * keys_similarity[..., 1:], dim=-1)[0] > 0.9).shape[0]} / '
            #       f'{torch.nonzero(torch.max(keys_similarity[..., 1:], dim=-1)[0] > 0.9).shape[0]} , '
            #       f'{torch.nonzero(torch.max(values_similarity[..., 1:], dim=-1)[0] > 0.9).shape[0]}')
            if protect:
                # if tomerge_size > 1:
                #     total_num = recent_kv_score_heavy.view(-1).shape[0]
                #     for i in range(32):
                #         num1 = torch.nonzero(recent_kv_score_heavy[:,i,:] > torch.mean(recent_kv_score_heavy[:,i,:], dim=-1, keepdim=True)).shape[0]
                #         num2 = torch.nonzero(recent_kv_score_heavy[:,i,:] > 1.1 * torch.mean(recent_kv_score_heavy[:,i,:], dim=-1, keepdim=True)).shape[0]
                #         num3 = torch.nonzero(recent_kv_score_heavy[:,i,:] > 1.2 * torch.mean(recent_kv_score_heavy[:,i,:], dim=-1, keepdim=True)).shape[0]
                #         num4 = torch.nonzero(recent_kv_score_heavy[:,i,:] > 1.3 * torch.mean(recent_kv_score_heavy[:,i,:], dim=-1, keepdim=True)).shape[0]
                #         print(f'{decoding_times}-{decoding_layer} -- total: {total_num}, 1: {num1}, 1.1: {num2}, 1.2: {num3}, 1.3: {num4}')
                if self.protect_size==100:
                    protect_mask = recent_kv_score_heavy > torch.mean(recent_kv_score_heavy, dim=-1, keepdim=True)
                    keys_similarity = torch.where(protect_mask.unsqueeze(2).repeat(1,1,keys_similarity.shape[2],1), torch.zeros_like(keys_similarity), keys_similarity)
                else:
                    idx_protect = torch.topk(recent_kv_score_heavy, k=self.protect_size+1, dim=-1)[1].sort(dim=-1)[0].long()
                    # idx_protect = torch.topk(kv_score_heavy, k=self.protect_size+1, dim=-1)[1].sort(dim=-1)[0].long()
                    keys_similarity.scatter_(dim=-1, index=idx_protect.unsqueeze(2).repeat(1,1,keys_similarity.shape[2],1),
                                             src=torch.zeros_like(idx_protect.unsqueeze(2).repeat(1,1,keys_similarity.shape[2],1), dtype=keys_similarity.dtype))
            # max_key_sim, idx_merged = torch.max(keys_similarity, dim=-1)
            max_key_sim, idx_merged = torch.max(keys_similarity * values_similarity, dim=-1)
            if self.sim_thrd != 0:
                sim_mask = max_key_sim > self.sim_thrd  # [bsz, heads, tomerge_size]
                idx_merged = torch.where(sim_mask, idx_merged, torch.zeros_like(idx_merged))
            # num1 = torch.nonzero(torch.max(keys_similarity, dim=-1)[0] >= 0.9).shape[0]
            # num2 = torch.nonzero(torch.max(values_similarity, dim=-1)[0] >= 0.6).shape[0]
            # num3 = torch.nonzero(torch.max(keys_similarity * values_similarity, dim=-1)[0] >= 0.6).shape[0]
            # print(f'{decoding_times} - {decoding_layer}')
            # print(f'     k_sim > 0.9: {num1}, v_sim > 0.6: {num2}, k_sim * v_sim > 0.6 {num3}')
            # if decoding_times == 1:
            #     exit()
            return idx_merged

        def regression_idx_merged():
            # i: tomerge, j: heavy (merged to be determined)
            # keys_tomerge: [bsz, heads, tomerge_size, 1,       head_dim]
            # keys_heavy:   [bsz, heads, 1,            hh_size, head_dim]
            # minimize (k_j - k_i) @ ((m_j/(m_i + m_j))v_i - (m_j/(m_i + m_j))v_j)
            delta_k = keys_heavy.unsqueeze(2) - keys_tomerge.unsqueeze(3) # [bsz, heads, tomerge_size, hh_size, head_dim]
            m_i = m_j = 1
            delta_v = ((m_j/(m_i + m_j)) * values_tomerge.unsqueeze(3) - (m_j/(m_i + m_j)) * values_tomerge.unsqueeze(2))
            delta_k.pow_()
            delta_v.pow_()
            delta_k_norm = torch.mean(delta_k, dim=-1)
            delta_v_norm = torch.mean(delta_v, dim=-1)
            delta_kv = delta_k_norm * delta_v_norm
            idx_merged = torch.min(delta_kv, dim=-1)[1]
            return idx_merged

        idx_merged = sim_idx_merged()
        idx_merged = idx_merged.long()
        idx_merged_exp = idx_merged.unsqueeze(-1).repeat(1, 1, 1, head_dim)

        prefilling = True if pos_lut is None else False
        # self.N_merge = torch.ones_like(keys[..., 0:1], dtype=torch.int, device=keys.device) if self.N_merge is None else self.N_merge

        # merge kv
        # self.N_merge [bsz, num_heads, hh_size] --> self.N_merge.unsqueeze(-1).unsqueeze(-1).repeat(1, 1, 1, tomerge_size, 1)
        # [bsz, num_heads, hh_size, tomerge_size, 1]
        mask = (torch.arange(0, self.hh_size + 1).view(1, 1, -1, 1).repeat(bsz, num_heads, 1, 1).to(keys.device)
                == idx_merged.unsqueeze(2)).to(dtype=keys.dtype).unsqueeze(-1)
        N_merge_merged = torch.gather(self.N_merge, 2, idx_merged).unsqueeze(-1)
        key_norm_merged = torch.gather(key_norm_heavy, 2, idx_merged.unsqueeze(-1))
        keys_merged = torch.gather(keys_heavy, 2, idx_merged_exp)
        values_merged = torch.gather(values_heavy, 2, idx_merged_exp)
        kv_score_merged = torch.gather(kv_score_heavy, 2, idx_merged).unsqueeze(-1)
        avg_kv_score_merged = torch.gather(avg_kv_score_heavy, 2, idx_merged).unsqueeze(-1)
        recent_kv_score_merged = torch.gather(recent_kv_score_heavy, 2, idx_merged).unsqueeze(-1)
        recent_avg_kv_score_merged = torch.gather(recent_avg_kv_score_heavy, 2, idx_merged).unsqueeze(-1)

        # keys_heavy.scatter_(dim=2, index=idx_merged_exp,
        #                     src=((N_merge_merged * keys_merged + N_merge_tomerge * keys_tomerge) # 前半部分没乘keynorm？后半部分应该是tomerge的信息，而不是merged信息
        #                          / (N_merge_merged + N_merge_tomerge)))
        # values_heavy.scatter_(dim=2, index=idx_merged_exp,
        #                       src=((avg_kv_score_merged * values_merged + avg_kv_score_tomerge * values_tomerge)
        #                            / (avg_kv_score_merged + avg_kv_score_tomerge)))
        # assert not torch.any(torch.isnan(values_heavy)), f'{values_heavy} has isnan!'
        # assert not torch.any(torch.isinf(values_heavy)), f'{values_heavy} has isinf!'

        if tomerge_size == 1:
            if self.k_merge_sel == 1: # keys: N_merge
                keys_heavy.scatter_(dim=2, index=idx_merged_exp,
                                    src=((N_merge_merged * keys_merged + N_merge_tomerge * keys_tomerge)  # 前半部分没乘keynorm？后半部分应该是tomerge的信息，而不是merged信息
                                         / (N_merge_merged + N_merge_tomerge)))
            elif self.k_merge_sel == 3: # keys: avg_kv_score
                # keys_heavy.scatter_(dim=2, index=idx_merged_exp,
                #                     src=((avg_kv_score_merged * keys_merged + avg_kv_score_tomerge * keys_tomerge)
                #                          / (avg_kv_score_merged + avg_kv_score_tomerge)))
                keys_heavy.scatter_(dim=2, index=idx_merged_exp,
                                    src=((recent_avg_kv_score_merged * keys_merged + recent_avg_kv_score_tomerge * keys_tomerge)
                                         / (recent_avg_kv_score_merged + recent_avg_kv_score_tomerge)))
            elif self.k_merge_sel == 4: # keys: kv_score
                keys_heavy.scatter_(dim=2, index=idx_merged_exp,
                                    src=((kv_score_merged * keys_merged + kv_score_tomerge * keys_tomerge)
                                         / (kv_score_merged + kv_score_tomerge)))
            elif self.k_merge_sel == 5: # keys: key_norm
                keys_heavy.scatter_(dim=2, index=idx_merged_exp,
                                    src=((key_norm_merged * keys_merged + key_norm_tomerge * keys_tomerge)
                                         / (key_norm_merged + key_norm_tomerge)))

            if not self.v_only_prune:
                if self.v_merge_sel == 1: # values: N_merge
                    values_heavy.scatter_(dim=2, index=idx_merged_exp,
                                          src=((N_merge_merged * values_merged + N_merge_tomerge * values_tomerge)
                                               / (N_merge_merged + N_merge_tomerge)))
                elif self.v_merge_sel == 3: # values: avg_kv_score
                    # values_heavy.scatter_(dim=2, index=idx_merged_exp,
                    #                       src=((avg_kv_score_merged * values_merged + avg_kv_score_tomerge * values_tomerge)
                    #                            / (avg_kv_score_merged + avg_kv_score_tomerge)))
                    values_heavy.scatter_(dim=2, index=idx_merged_exp,
                                          src=((recent_avg_kv_score_merged * values_merged + recent_avg_kv_score_tomerge * values_tomerge)
                                               / (recent_avg_kv_score_merged + recent_avg_kv_score_tomerge)))
                elif self.v_merge_sel == 4: # values: kv_score
                    values_heavy.scatter_(dim=2, index=idx_merged_exp,
                                          src=((kv_score_merged * values_merged + kv_score_tomerge * values_tomerge)
                                               / (kv_score_merged + kv_score_tomerge)))
                elif self.v_merge_sel == 5: # values: key_norm
                    values_heavy.scatter_(dim=2, index=idx_merged_exp,
                                          src=((key_norm_merged * values_merged + key_norm_tomerge * values_tomerge)
                                               / (key_norm_merged + key_norm_tomerge)))

        else: # 对于 tomerge_size > 1 的情况，即prompt prefilling
            N_tomerge_all_heavy = torch.sum(mask * N_merge_tomerge.unsqueeze(2), dim=3)
            N_tomerge_all = torch.gather(N_tomerge_all_heavy[..., 0], dim=2, index=idx_merged).unsqueeze(-1)
            avg_kv_all_heavy = torch.sum(mask * avg_kv_score_tomerge.unsqueeze(2), dim=3)
            avg_kv_all = torch.gather(avg_kv_all_heavy[..., 0], dim=2, index=idx_merged).unsqueeze(-1)
            recent_avg_kv_all_heavy = torch.sum(mask * recent_avg_kv_score_tomerge.unsqueeze(2), dim=3)
            recent_avg_kv_all = torch.gather(recent_avg_kv_all_heavy[..., 0], dim=2, index=idx_merged).unsqueeze(-1)
            kv_all_heavy = torch.sum(mask * kv_score_tomerge.unsqueeze(2), dim=3)
            kv_all = torch.gather(kv_all_heavy[..., 0], dim=2, index=idx_merged).unsqueeze(-1)
            key_norm_all_heavy = torch.sum(mask * key_norm_tomerge.unsqueeze(2), dim=3)
            key_norm_all = torch.gather(key_norm_all_heavy[..., 0], dim=2, index=idx_merged).unsqueeze(-1)

            if self.k_merge_sel == 1: # keys: N_merge
                keys_heavy.scatter_(dim=2, index=idx_merged_exp,
                                    src=((N_merge_merged * keys_merged) / (N_merge_merged + N_tomerge_all)))
                keys_heavy.scatter_add_(dim=2, index=idx_merged_exp,
                                        src=((N_merge_tomerge * keys_tomerge) / (N_merge_merged + N_tomerge_all)))
            elif self.k_merge_sel == 3: # keys: avg_kv_score
                # keys_heavy.scatter_(dim=2, index=idx_merged_exp,
                #                     src=((avg_kv_score_merged * keys_merged) / (avg_kv_score_merged + avg_kv_all)))
                # keys_heavy.scatter_add_(dim=2, index=idx_merged_exp,
                #                         src=((avg_kv_score_tomerge * keys_tomerge) / (avg_kv_score_merged + avg_kv_all)))
                keys_heavy.scatter_(dim=2, index=idx_merged_exp,
                                    src=((recent_avg_kv_score_merged * keys_merged) / (recent_avg_kv_score_merged + recent_avg_kv_all)))
                keys_heavy.scatter_add_(dim=2, index=idx_merged_exp,
                                        src=((recent_avg_kv_score_tomerge * keys_tomerge) / (
                                                    recent_avg_kv_score_merged + recent_avg_kv_all)))
            elif self.k_merge_sel == 4: # keys: kv_score
                keys_heavy.scatter_(dim=2, index=idx_merged_exp,
                                    src=((kv_score_merged * keys_merged) / (kv_score_merged + kv_all)))
                keys_heavy.scatter_add_(dim=2, index=idx_merged_exp,
                                        src=((kv_score_tomerge * keys_tomerge) / (kv_score_merged + kv_all)))
            elif self.k_merge_sel == 5: # keys: key_norm
                keys_heavy.scatter_(dim=2, index=idx_merged_exp,
                                    src=((key_norm_merged * keys_merged) / (key_norm_merged + key_norm_all)))
                keys_heavy.scatter_add_(dim=2, index=idx_merged_exp,
                                        src=((key_norm_tomerge * keys_tomerge) / (key_norm_merged + key_norm_all)))

            if not self.v_only_prune:
                if self.v_merge_sel == 1: # values: N_merge
                    values_heavy.scatter_(dim=2, index=idx_merged_exp,
                                          src=((N_merge_merged * values_merged) / (N_merge_merged + N_tomerge_all)))
                    values_heavy.scatter_add_(dim=2, index=idx_merged_exp,
                                              src=((N_merge_tomerge * values_tomerge) / (N_merge_merged + N_tomerge_all)))
                elif self.v_merge_sel == 3: # values: avg_kv_score
                    # values_heavy.scatter_(dim=2, index=idx_merged_exp,
                    #                       src=((avg_kv_score_merged * values_merged) / (avg_kv_score_merged + avg_kv_all)))
                    # values_heavy.scatter_add_(dim=2, index=idx_merged_exp,
                    #                           src=((avg_kv_score_tomerge * values_tomerge) / (avg_kv_score_merged + avg_kv_all)))
                    values_heavy.scatter_(dim=2, index=idx_merged_exp,
                                          src=((recent_avg_kv_score_merged * values_merged) / (recent_avg_kv_score_merged + recent_avg_kv_all)))
                    values_heavy.scatter_add_(dim=2, index=idx_merged_exp,
                                              src=((recent_avg_kv_score_tomerge * values_tomerge) / (
                                                          recent_avg_kv_score_merged + recent_avg_kv_all)))
                elif self.v_merge_sel == 4: # values: kv_score
                    values_heavy.scatter_(dim=2, index=idx_merged_exp,
                                          src=((kv_score_merged * values_merged) / (kv_score_merged + kv_all)))
                    values_heavy.scatter_add_(dim=2, index=idx_merged_exp,
                                              src=((kv_score_tomerge * values_tomerge) / (kv_score_merged + kv_all)))
                elif self.v_merge_sel == 5: # values: key_norm
                    values_heavy.scatter_(dim=2, index=idx_merged_exp,
                                          src=((key_norm_merged * values_merged) / (key_norm_merged + key_norm_all)))
                    values_heavy.scatter_add_(dim=2, index=idx_merged_exp,
                                              src=((key_norm_tomerge * values_tomerge) / (key_norm_merged + key_norm_all)))

        assert not torch.any(torch.isnan(values_heavy)), f'{values_heavy} has isnan!'
        assert not torch.any(torch.isinf(values_heavy)), f'{values_heavy} has isinf!'

        # if torch.any(N_merge_merged + N_merge_tomerge == 0):
        #     print('N_merge_merged + N_merge_tomerge == 0')
        # if torch.any(key_norm_merged + key_norm_tomerge == 0):
        #     print('key_norm_merged + key_norm_tomerge == 0') # 虚空类中心，合并到zero类中心，这是没问题的

        # update N_merge # 这里应该是mask对应的element的values
        # self.N_merge += torch.sum(mask[..., 0], dim=3, dtype=torch.int)
        self.N_merge.scatter_add_(dim=2, index=idx_merged, src=N_merge_tomerge[..., 0])

        mask = torch.eq(self.N_merge, 0)  # 这些是不用作为N_merge一起加到N_merge的
        flag = torch.any(mask)
        # if flag:
        #     print(f'after: {flag}')

        # update pos_lut
        if prefilling:
            pos_lut = torch.zeros((bsz, num_heads, self.hh_size + self.expand_size), dtype=torch.int, device=keys.device)
            all_idx = torch.arange(0, kv_len).view(1, 1, -1).repeat(bsz, num_heads, 1).to(keys.device)
            idx_heavy = all_idx[~mask_tomerge[..., 0]].view(bsz, num_heads, -1)[:, :, 1:]
            # idx_heavy = torch.topk(kv_score[:,:,1:], k=self.hh_size, dim=-1)[1].sort(dim=-1)[0].long()
            pos_lut.scatter_(dim=2, index=idx_heavy-1, src=torch.arange(1, self.hh_size + 1, device=keys.device,
                                                   dtype=torch.int).view(1, 1, -1).repeat(bsz, num_heads, 1))
            if not self.v_only_prune:
                pos_lut.scatter_(dim=2, index=idx_tomerge-1, src=idx_merged.to(pos_lut.dtype))
        else: # decoding，如果tomerge_size>1，这里是要写for循环的
            assert  tomerge_size == 1

            mask1 = (pos_lut == idx_tomerge)
            pos_lut = torch.where(mask1, idx_merged, pos_lut)
            mask2 = (pos_lut > idx_tomerge)
            pos_lut = torch.where(mask2 & ~mask1, pos_lut * mask2 - torch.tensor(1), pos_lut)

        return keys_heavy, values_heavy, pos_lut

    def _seq_level_prune(self, tomerge_size, pos_lut, key_norm, new_score):
        # pos_lut, key_norm, seq_score, N_merge
        if pos_lut is None:
            return pos_lut, key_norm

        bsz, num_heads, _ = pos_lut.shape # [bsz, num_heads, seq_len]

        evict_num = self.seq_score.shape[2] - self.max_seq_len
        if evict_num > 0:
            if self.class_sel == 6:
                # new_score = self.recent_seq_score
                # idx_toevict = torch.topk(-new_score[:, :, self.sink_size:self.sink_size + self.hh_size], k=evict_num, dim=-1)[1].sort(dim=-1)[0]
                idx_toevict = torch.topk(-new_score[:, :, self.sink_size:-self.recent_size], k=evict_num, dim=-1)[1].sort(dim=-1)[0]
            else:
                idx_toevict = torch.topk(-self.seq_score[:, :, self.sink_size:self.sink_size + self.hh_size], k=evict_num, dim=-1)[1].sort(dim=-1)[0]
            # idx_toevict = torch.topk(-self.seq_score[:, :, self.sink_size:-self.recent_size], k=evict_num, dim=-1)[1].sort(dim=-1)[0]
            mask = torch.ones_like(pos_lut, dtype=torch.bool, device=pos_lut.device)
            mask.scatter_(dim=2, index=idx_toevict, src=torch.zeros_like(idx_toevict, dtype=torch.bool, device=pos_lut.device))
            key_norm = key_norm[mask].view(bsz, num_heads, -1, 1)
            # print(self.seq_score.shape)
            # print(self.seq_score_times.shape)
            self.seq_score = torch.cat((
                self.seq_score[:, :, :self.sink_size],
                self.seq_score[:, :, self.sink_size:- self.recent_size][mask].view(bsz, num_heads, -1),
                self.seq_score[:, :, -self.recent_size:]
            ), dim=-1)
            self.seq_score_times = torch.cat((
                self.seq_score_times[:, :, :self.sink_size],
                self.seq_score_times[:, :, self.sink_size:- self.recent_size][mask].view(bsz, num_heads, -1),
                self.seq_score_times[:, :, -self.recent_size:]
            ), dim=-1)
            self.past_recent_score = torch.cat((
                self.past_recent_score[:, :, :self.sink_size],
                self.past_recent_score[:, :, self.sink_size:- self.recent_size][mask].view(bsz, num_heads, -1),
                self.past_recent_score[:, :, -self.recent_size:]
            ), dim=-1)
            self.past_recent_score_times = torch.cat((
                self.past_recent_score_times[:, :, :self.sink_size],
                self.past_recent_score_times[:, :, self.sink_size:- self.recent_size][mask].view(bsz, num_heads, -1),
                self.past_recent_score_times[:, :, -self.recent_size:]
            ), dim=-1)

            self.cur_recent_score = torch.cat((
                self.cur_recent_score[:, :, :self.sink_size],
                self.cur_recent_score[:, :, self.sink_size:- self.recent_size][mask].view(bsz, num_heads, -1),
                self.cur_recent_score[:, :, -self.recent_size:]
            ), dim=-1)
            self.cur_recent_score_times = torch.cat((
                self.cur_recent_score_times[:, :, :self.sink_size],
                self.cur_recent_score_times[:, :, self.sink_size:- self.recent_size][mask].view(bsz, num_heads, -1),
                self.cur_recent_score_times[:, :, -self.recent_size:]
            ), dim=-1)


            # 合并到虚拟类中心的，将seq_score置为0

            # update N_merge
            # mask2 = (torch.arange(0, self.hh_size).view(1, 1, -1, 1).repeat(bsz, num_heads, 1, 1).to(pos_lut.device)
            #         == idx_toevict.unsqueeze(2)).to(dtype=key_norm.dtype).unsqueeze(-1)  # [bsz, num_heads, hh_size, tomerge_size, 1]
            # self.N_merge -= torch.sum(mask2[..., 0], dim=3, dtype=torch.int)
            self.N_merge = torch.cat((torch.ones_like(self.N_merge[:, :, 0:1]), self.N_merge), dim=2)
            self.N_merge.scatter_add_(dim=2, index=torch.gather(input=pos_lut + 1, dim=2, index=idx_toevict).long(), # 这里有-1
                                      src=torch.full_like(idx_toevict, -1, dtype=self.N_merge.dtype, device=self.N_merge.device))
            self.N_merge = self.N_merge[:, :, 1:]

            # update pos_lut (这里有问题)
            pos_lut = pos_lut[mask].view(bsz, num_heads, -1)

            # seq prune, 有个bug，如果evicted token对应的kv token仅有这一个展开项，这会导致虽然有这个kv entry，但是没有被利用
            # 理论上，应该把这个kv也给替换掉
            # 但是也问题不大，大不了N_merge=0，其他相似token merge到这里，就是一个entry替换

        return pos_lut, key_norm

    def _remove_zero_class(self, keys, values, pos_lut):
        keys = keys[:, :, 1:, :]
        values = values[:, :, 1:, :]
        pos_lut = pos_lut - 1
        self.N_merge = self.N_merge[:, :, 1:]
        return keys, values, pos_lut


    def __call__(self, past_key_values, attn_score_cache, pos_lut, key_norm):

        if past_key_values is None:  # kv为空表示不做kv管理，直接返回
            return None, None, None

        self._update_seq_score(attn_score_cache)

        global decoding_layer
        prefilling = True if pos_lut is None else False
        draw = False
        save_path = f'./outputs/redundancy/{sample_idx//32}/'
        os.makedirs(save_path, exist_ok=True)
        def draw_sparsity(seq_score): # [bsz, num_heads, seq_len]
            # avg score
            txt_name = f'{save_path}heavy_avg_num.txt'
            avg_score = torch.mean(seq_score, dim=-1, keepdim=True)
            with open(txt_name, 'a') as f:
                num = torch.sum((seq_score >= avg_score), dim=-1)[0, :].cpu().numpy()
                f.write(' '.join(map(str, num)))
                f.write('\n')

            # 95% score
            thrd = 0.95
            total_score = torch.sum(seq_score, dim=-1, keepdim=True)
            thrd_score = total_score * thrd
            seq_score_sorted = torch.sort(seq_score, descending=True)[0]
            cum_sums = torch.cumsum(seq_score_sorted, dim=-1)
            thrd_num = (torch.sum(cum_sums < thrd_score, dim=-1)[0, :] + 1).cpu().numpy()

            txt_name = f'{save_path}heavy_thrd_num.txt'
            with open(txt_name, 'a') as f:
                f.write(' '.join(map(str, thrd_num)))
                f.write('\n')

            # plt.figure()
            # plt.suptitle(f'sparsity -- layer {decoding_layer}')
            # cbar_ax = plt.axes([0.92, 0.15, 0.02, 0.7])
            # norm = Normalize(vmin=0, vmax=1)
            # for i in range(32):
            #     plt.subplot(4, 8, i + 1)
            #     sparsity = (seq_score > torch.mean(seq_score, dim=-1, keepdim=True)).view(32, 64, 64).cpu().numpy()
            #     plt.imshow(sparsity[i, :, :], cmap='Reds', norm=norm)
            #     plt.title(f'{i}')
            #     plt.xticks([])
            #     plt.yticks([])
            # plt.colorbar(plt.cm.ScalarMappable(norm=norm, cmap='Reds'), cax=cbar_ax, ticks=[-1, 0, 1])
            # plt.savefig(f'{save_path}L{decoding_layer}_sparsity')
        # if prefilling:
        #     draw_sparsity(self.seq_score)

        bsz, num_heads, input_kv_len, head_dim = past_key_values[0].shape
        tomerge_size = input_kv_len - self.cache_size
        self.expand_size = min(self.seq_score.shape[2], self.max_seq_len) - self.cache_size
        if tomerge_size <= 0 or (self.expand_size <= 0 and self.max_seq_len != self.cache_size):  # 如果还在kv_cache范围内，直接跳过
            return past_key_values, None, None

        key_sink = past_key_values[0][:, :, 0:self.sink_size, :]
        value_sink = past_key_values[1][:, :, 0:self.sink_size, :]
        keys = past_key_values[0][:, :, self.sink_size:-self.recent_size, :]
        values = past_key_values[1][:, :, self.sink_size:-self.recent_size, :]
        key_recent = past_key_values[0][:, :, -self.recent_size:, :]
        value_recent = past_key_values[1][:, :, -self.recent_size:, :]
        # del past_key_values

        # calculate new score
        new_score = self._cal_new_score(prefilling)

        idx_keep = None
        # if prefilling and tomerge_size > self.expand_size:  # kv level prune 仅针对 Prefilling 阶段
        #     keys, values, idx_keep, new_score = self._kv_level_prune(keys, values, new_score)
        #     tomerge_size = self.expand_size
        if prefilling:  # kv level prune 仅针对 Prefilling 阶段 # todo: 不知道为什么一定要进这个函数才正常输出
            keys, values, idx_keep, new_score = self._kv_level_prune(keys, values, new_score)
            tomerge_size = self.expand_size

        # ====== all keys analysis ======
        def all_kv_analysis(keys, values, desp):
            keys_norm = torch.norm(keys, dim=-1, keepdim=True)
            values_norm = torch.norm(values, dim=-1, keepdim=True)
            normed_keys = keys / keys_norm  # [bsz, num_heads, kv_len, head_dim]
            normed_values = values / values_norm
            key_similarity = normed_keys @ normed_keys.transpose(2, 3)
            value_similarity = normed_values @ normed_values.transpose(2, 3)
            key_similarity = torch.tril(key_similarity)
            value_similarity = torch.tril(value_similarity)
            key_similarity = key_similarity.cpu().numpy()
            value_similarity = value_similarity.cpu().numpy()

            import matplotlib.pyplot as plt
            from matplotlib.colors import Normalize
            norm = Normalize(vmin=-1, vmax=1)

            # plt.figure()
            # plt.imshow(key_similarity[0, 0, ...], cmap='bwr', norm=norm)
            # plt.colorbar(norm=norm, ticks=[-1, 0, 1])
            # plt.title(f'key sim 0')
            # plt.show()

            plt.figure()
            plt.suptitle(f'{desp} key similarity -- layer {decoding_layer}')
            cbar_ax = plt.axes([0.92, 0.15, 0.02, 0.7])
            for i in range(32):
                plt.subplot(4, 8, i+1)
                plt.imshow(key_similarity[0, i, ...] > 0.9, cmap='bwr', norm=norm)
                plt.title(f'{i}')
                plt.xticks([])
                plt.yticks([])
            plt.colorbar(plt.cm.ScalarMappable(norm=norm, cmap='bwr'), cax=cbar_ax, ticks=[-1, 0, 1])
            plt.savefig(f'{save_path}L{decoding_layer}_key_{desp}')
            # plt.show()

            # plt.figure()
            # plt.suptitle(f'{desp} value similarity -- layer {decoding_layer}')
            # cbar_ax = plt.axes([0.92, 0.15, 0.02, 0.7])
            # for i in range(32):
            #     plt.subplot(4, 8, i+1)
            #     plt.imshow(value_similarity[0, i, ...], cmap='bwr', norm=norm)
            #     plt.title(f'{i}')
            #     plt.xticks([])
            #     plt.yticks([])
            # plt.colorbar(plt.cm.ScalarMappable(norm=norm, cmap='bwr'), cax=cbar_ax, ticks=[-1, 0, 1])
            # plt.savefig(f'{save_path}L{decoding_layer}_value_{desp}')
            # # plt.show()
        # if draw and prefilling:
        # all_kv_analysis(past_key_values[0], past_key_values[1], desp=f'All KV({input_kv_len})')

        # self.past_recent_score += self.cur_recent_score
        # self.past_recent_score_times += self.cur_recent_score_times


        # ====== heavy keys analysis ======
        # if draw and prefilling:
        # all_kv_analysis(keys, values, desp=f'Heavy KV({self.hh_size})') # without normalization

        if prefilling: # prefilling
            keys, key_norm = self._init_compress_var(keys)
        else: # decoding
            keys, key_norm, pos_lut = self._append_compress_var(keys, key_norm, pos_lut, tomerge_size)

        # if self.expand_size != 0:
        if tomerge_size != 0:
            pos_lut, key_norm = self._seq_level_prune(tomerge_size, pos_lut, key_norm, new_score)
        kv_score, recent_kv_score, new_kv_score, key_norm_sum = self._cal_kv_score(pos_lut, key_norm, tomerge_size, new_score)
        avg_kv_score, recent_avg_kv_score = self._cal_avg_kv_score(pos_lut, tomerge_size)
        keys, key_norm_sum, values, pos_lut, kv_score, avg_kv_score, recent_kv_score, recent_avg_kv_score, new_kv_score = (
            self._add_zero_class(keys, key_norm_sum, values, pos_lut, kv_score, avg_kv_score, recent_kv_score, recent_avg_kv_score, new_kv_score))
        keys, values, pos_lut = self._kv_level_merge(tomerge_size, kv_score, keys, values, key_norm_sum, pos_lut, avg_kv_score, recent_kv_score, recent_avg_kv_score, new_kv_score)

        # ====== compressed keys analysis ======
        def compressed_kv_analysis(key_similarity):
            max_key_sim = torch.max(key_similarity, dim=-1) # [bsz, num_heads, tomerge_size]
            txt_name = f'{save_path}key_sim_num.txt'
            with open(txt_name, 'a') as f:
                num = torch.sum((max_key_sim[0] >= 0.9), dim=-1)[0, :].cpu().numpy()
                f.write(' '.join(map(str, num)))
                f.write('\n')
            # key_similarity = (key_similarity > 0.9).cpu().numpy() # [bsz, num_heads, tomerge_size, heavy_size]
            # norm = Normalize(vmin=0, vmax=1)
            # plt.figure()
            # plt.suptitle(f'heavy @ to_merge similarity -- layer {decoding_layer}')
            # cbar_ax = plt.axes([0.92, 0.15, 0.02, 0.7])
            # for i in range(32):
            #     plt.subplot(4, 8, i+1)
            #     plt.imshow(key_similarity[0, i, ...].T, cmap='Reds')
            #     plt.title(f'{i}')
            #     plt.xticks([])
            #     plt.yticks([])
            # plt.colorbar(plt.cm.ScalarMappable(norm=norm, cmap='Reds'), cax=cbar_ax, ticks=[-1, 0, 1])
            # plt.savefig(f'{save_path}L{decoding_layer}_merge_sim({self.hh_size}_{self.expand_size})')
            # plt.show()

        # if draw and prefilling:
        # if prefilling:
        #     compressed_kv_analysis(key_similarity)
        # if sample_idx//32 >= 10:
        #     exit()

        def err_analysis(past_key_values, keys, key_norm, values, pos_lut, idx_keep):
            keys_ori = past_key_values[0][:, :, self.sink_size:-self.recent_size, :]
            values_ori = past_key_values[1][:, :, self.sink_size:-self.recent_size, :]
            head_dim = keys.shape[-1]
            if idx_keep is None:
                idx_keep = torch.topk(input=self.seq_score[:, :, self.sink_size:-self.recent_size],
                                      k=self.hh_size + self.expand_size)[1].sort(dim=-1)[0]
            idx_heavy = torch.topk(input=self.seq_score[:, :, self.sink_size:-self.recent_size],
                                   k=self.hh_size)[1].sort(dim=-1)[0]
            mask_heavy = torch.zeros_like(self.seq_score[:, :, self.sink_size:-self.recent_size], dtype=torch.bool, device=self.seq_score.device)
            mask_heavy.scatter_(dim=2, index=idx_heavy, src=torch.ones_like(idx_heavy, dtype=torch.bool, device=self.seq_score.device))
            keys_ori = torch.gather(keys_ori, 2, idx_keep.unsqueeze(-1).repeat(1, 1, 1, head_dim).long())
            values_ori = torch.gather(values_ori, 2, idx_keep.unsqueeze(-1).repeat(1, 1, 1, head_dim).long())
            keys_heavy_ori = torch.gather(keys_ori, 2, idx_heavy.unsqueeze(-1).repeat(1, 1, 1, head_dim).long())
            values_heavy_ori = torch.gather(values_ori, 2, idx_heavy.unsqueeze(-1).repeat(1, 1, 1, head_dim).long())

            # expand key and value
            head_dim = keys.shape[-1]
            keys[:, :, 0, :] = torch.zeros_like(keys[:, :, 0, :])
            values[:, :, 0, :] = torch.zeros_like(values[:, :, 0, :])
            keys_expanded = key_norm * torch.gather(keys, 2, pos_lut.unsqueeze(-1).expand(-1, -1, -1, head_dim).long())
            values_expanded = torch.gather(values, 2, pos_lut.unsqueeze(-1).expand(-1, -1, -1, head_dim).long())
            keys_heavy_expanded = torch.gather(keys_expanded, 2, idx_heavy.unsqueeze(-1).repeat(1, 1, 1, head_dim).long())
            values_heavy_expanded = torch.gather(values_expanded, 2, idx_heavy.unsqueeze(-1).repeat(1, 1, 1, head_dim).long())

            keys_expanded_norm = torch.norm(keys_expanded, dim=-1, keepdim=True)
            values_expanded_norm = torch.norm(values_expanded, dim=-1, keepdim=True)
            keys_expanded_normed = keys_expanded / key_norm
            values_expanded_normed = values_expanded / values_expanded_norm

            keys_ori_norm = torch.norm(keys_ori, dim=-1, keepdim=True)
            values_ori_norm = torch.norm(values_ori, dim=-1, keepdim=True)
            keys_ori_normed = keys_ori / key_norm
            values_ori_normed = values_ori / values_ori_norm

            prune_mask = (values_expanded_norm == 0).repeat(1,1,1,keys.shape[-1])

            # 1 kv cosine similarity
            key_sim = torch.sum(keys_expanded_normed * keys_ori_normed, dim=-1) # 含0
            value_sim = torch.sum(values_expanded_normed * values_ori_normed, dim=-1) # 含nan
            key_sim = torch.where(prune_mask[..., 0], torch.zeros_like(key_sim), key_sim)
            value_sim = torch.where(prune_mask[..., 0], torch.zeros_like(value_sim), value_sim)

            key_heavy_sim = key_sim[mask_heavy].view(1, 32, -1)
            value_heavy_sim = value_sim[mask_heavy].view(1, 32, -1)

            # 2 kv norm (k norm: the same)
            k_norm_err = torch.abs(keys_expanded_norm / keys_ori_norm - 1)
            v_norm_err = torch.abs(values_expanded_norm / values_ori_norm - 1)
            k_norm_err = torch.where(prune_mask[..., 0:1], torch.zeros_like(k_norm_err), k_norm_err)
            v_norm_err = torch.where(prune_mask[..., 0:1], torch.zeros_like(v_norm_err), v_norm_err)

            k_heavy_norm_err = k_norm_err[mask_heavy].view(1, 32, -1)
            v_heavy_norm_err = v_norm_err[mask_heavy].view(1, 32, -1)

            # 3 err
            keys_delta = torch.abs(keys_ori - keys_expanded)
            values_delta = torch.abs(values_ori - values_expanded)
            keys_delta = torch.where(prune_mask, torch.zeros_like(keys_delta), keys_delta)
            values_delta = torch.where(prune_mask, torch.zeros_like(values_delta), values_delta)
            keys_err = torch.norm(keys_delta, dim=-1) / torch.norm(keys_ori, dim=-1) # [bsz, num_heads, kv_len]
            values_err = torch.norm(values_delta, dim=-1) / torch.norm(values_ori, dim=-1)

            keys_heavy_err = keys_err[mask_heavy].view(1, 32, -1)
            values_heavy_err = values_err[mask_heavy].view(1, 32, -1)

            # 统计一下total num, pruned number
            total_token_num = key_norm.view(-1).shape[0]
            pruned_token_num = torch.nonzero(prune_mask[..., 0]).shape[0]
            print(f'decoding_times {decoding_times}, decoding_layer {decoding_layer} \n  '
                  f'-- total token number {total_token_num}, heavy token number {self.hh_size*32} ({(self.hh_size*32/total_token_num):.2f}), '
                  f'pruned token number {pruned_token_num} ({(pruned_token_num/total_token_num):.2f})')

            # 分析heavy kv的变化

            # 后续可以针对这几项分析结果画直方图，来展示分布情况，先把v norm加上试试看

            # fig1 -- 直方图
            # 3, 2  (1, 32, 512)
            # key_sim, value_sim
            # k_norm_err, v_norm_err
            # keys_err, values_err

            # fig2 -- 误差大小图

            import matplotlib.pyplot as plt
            from matplotlib.colors import Normalize
            norm = Normalize(vmin=0, vmax=1)
            plt.figure()
            plt.subplot(7, 1, 1)
            plt.imshow((~prune_mask[0, ..., 0]).cpu().numpy(), cmap='Reds', norm=norm)
            plt.title('keep mask')
            plt.subplot(7, 1, 2)
            plt.imshow(key_sim[0, ...].cpu().numpy(), cmap='Reds', norm=norm)
            plt.title('key_sim')
            plt.subplot(7, 1, 3)
            plt.imshow(value_sim[0, ...].cpu().numpy(), cmap='Reds', norm=norm)
            plt.title('value_sim')
            plt.subplot(7, 1, 4)
            plt.imshow(k_norm_err[0, ...].cpu().numpy(), cmap='Reds', norm=norm)
            plt.title('k_norm_err')
            plt.subplot(7, 1, 5)
            plt.imshow(v_norm_err[0, ...].cpu().numpy(), cmap='Reds', norm=norm)
            plt.title('v_norm_err')
            plt.subplot(7, 1, 6)
            plt.imshow(keys_err[0, ...].cpu().numpy(), cmap='Reds', norm=norm)
            plt.title('keys_err')
            plt.subplot(7, 1, 7)
            plt.imshow(values_err[0, ...].cpu().numpy(), cmap='Reds', norm=norm)
            plt.title('values_err')
            plt.suptitle(f'{decoding_times}-{decoding_layer}')
            plt.colorbar(plt.cm.ScalarMappable(norm=norm, cmap='Reds'))
            save_path = f'./outputs/err/map{self.k_merge_sel}{self.v_merge_sel}{self.class_sel}/'
            os.makedirs(save_path, exist_ok=True)
            plt.savefig(f'{save_path}L{decoding_layer}_keep.png')
            plt.close()

            # import matplotlib.pyplot as plt
            # from matplotlib.colors import Normalize
            # norm = Normalize(vmin=0, vmax=1)
            # plt.figure()
            # plt.subplot(7, 1, 1)
            # plt.imshow((mask_heavy[0, ...]).cpu().numpy(), cmap='Reds', norm=norm)
            # plt.title('keep mask')
            # plt.subplot(7, 1, 2)
            # plt.imshow(key_heavy_sim[0, ...].cpu().numpy(), cmap='Reds', norm=norm)
            # plt.title('key_heavy_sim')
            # plt.subplot(7, 1, 3)
            # plt.imshow(value_heavy_sim[0, ...].cpu().numpy(), cmap='Reds', norm=norm)
            # plt.title('value_heavy_sim')
            # plt.subplot(7, 1, 4)
            # plt.imshow(k_heavy_norm_err[0, ...].cpu().numpy(), cmap='Reds', norm=norm)
            # plt.title('k_heavy_norm_err')
            # plt.subplot(7, 1, 5)
            # plt.imshow(v_heavy_norm_err[0, ...].cpu().numpy(), cmap='Reds', norm=norm)
            # plt.title('v_heavy_norm_err')
            # plt.subplot(7, 1, 6)
            # plt.imshow(keys_heavy_err[0, ...].cpu().numpy(), cmap='Reds', norm=norm)
            # plt.title('keys_heavy_err')
            # plt.subplot(7, 1, 7)
            # plt.imshow(values_heavy_err[0, ...].cpu().numpy(), cmap='Reds', norm=norm)
            # plt.title('values_heavy_err')
            # plt.suptitle(f'{decoding_times}-{decoding_layer}')
            # plt.colorbar(plt.cm.ScalarMappable(norm=norm, cmap='Reds'))
            # save_path = f'./outputs/err/heavy_map{self.k_merge_sel}{self.v_merge_sel}{self.class_sel}/'
            # os.makedirs(save_path, exist_ok=True)
            # plt.savefig(f'{save_path}L{decoding_layer}_keep.png')
            # plt.close()

            if decoding_times == 0 and decoding_layer == 31:
                exit()

            print('')

        # err_analysis(past_key_values, keys, key_norm, values, pos_lut, idx_keep)

        keys, values, pos_lut = self._remove_zero_class(keys, values, pos_lut)

        # self.past_recent_score -= self.cur_recent_score
        # self.past_recent_score_times -= self.cur_recent_score_times

        keys = torch.cat((key_sink, keys, key_recent), dim=-2)
        values = torch.cat((value_sink, values, value_recent), dim=-2)

        return (keys, values), pos_lut, key_norm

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

    def _clean_scores(self):
        self.N_merge = None
        self.seq_score = None
        self.seq_score_times = None
        self.past_recent_score = None
        self.past_recent_score_times = None
        self.cur_recent_score = None
        self.cur_recent_score_times = None
        self.recent_acc_num = None
        self.first_compression = True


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
        if hasattr(config, 'v_only_prune'):
            self.v_only_prune = config.v_only_prune
        else:
            self.v_only_prune = False
        if hasattr(config, 'layer_alloc'):
            self.layer_alloc = config.layer_alloc
        else:
            self.layer_alloc = False
        if hasattr(config, 'kernel_size'):
            kernel_size = config.kernel_size
        else:
            kernel_size = 7
        if hasattr(config, 'pooling'):
            pooling = config.pooling
        else:
            pooling = 'mean'

        global init_decoding_layer
        self.init_decoding_layer = 32 - 1 - init_decoding_layer  # layer是倒序初始化的
        if self.layer_alloc:
            alloc_ratio = get_layer_alloc(self.init_decoding_layer, heavy_layer_ratio=3, heavy_layer_num=2,
                                          layer_num=32)
            # alloc_ratio = get_layer_alloc(decoding_layer, heavy_layer_ratio=4, heavy_layer_num=3, layer_num=32)
        else:
            alloc_ratio = 1
        init_decoding_layer = (init_decoding_layer + 1) % 32

        self.sink_size = config.sink_size
        self.hh_size = int(config.hh_size * alloc_ratio)
        self.recent_size = int(config.recent_size * alloc_ratio)
        self.cache_size = self.sink_size + self.hh_size + self.recent_size
        self.max_seq_len = int(config.max_seq_len * alloc_ratio)
        self.protect_size = int(self.protect_size * alloc_ratio)
        self.pos_lut = None
        self.key_norm = None

        self.kv_cache = MergeKVCache_LayerWise(
            sink_size=self.sink_size,
            hh_size=self.hh_size,
            recent_size=self.recent_size,
            max_seq_len=self.max_seq_len,
            sim_thrd=config.sim_thrd,
            class_sel=config.class_sel,
            k_merge_sel=config.k_merge_sel,
            v_merge_sel=config.v_merge_sel,
            protect_size=self.protect_size,
            recent_win=self.recent_win,
            kernel_size=kernel_size,
            pooling=pooling,
            v_only_prune=self.v_only_prune,
            k_seq_dim=2,
            v_seq_dim=2,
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
            past_key_values_length = self.pos_lut.shape[-1] + self.sink_size + self.recent_size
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
                    past_key_value_tuple[0][:, :, :self.sink_size, :],
                    self.key_norm * torch.gather(
                        torch.cat((torch.zeros_like(past_key_value_tuple[0][:, :, 0:1, :]), past_key_value_tuple[0][:, :, self.sink_size:-self.recent_size, :]), dim=2),
                        2, self.pos_lut.unsqueeze(-1).expand(-1, -1, -1, self.head_dim).long()),
                    past_key_value_tuple[0][:, :, -self.recent_size:, :],
                    key_states), dim=2)
                value_states = torch.cat((
                    past_key_value_tuple[1][:, :, :self.sink_size, :],
                    torch.gather(
                        torch.cat((torch.zeros_like(past_key_value_tuple[1][:, :, 0:1, :]), past_key_value_tuple[1][:, :, self.sink_size:-self.recent_size, :]), dim=2),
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

        # 根据model类型来设置这两个参数
        # if self.model_name == 'longchat-7b-v1.5-32k': # 原来只有longchat
        if 'instruct' in self.model_name.lower() or 'longchat' in self.model_name.lower(): # 原来只有longchat
            # sample_step = 16
            # intercept_len = 8000
            intercept_len = 8000
            if past_key_values_length == 0:
                self.sample_step = int(q_len * q_len / 8000 / 8000) + 1
            sample_step = self.sample_step
        else:  # 'Llama-2-7b-chat-hf', 'Meta-Llama-3-8B-Instruct'
            sample_step = 1
            intercept_len = 8000
        if past_key_values_length == 0:
            if q_len <= intercept_len:  # small prefilling
                # print('small prefilling - calculate all')
                attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(self.head_dim)

                mask = ((value_states[..., 0:1] == 0) & (value_states[..., 1:2] == 0)).transpose(2, 3)
                mask = mask * torch.full_like(attn_weights, torch.finfo(attn_weights.dtype).min)
                attn_weights = attn_weights + mask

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
            else:  # large prefilling (之前用的采样)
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

                mask = ((value_states[..., 0:1] == 0) & (value_states[..., 1:2] == 0)).transpose(2, 3)
                mask = mask * torch.full_like(attn_weights, torch.finfo(attn_weights.dtype).min)
                attn_weights = attn_weights + mask

                attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
        else:  # decoding
            # print('decoding - calculate all')
            assert q_len == 1
            attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(self.head_dim)

            mask = ((value_states[..., 0:1] == 0) & (value_states[..., 1:2] == 0)).transpose(2, 3)
            mask = mask * torch.full_like(attn_weights, torch.finfo(attn_weights.dtype).min)
            attn_weights = attn_weights + mask

            attn_weights = attn_weights + attention_mask
            attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)

        # todo: 1) test time for self.kv_cache
        # time1_start = time.time()
        if use_cache:
            past_key_value_tuple, self.pos_lut, self.key_norm = self.kv_cache(
                past_key_value_tuple, attn_weights.detach().clone()[:, 0::self.num_key_value_groups, :, :], self.pos_lut, self.key_norm)
            cache_kwargs = {"sin": sin, "cos": cos, 'set_seen_tokens': kv_seq_len}
            past_key_value.update(past_key_value_tuple[0], past_key_value_tuple[1], self.layer_idx, cache_kwargs)
        # time1_end = time.time()
        # time1 = time1_end - time1_start

        if past_key_values_length != 0: # decoding
            attn_output = torch.matmul(attn_weights, value_states)
            if attn_output.size() != (bsz, self.num_heads, q_len, self.head_dim):
                raise ValueError(
                    f"`attn_output` should be of size {(bsz, self.num_heads, q_len, self.head_dim)}, but is"
                    f" {attn_output.size()}"
                )
            attn_output = attn_output.transpose(1, 2).contiguous()
            attn_output = attn_output.reshape(bsz, q_len, self.hidden_size)
        else: # prefilling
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

        # # 打开一个文件，将time1,2,3输出到文件
        # time_output_path = f'./outputs/time/MyAlg_time_analysis.txt'
        # if not os.path.exists(os.path.dirname(time_output_path)):
        #     os.makedirs(os.path.dirname(time_output_path))
        # with open(time_output_path, "a") as f:
        #     f.write(f"{time1}, {time2}, {time3}\n")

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