import torch
import triton
from tqdm import tqdm
from transformers import set_seed
set_seed(42)

from torch_attention import torch_attn_func, torch_attn_score_func, torch_decoding
from flash_attn import flash_attn_func
from flash_attn_score import flash_attn_func_tk , _flash_attn_forward_score, flash_attn_score_func_tk # tk means triton kernel





if __name__ == "__main__":
    # config
    is_causal = True # False时，可以设置q的长度为1
    B, H, SEQ_LEN, D = 1, 1, 17, 17
    test_times = 1

    # warmup
    for idx in tqdm(range(test_times)):
        q = torch.randn(B, H, SEQ_LEN, D, device="cuda", dtype=torch.float16)
        k = torch.randn(B, H, SEQ_LEN, D, device="cuda", dtype=torch.float16)
        v = torch.randn(B, H, SEQ_LEN, D, device="cuda", dtype=torch.float16)

        if q.shape[2] == 1:
            assert is_causal == False, "in decoding stage, please set is_causal=False"

        # print('computing **attention** use torch')
        # fa_torch_o = torch_attn_func(q, k, v, is_causal)
        #
        # print('computing **attention** use flash_attn_func')
        # fa_cuda_o = flash_attn_func(
        #     q.transpose(1, 2), k.transpose(1, 2), v.transpose(1,2),
        #     0.0, softmax_scale=None, causal=is_causal
        # ).transpose(1, 2)
        #
        # print('computing **attention** use flash_attn_triton_decoding')
        # bias, causal, softmax_scale = None, is_causal, None
        # fa_triton_o = flash_attn_func_tk(q.transpose(1, 2), # .contiguous(), 但不是这个原因
        #                            k.transpose(1, 2),
        #                            v.transpose(1, 2),
        #                            bias, causal, softmax_scale).transpose(1, 2)
        #
        # triton.testing.assert_close(fa_cuda_o, fa_torch_o)
        # triton.testing.assert_close(fa_triton_o, fa_torch_o)
        # print(f'[{idx}] pass triton.testing.assert_close: fa_torch_o == fa_cuda_o == fa_triton_o')

        bias, causal, softmax_scale = None, is_causal, None
        score_type = 'glo-loc'
        win_size = 32
        rtol = 0.01
        atol = 0.05

        print('computing **glo-loc score** use torch')
        attn_torch_o, score_torch_o = torch_attn_score_func(q, k, v, is_causal, score_type, win_size)
        # attn_torch_o, score_torch_o = torch_decoding(q, k, v, is_causal=is_causal, score_type='glo-loc', win_size=32)

        print('computing **glo-loc score** use triton')
        attn_triton_o, score_triton_o = flash_attn_score_func_tk(q.transpose(1, 2),
                                                                       k.transpose(1, 2),
                                                                       v.transpose(1, 2),
                                                                       bias, causal, softmax_scale,
                                                                       score_type, win_size)
        attn_triton_o = attn_triton_o.transpose(1, 2)
        print(attn_triton_o)

        triton.testing.assert_close(attn_torch_o, attn_triton_o)
        triton.testing.assert_close(score_torch_o, score_triton_o)
        print(f'[{idx}] pass triton.testing.assert_close: attn_torch_o == attn_triton_o, score_torch_o == score_triton_o')

        # test_score_correctness()