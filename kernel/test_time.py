import torch
import triton
from tqdm import tqdm
from transformers import set_seed
set_seed(42)

from torch_attention import torch_attn_func, torch_attn_score_func, torch_decoding, torch_loc_score_func
from flash_attn import flash_attn_func
from flash_attn_score import flash_attn_func_tk , _flash_attn_forward_score, flash_attn_score_func_tk # tk means triton kernel



def calcuate_compute_time(B, H, SEQ_LEN, D, is_causal, test_times, warmup_times):
    # prepare qkv
    q_list = []
    k_list = []
    v_list = []
    for i in range(test_times):
        q_list.append(torch.randn(B, H, SEQ_LEN, D, device="cuda", dtype=torch.float16))
        k_list.append(torch.randn(B, H, SEQ_LEN, D, device="cuda", dtype=torch.float16))
        v_list.append(torch.randn(B, H, SEQ_LEN, D, device="cuda", dtype=torch.float16))

    # print(f'********* testing torch implemented attention (is_causal={is_causal}) *********')
    # time_list = []
    # for i in range(test_times):
    #     q = q_list[i]
    #     k = k_list[i]
    #     v = v_list[i]
    #
    #     # 创建CUDA事件
    #     start_event = torch.cuda.Event(enable_timing=True)
    #     end_event = torch.cuda.Event(enable_timing=True)
    #
    #     # 记录操作开始时间
    #     start_event.record()
    #     # 执行一个GPU上的操作 ---------------
    #     fa_torch_o = torch_attn_func(q, k, v, is_causal)
    #     # 记录操作结束时间
    #     end_event.record()
    #     # 等待事件完成，以便获取时间
    #     torch.cuda.synchronize()
    #     # 计算并打印操作耗时（单位：毫秒）
    #     elapsed_time_ms = start_event.elapsed_time(end_event)
    #     # print(f"[{i}] torch attention, Elapsed time: {elapsed_time_ms} ms")
    #     time_list.append(elapsed_time_ms)
    # time_list = time_list[warmup_times:]
    # print(f"avg time: {sum(time_list) / len(time_list)}")


    ###################################################################


    print(f'********* testing cuda implemented flash-attn (is_causal={is_causal}) *********')
    time_list = []
    for i in range(test_times):
        q = q_list[i]
        k = k_list[i]
        v = v_list[i]

        # 创建CUDA事件
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)

        # 记录操作开始时间
        start_event.record()
        # 执行一个GPU上的操作 ---------------
        fa_cuda_o = flash_attn_func(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
            0.0, softmax_scale=None, causal=is_causal
        ).transpose(1, 2)
        # 记录操作结束时间
        end_event.record()
        # 等待事件完成，以便获取时间
        torch.cuda.synchronize()
        # 计算并打印操作耗时（单位：毫秒）
        elapsed_time_ms = start_event.elapsed_time(end_event)
        # print(f"[{i}] cuda fa, Elapsed time: {elapsed_time_ms} ms")
        time_list.append(elapsed_time_ms)
    time_list = time_list[warmup_times:]
    print(f"avg time: {sum(time_list)/len(time_list)}")


    ###################################################################


    print(f'********* testing triton implemented flash-attn (is_causal={is_causal}) *********')
    bias, causal, softmax_scale = None, is_causal, None
    time_list = []
    for i in range(test_times):
        q = q_list[i]
        k = k_list[i]
        v = v_list[i]

        # 创建CUDA事件
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)

        # 记录操作开始时间
        start_event.record()
        # 执行一个GPU上的操作 ---------------
        fa_triton_o = flash_attn_func_tk(q.transpose(1, 2),  # .contiguous(), 但不是这个原因
                                         k.transpose(1, 2),
                                         v.transpose(1, 2),
                                         bias, causal, softmax_scale).transpose(1, 2)
        # 记录操作结束时间
        end_event.record()
        # 等待事件完成，以便获取时间
        torch.cuda.synchronize()
        # 计算并打印操作耗时（单位：毫秒）
        elapsed_time_ms = start_event.elapsed_time(end_event)
        # print(f"triton fa, Elapsed time: {elapsed_time_ms} ms")
        time_list.append(elapsed_time_ms)
    time_list = time_list[warmup_times:]
    print(f"avg time: {sum(time_list) / len(time_list)}")


    ###################################################################


    # print(f'********* testing torch implemented flash-attn with score (is_causal={is_causal}) *********')
    # bias, causal, softmax_scale = None, is_causal, None
    # score_type, win_size = 'glo-loc', 32
    # time_list = []
    # for i in range(test_times):
    #     q = q_list[i]
    #     k = k_list[i]
    #     v = v_list[i]
    #
    #     # 创建CUDA事件
    #     start_event = torch.cuda.Event(enable_timing=True)
    #     end_event = torch.cuda.Event(enable_timing=True)
    #
    #     # 记录操作开始时间
    #     start_event.record()
    #     # 执行一个GPU上的操作 ---------------
    #     attn_torch_o, score_torch_o = torch_attn_score_func(q, k, v, is_causal, score_type, win_size)
    #     # attn_torch_o, score_torch_o = torch_loc_score_func(q, k, v, is_causal, score_type, win_size)
    #     # 记录操作结束时间
    #     end_event.record()
    #     # 等待事件完成，以便获取时间
    #     torch.cuda.synchronize()
    #     # 计算并打印操作耗时（单位：毫秒）
    #     elapsed_time_ms = start_event.elapsed_time(end_event)
    #     # print(f"torch fa with score, Elapsed time: {elapsed_time_ms} ms")
    #     time_list.append(elapsed_time_ms)
    # time_list = time_list[warmup_times:]
    # print(f"avg time: {sum(time_list) / len(time_list)}")


    ###################################################################


    print(f'********* testing triton implemented flash-attn with score (is_causal={is_causal}) *********')
    bias, causal, softmax_scale = None, is_causal, None
    score_type, win_size = 'glo-loc', 32
    time_list = []
    for i in range(test_times):
        q = q_list[i]
        k = k_list[i]
        v = v_list[i]

        # 创建CUDA事件
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)

        # 记录操作开始时间
        start_event.record()
        # 执行一个GPU上的操作 ---------------o, lse, softmax_scale, score
        # attn_triton_o, score_triton_o = flash_attn_score_func_tk(q.transpose(1, 2),
        #                                                                 k.transpose(1, 2),
        #                                                                 v.transpose(1, 2),
        #                                                                 bias, causal, softmax_scale,
        #                                                                 score_type, win_size)
        attn_triton_o, _, _, score_triton_o = _flash_attn_forward_score(q.transpose(1, 2),
                                                                 k.transpose(1, 2),
                                                                 v.transpose(1, 2),
                                                                 bias, causal, softmax_scale,
                                                                 score_type, win_size)
        attn_triton_o = attn_triton_o.transpose(1, 2)
        # 记录操作结束时间
        end_event.record()
        # 等待事件完成，以便获取时间
        torch.cuda.synchronize()
        # 计算并打印操作耗时（单位：毫秒）
        elapsed_time_ms = start_event.elapsed_time(end_event)
        # print(f"triton fa with score, Elapsed time: {elapsed_time_ms} ms")
        time_list.append(elapsed_time_ms)
    time_list = time_list[warmup_times:]
    print(f"avg time: {sum(time_list) / len(time_list)}")


if __name__ == "__main__":
    # config
    B, H, SEQ_LEN, D = 1, 32, 4096, 128
    is_causal = True  # False时，可以设置q的长度为1
    test_times, warmup_times = 105, 5
    calcuate_compute_time(B, H, SEQ_LEN, D, is_causal, test_times, warmup_times)

