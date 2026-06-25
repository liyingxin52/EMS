
import argparse
import copy
import json
import random
import time

import numpy as np
import torch
import transformers
from accelerate import load_checkpoint_and_dispatch
from tqdm import tqdm
import os
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig, LlamaConfig, MistralConfig
from datasets import load_dataset
from torch.nn import CrossEntropyLoss
from streaming_llm.kv_cache import StartRecentKVCache

# todo: 重写，在utils_longbench中实现
# from utils_lm_eval.modify_llama_myalg_fixBudget_new4ppl import convert_kvcache_llama_MyAlg, MyAlgLlamaAttention_streaming
# from utils_lm_eval.modify_llama_myalg_fixBudget_new4ppl_fa import convert_kvcache_llama_MyAlg, MyAlgLlamaAttention_streaming
from utils_lm_eval.modify_llama_myalg_fixBudget_new4ppl_tk_simplify_merge import convert_kvcache_llama_MyAlg, MyAlgLlamaAttention_streaming
# from utils_lm_eval.modify_llama_myalg_fixBudget_new4ppl_fa_simplify2 import convert_kvcache_llama_MyAlg, MyAlgLlamaAttention_streaming
# from utils_lm_eval.modify_llama_myalg_fixBudget_new4ppl_fa_simplify2 import convert_kvcache_llama_MyAlg, MyAlgLlamaAttention_streaming
# from utils_lm_eval.modify_llama_h2o_fixBudget import convert_kvcache_llama_heavy_recent, H2OLlamaAttention_streaming
from utils_lm_eval.modify_llama_h2o_fixBudget_fa import convert_kvcache_llama_heavy_recent, H2OLlamaAttention_streaming
# from utils_lm_eval.modify_llama_sink_fixBudget import convert_kvcache_llama_sink, SinkLlamaAttention_streaming
from utils_lm_eval.modify_llama_sink_fixBudget_fa import convert_kvcache_llama_sink, SinkLlamaAttention_streaming
# from utils_lm_eval.modify_llama_cam_fixBudget import convert_kvcache_llama_cam, CAMLlamaAttention_streaming
from utils_lm_eval.modify_llama_cam_fixBudget_fa import convert_kvcache_llama_cam, CAMLlamaAttention_streaming
# from utils_lm_eval.modify_llama_snapkv_fixBudget import convert_kvcache_llama_SnapKV, SnapKVLlamaAttention_streaming
from utils_lm_eval.modify_llama_snapkv_fixBudget_fa import convert_kvcache_llama_SnapKV, SnapKVLlamaAttention_streaming

from utils_lm_eval.modify_mistral_myalg_fixBudget_new4ppl_fa_simplify import convert_kvcache_mistral_MyAlg, MyAlgMistralAttention_streaming
from utils_lm_eval.modify_mistral_sink_fixBudget_fa import convert_kvcache_mistral_sink, SinkMistralAttention_streaming
from utils_lm_eval.modify_mistral_h2o_fixBudget_fa import convert_kvcache_mistral_heavy_recent, H2OMistralAttention_streaming
from utils_lm_eval.modify_mistral_snapkv_fixBudget_fa import convert_kvcache_mistral_SnapKV, SnapKVMistralAttention_streaming
from utils_lm_eval.modify_mistral_cam_fixBudget_fa import convert_kvcache_mistral_cam, CAMMistralAttention_streaming

from importlib.metadata import version
transformers_version = version("transformers")
assert transformers_version in ['4.37.0'], f"require transformers 4.37.0, but transformer version is {transformers_version}"
from utils_lm_eval.modify_llama_utils import replace_llama
from utils_lm_eval.modify_mistral_utils import replace_mistral

device = "cuda"

ENABLE_Sink_FUNCTIONS = {
    "llama": convert_kvcache_llama_sink,
    "mistral": convert_kvcache_mistral_sink,
    # "opt": convert_kvcache_opt_heavy_recent,
    # "gpt_neox": convert_kvcache_gpt_neox_heavy_recent,
}

ENABLE_Heavy_Hitter_FUNCTIONS = {
    "llama": convert_kvcache_llama_heavy_recent,
    "mistral": convert_kvcache_mistral_heavy_recent,
    # "opt": convert_kvcache_opt_heavy_recent,
    # "gpt_neox": convert_kvcache_gpt_neox_heavy_recent,
}

ENABLE_CAM_FUNCTIONS = {
    "llama": convert_kvcache_llama_cam,
    "mistral": convert_kvcache_mistral_cam,
    # "opt": convert_kvcache_opt_heavy_recent,
    # "gpt_neox": convert_kvcache_gpt_neox_heavy_recent,
}

ENABLE_SnapKV_FUNCTIONS = {
    "llama": convert_kvcache_llama_SnapKV,
    "mistral": convert_kvcache_mistral_SnapKV,
    # "opt": convert_kvcache_opt_heavy_recent,
    # "gpt_neox": convert_kvcache_gpt_neox_heavy_recent,
}

ENABLE_MyAlg_FUNCTIONS = {
    "llama": convert_kvcache_llama_MyAlg,
    "mistral": convert_kvcache_mistral_MyAlg,
    # "opt": convert_kvcache_opt_heavy_recent,
    # "gpt_neox": convert_kvcache_gpt_neox_heavy_recent,
}

TAGET_MODULE = {
    "llama": None,
    "llama_Sink": SinkLlamaAttention_streaming,
    "llama_H2O": H2OLlamaAttention_streaming,
    "llama_MyAlg": MyAlgLlamaAttention_streaming,
    "llama_SnapKV": SnapKVLlamaAttention_streaming,
    "llama_CAM": CAMLlamaAttention_streaming,
    "mistral": None,
    "mistral_Sink": SinkMistralAttention_streaming,
    "mistral_H2O": H2OMistralAttention_streaming,
    "mistral_MyAlg": MyAlgMistralAttention_streaming,
    "mistral_SnapKV": SnapKVMistralAttention_streaming,
    "mistral_CAM": CAMMistralAttention_streaming,
}

def parse_args():
    parser = argparse.ArgumentParser()
    # parser.add_argument("--model_name_or_path", type=str, default=f"{os.path.expanduser('~')}/workspace/llama/llama-2-7b-hf")
    # parser.add_argument("--model_name_or_path", type=str, default=f"{os.path.expanduser('~')}/.cache/huggingface/hub/llama-2-7b-hf")
    parser.add_argument("--model_name_or_path", type=str, default="Llama-2-7b-chat-hf") # 'Meta-Llama-3-8B', 'longchat-7b-v1.5-32k'
    parser.add_argument("--revision", type=str, default="main")
    parser.add_argument("--tokenizer_name_or_path", type=str, default=None)
    parser.add_argument("--model_type", type=str, default="llama")

    # general parameters
    parser.add_argument("--dataset_name", type=str, default="wikitext")  # {'wikitext', 'c4', 'pg19'}
    parser.add_argument("--compression_method", type=str, default='Sink') # {'Sink', 'H2O', 'MyAlg'}
    parser.add_argument("--num_samples", type=int, default=10000)
    parser.add_argument("--output_dir", type=str, default="outputs/eval_ppl")
    parser.add_argument("--num_eval_tokens", type=int, default=1000)

    parser.add_argument("--sink_size", type=int, default=0)
    parser.add_argument("--former_size", type=int, default=8)
    parser.add_argument("--recent_size", type=int, default=120)
    parser.add_argument("--max_seq_len", type=int, default=100000)
    parser.add_argument("--sim_thrd", type=float, default=0)
    parser.add_argument("--redo_pe", default=False, action="store_true") # 默认True，和streaming-ll一样使用位置重新编码

    parser.add_argument("--protect_size", type=int, default=0)
    parser.add_argument("--recent_win", type=int, default=0)

    # Sink
    # start_size, recent_size = former_size, recent_size
    parser.add_argument("--enable_start_recent_kv_cache", default=True, action="store_true")
    parser.add_argument("--enable_pos_shift", default=True, action="store_true")

    parser.add_argument("--bsz", type=int, default=1)
    parser.add_argument("--input_len", type=int, default=4096)
    parser.add_argument("--output_len", type=int, default=4096)
    parser.add_argument("--test_num", type=int, default=1)

    args = parser.parse_args()
    args.model_name_or_path = f"{os.path.expanduser('~')}/.cache/huggingface/hub/{args.model_name_or_path}"
    return args

def load_data(args):
    # wikitext
    import json
    def load_json_lines(file_path):
        items = []  # 存储解析后的 JSON 对象
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    item = json.loads(line)
                    items.append(item['text'])
                except json.JSONDecodeError as e:
                    print(f"Error parsing line: {e}")
        items = {'text': items}
        return items
    items_wikitext = load_json_lines('./wikitext-2-raw-v1-text/wikitext_test.json')

    # c4
    items_c4 = load_dataset('allenai/c4', data_files={'train': 'en/c4-train.00000-of-01024.json.gz'}, split='train')
    # items_c4 = load_dataset('allenai/c4', data_files={'validation': 'en/c4-validation.00000-of-00008.json.gz'}, split='validation')

    data = {'text': None}
    data['text'] = items_wikitext['text'] + items_c4['text']

    return data

# def load_data(args):
#     if args.dataset_name == 'wikitext':
#         # data = load_dataset('wikitext', 'wikitext-2-raw-v1', split='test')
#         # from datasets import Dataset
#         # selected_dataset = Dataset.from_dict({'text': data['text'][:1000]})
#         # # 将 Dataset 对象保存为 JSON 文件
#         # selected_dataset.to_json('./wikitext-2-raw-v1-text/wikitext_test.json')
#
#         import json
#         def load_json_lines(file_path):
#             items = []  # 存储解析后的 JSON 对象
#             with open(file_path, 'r', encoding='utf-8') as f:
#                 for line in f:
#                     try:
#                         item = json.loads(line)
#                         items.append(item['text'])
#                     except json.JSONDecodeError as e:
#                         print(f"Error parsing line: {e}")
#             items = {'text': items}
#             return items
#         data = load_json_lines('./wikitext-2-raw-v1-text/wikitext_test.json')
#
#     elif args.dataset_name == 'c4':
#         data = load_dataset('allenai/c4', data_files={'train': 'en/c4-train.00000-of-01024.json.gz'}, split='train')
#         # data = load_dataset('allenai/c4', data_files={'validation': 'en/c4-validation.00000-of-00008.json.gz'}, split='validation')
#     elif args.dataset_name == 'pg19':
#         # data = load_dataset('pg19', split='test') # TODO: pg19还加载不了
#
#         items = []
#         with open('./deepmind-pg19/test_10146.txt', 'r', encoding='utf-8') as file:
#             # 读取文件中的所有内容为一个字符串
#             item = file.read()
#             items.append(item)
#         data = {'text': items}
#
#     else:
#         print('Unsupport dataset!')
#         exit()
#
#     return data

def load_model(args):
    # load model
    if 'llama' in model_name.lower() or 'longchat' in model_name.lower():
        config = AutoConfig.from_pretrained(args.model_name_or_path,
                                            trust_remote_code=True)
        tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path,
                                                  trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(args.model_name_or_path,
                                                     use_flash_attention_2=True,
                                                     device_map='auto',
                                                     torch_dtype=torch.float16,
                                                     trust_remote_code=True)

        if model_name == 'Llama-2-7b-chat-hf' or model_name == 'longchat-7b-v1.5-32k':
            config.rope_theta = 10000.0 # 对于llama3是500000

        if args.compression_method == 'AttentionSink' or args.compression_method == 'Sink':
            print('Evaluate LongBench using Sink')
            replace_llama()
            # always redo_pe
            # no need to pass model_name
            config.sink_size = args.sink_size
            config.recent_size = args.recent_size
            model = ENABLE_Sink_FUNCTIONS[args.model_type](model, config, args.assign_idx)
            # model.load_state_dict(checkpoint)


        elif args.compression_method == 'H2O':
            print('Evaluate LongBench using H2O')
            replace_llama()
            config.model_name = model_name
            # checkpoint = copy.deepcopy(model.state_dict())
            config.sink_size = args.sink_size
            config.hh_size = args.former_size
            config.recent_size = args.recent_size
            config.redo_pe = args.redo_pe
            config.use_cache = True
            model = ENABLE_Heavy_Hitter_FUNCTIONS[args.model_type](model, config, args.assign_idx)
            # model.load_state_dict(checkpoint)

        elif args.compression_method == 'CAM':
            print('Evaluate LongBench using CAM')
            replace_llama()
            config.model_name = model_name
            config.sink_size = args.sink_size
            config.recent_size = args.recent_size
            config.redo_pe = args.redo_pe
            config.use_cache = True
            model = ENABLE_CAM_FUNCTIONS[args.model_type](model, config, args.assign_idx)

        elif args.compression_method == 'SnapKV':
            print('Evaluate LongBench using SnapKV')
            replace_llama()
            # checkpoint = copy.deepcopy(model.state_dict())
            config.hh_size = args.former_size #
            config.recent_size = args.recent_size #
            config.window_size = args.recent_size
            config.max_capacity_prompt = args.former_size + args.recent_size
            config.kernel_size = 7
            config.pooling = 'maxpool'
            config.use_cache = True
            model = ENABLE_SnapKV_FUNCTIONS[args.model_type](model, config, args.assign_idx)
            # model.load_state_dict(checkpoint)

        elif args.compression_method == 'FULL':
            # if model_name == 'Meta-Llama-3-8B-Instruct':
            #     config.sink_size = 0
            #     config.recent_size = max_length
            #     model = ENABLE_Sink_FUNCTIONS[args.model_type](model, config, args.assign_idx)
            print('Evaluate LongBench using FULL')

        elif args.compression_method == 'MyAlg':
            print('Evaluate LongBench using MyAlg')
            replace_llama()
            config.model_name = model_name
            # checkpoint = copy.deepcopy(model.state_dict())
            config.sink_size = args.sink_size
            config.hh_size = args.former_size
            config.recent_size = args.recent_size
            config.sim_thrd = args.sim_thrd
            # config.class_sel = args.class_sel
            # config.k_merge_sel = args.k_merge_sel
            # config.v_merge_sel = args.v_merge_sel
            config.protect_size = args.protect_size
            config.recent_win = args.recent_win if args.recent_win != 0 else args.recent_size
            # config.v_only_prune = args.v_only_prune
            # config.layer_alloc = args.layer_alloc
            # config.pooling = args.pooling
            config.max_seq_len = args.max_seq_len
            # config.scale = args.scale
            config.redo_pe = args.redo_pe
            model = ENABLE_MyAlg_FUNCTIONS[args.model_type](model, config)
            # model.load_state_dict(checkpoint)

        else:
            print('Unsupport compression method!')
            exit()

        model = load_checkpoint_and_dispatch(model,
                                             checkpoint=args.model_name_or_path,
                                             device_map="auto",
                                             offload_folder='offload',
                                             no_split_module_classes=["LlamaDecoderLayer"],
                                             offload_state_dict=True,
                                             dtype=torch.float16).half()
        model.eval()

    elif 'mistral' in model_name.lower():
        config = MistralConfig.from_pretrained(args.model_name_or_path,
                                               trust_remote_code=True)
        tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path,
                                                  use_fast=False,
                                                  trust_remote_code=True)
        from transformers import MistralForCausalLM
        model = MistralForCausalLM.from_pretrained(
            pretrained_model_name_or_path=args.model_name_or_path,
            config=config, #
            use_flash_attention_2=True,
            device_map="auto",
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True, #
            trust_remote_code=True
        )

        if args.compression_method == 'AttentionSink' or args.compression_method == 'Sink':
            print('Evaluate LongBench using Sink')
            replace_mistral()
            # always redo_pe
            # no need to pass model_name
            config.sink_size = args.sink_size
            config.recent_size = args.recent_size
            model = ENABLE_Sink_FUNCTIONS[args.model_type](model, config, args.assign_idx)
            # model.load_state_dict(checkpoint)

        elif args.compression_method == 'H2O':
            print('Evaluate LongBench using H2O')
            replace_mistral()
            config.model_name = model_name
            # checkpoint = copy.deepcopy(model.state_dict())
            config.sink_size = args.sink_size
            config.hh_size = args.former_size
            config.recent_size = args.recent_size
            config.redo_pe = args.redo_pe
            config.use_cache = True
            model = ENABLE_Heavy_Hitter_FUNCTIONS[args.model_type](model, config, args.assign_idx)

        elif args.compression_method == 'FULL':
            print('Evaluate LongBench using FULL')

        elif args.compression_method == 'CAM':
            print('Evaluate LongBench using CAM')
            replace_mistral()
            config.model_name = model_name
            config.sink_size = args.sink_size
            config.recent_size = args.recent_size
            config.redo_pe = args.redo_pe
            config.use_cache = True
            model = ENABLE_CAM_FUNCTIONS[args.model_type](model, config, args.assign_idx)

        elif args.compression_method == 'SnapKV':
            print('Evaluate LongBench using SnapKV')
            replace_mistral()
            # checkpoint = copy.deepcopy(model.state_dict())
            config.hh_size = args.former_size #
            config.recent_size = args.recent_size #
            config.window_size = args.recent_size
            config.max_capacity_prompt = args.former_size + args.recent_size
            config.kernel_size = 7
            config.pooling = 'maxpool'
            config.use_cache = True
            model = ENABLE_SnapKV_FUNCTIONS[args.model_type](model, config, args.assign_idx)
            # model.load_state_dict(checkpoint)

        elif args.compression_method == 'MyAlg':
            print('Evaluate LongBench using MyAlg')
            replace_mistral()
            config.model_name = model_name
            # checkpoint = copy.deepcopy(model.state_dict())
            config.sink_size = args.sink_size
            config.hh_size = args.former_size
            config.recent_size = args.recent_size
            config.sim_thrd = args.sim_thrd
            # config.class_sel = args.class_sel
            # config.k_merge_sel = args.k_merge_sel
            # config.v_merge_sel = args.v_merge_sel
            config.protect_size = args.protect_size
            config.recent_win = args.recent_win if args.recent_win != 0 else args.recent_size
            # config.v_only_prune = args.v_only_prune
            # config.layer_alloc = args.layer_alloc
            # config.pooling = args.pooling
            config.max_seq_len = args.max_seq_len
            config.scale = args.scale
            config.redo_pe = args.redo_pe
            model = ENABLE_MyAlg_FUNCTIONS[args.model_type](model, config, args.assign_idx)
            # model.load_state_dict(checkpoint)

        else:
            print('Unsupport compression method!')
            exit()

        model = load_checkpoint_and_dispatch(model,
                                             checkpoint=args.model_name_or_path,
                                             device_map="auto",
                                             offload_folder='offload',
                                             no_split_module_classes=["MistralDecoderLayer"],
                                             offload_state_dict=True,
                                             dtype=torch.float16).half()
        model.eval()

    else:
        raise NotImplementedError

    tokenizer.pad_token = '[PAD]'

    return config, tokenizer, model


def get_texts(num):
    # 将其拼接，直到达到
    bsz_i, bsz_len = 0, 0
    text_i, text_len = 0, 0
    texts = [""] * num
    while bsz_i < num:
        while text_len < args.input_len * 5:
            cur_len = len(data["text"][text_i])
            texts[bsz_i] += data["text"][text_i][:min(cur_len, args.input_len * 5 - text_len)]
            text_len += cur_len
            text_i += 1
        text_i += 1
        text_len = 0
        bsz_i += 1
        print(f"{bsz_i} - {len(texts[bsz_i - 1])}")
    return texts



if __name__ == '__main__':
    args = parse_args()
    print(args)
    model_name = args.model_name_or_path.split('/')[-1]

    data = load_data(args)
    config, tokenizer, model = load_model(args)

    # test time config
    test_num = args.test_num
    total_texts = get_texts(args.bsz * test_num)
    time_total_list = []
    info_str = ''
    for test_idx in range(test_num):
        texts = total_texts[test_idx * args.bsz:(test_idx + 1) * args.bsz]

        # Tokenize the batch of texts
        encodings = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=args.input_len)
        input_ids = encodings.input_ids.to(model.device)  # Move input to the correct device
        print(encodings.input_ids.shape, input_ids.shape)

        # 记录总时间开始 +++++++++++++++++++++++++++++++++++++++++++
        start_event_total = torch.cuda.Event(enable_timing=True)
        end_event_total = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        start_event_total.record()

        # Specify the past_key_values and cache usage
        print('start generating')
        generated_outputs = model.generate(
            input_ids,
            max_new_tokens=args.output_len,  # Define the number of tokens to generate
            past_key_values=None,   # Use past key values for efficient generation
            use_cache=True,                    # Enable cache usage for batched inference
            num_return_sequences=1,            # You can adjust this based on how many outputs per input you want
            do_sample=False                    # Set to True if sampling is desired instead of greedy decoding
        )

        # 记录总时间结束 +++++++++++++++++++++++++++++++++++++++++++
        torch.cuda.synchronize()
        end_event_total.record()
        torch.cuda.synchronize()
        time_total = start_event_total.elapsed_time(end_event_total)
        time_total_list.append(time_total/1000)
        print("-" * 50)
        print(f"total generating time: {time_total/1000} s")
        print(f'bsz {args.bsz}, {input_ids.shape[-1]} --> {generated_outputs[0].shape[0] - input_ids.shape[-1]}\n')
        info_str = f'bsz {args.bsz}, {input_ids.shape[-1]} --> {generated_outputs[0].shape[0] - input_ids.shape[-1]}'

        # clean cache
        if args.compression_method in ['Sink', 'H2O', 'CAM', 'MyAlg', 'SnapKV']:
            for name, m in model.named_modules():
                if isinstance(m, TAGET_MODULE[f'{args.model_type}_{args.compression_method}']):
                    m._clean_cache()

    time_stamp = time.strftime('%Y-%m-%d %H:%M:%S',time.localtime(time.time()))
    print(time_stamp, '=' * 70)
    print(info_str)
    print(time_total_list)
    print(f'test for {test_num} times, avg_time: {sum(time_total_list) / len(time_total_list)}')

    # 打开一个文件，将结果写到文件中
    os.makedirs('./outputs/perf_time', exist_ok=True)
    with open(f'./outputs/perf_time/{args.compression_method}_time_tk.txt', 'a+', encoding='utf-8') as file:
        # 写入内容，会追加到文件末尾
        file.write(time_stamp + '=' * 70 + '\n')
        file.write(info_str + '\n')
        file.write(str(time_total_list) + '\n')
        if test_num > 1:
            file.write(f'test for {test_num - 1} times, avg_time: {sum(time_total_list[1:]) / len(time_total_list[1:])}' + '\n')
        file.write(f'test for {test_num} times, avg_time: {sum(time_total_list) / len(time_total_list)}' + '\n')

