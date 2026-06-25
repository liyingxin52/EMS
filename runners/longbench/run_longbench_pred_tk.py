# copy from run_longbench_pred.py
# test for gen with fa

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
    # 'Llama-2-7b-chat-hf', 'Meta-Llama-3-8B-Instruct', 'longchat-7b-v1.5-32k', "Mistral-7B-Instruct-v0.2"
    parser.add_argument("--model_name_or_path", type=str, default="Llama-2-7b-chat-hf")
    parser.add_argument("--revision", type=str, default="main")
    parser.add_argument("--tokenizer_name_or_path", type=str, default=None)
    parser.add_argument("--model_type", type=str, default="llama") # mistral

    # general parameters
    parser.add_argument("--compression_method", type=str, default='FULL') # {'Sink', 'H2O', 'MyAlg'}
    parser.add_argument("--output_dir", type=str, default="outputs/eval_longbench")

    parser.add_argument("--sink_size", type=int, default=0)
    parser.add_argument("--former_size", type=int, default=500)
    parser.add_argument("--recent_size", type=int, default=500)
    parser.add_argument("--max_seq_len", type=int, default=100000)
    parser.add_argument("--sim_thrd", type=float, default=0)
    parser.add_argument("--redo_pe", default=False, action="store_true") # 默认True，和streaming-ll一样使用位置重新编码

    parser.add_argument("--class_sel", type=int, default=6)
    parser.add_argument("--k_merge_sel", type=int, default=3)
    parser.add_argument("--v_merge_sel", type=int, default=3)
    parser.add_argument("--protect_size", type=int, default=0)
    parser.add_argument("--recent_win", type=int, default=0)
    parser.add_argument("--v_only_prune", default=False, action="store_true")
    parser.add_argument("--layer_alloc", default=False, action="store_true")
    parser.add_argument("--pooling", type=str, default="mean")
    parser.add_argument("--scale", type=float, default=1)

    # AttentionSink
    # start_size, recent_size = former_size, recent_size
    parser.add_argument("--enable_start_recent_kv_cache", default=True, action="store_true")
    parser.add_argument("--enable_pos_shift", default=True, action="store_true")

    parser.add_argument('--assign_idx', type=int, default=None)
    parser.add_argument('--dataset_subset', type=int, default=0)

    parser.add_argument('--e', action='store_true', help="Evaluate on LongBench-E")

    args = parser.parse_args()
    args.model_name_or_path = f"{os.path.expanduser('~')}/.cache/huggingface/hub/{args.model_name_or_path}"
    return args

args = parse_args()
print(args)

def build_chat(tokenizer, prompt, model_name):
    # For results in KIVI paper (Llama, Llama-Chat, Mistral-7B-v0.1), we do not apply any special treatment to the prompt.
    # For lmsys/longchat-7b-v1.5-32k and mistralai/Mistral-7B-Instruct-v0.2, we need to rewrite the prompt a little bit.
    if "longchat" in model_name.lower():
        from fastchat.model import get_conversation_template
        conv = get_conversation_template("vicuna")
        conv.append_message(conv.roles[0], prompt)
        conv.append_message(conv.roles[1], None)
        prompt = conv.get_prompt()
    # elif "mistral-v0.2-instruct" in model_name.lower():
    elif "mistral-7b-instruct-v0.2" in model_name.lower():
        messages = [
            {
                "role": "user",
                "content": prompt
            }
        ]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    # elif "llama-3" in model_name.lower() and "instruct" in model_name.lower():
    #     messages = [
    #         {"role": "user", "content": prompt},
    #     ]
    #     prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return prompt

def post_process(response, model_name):
    if "xgen" in model_name:
        response = response.strip().replace("Assistant:", "")
    elif "internlm" in model_name:
        response = response.split("<eoa>")[0]
    return response

def seed_everything(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.cuda.manual_seed_all(seed)

seed_everything(42)

model_name = args.model_name_or_path.split('/')[-1]
model2maxlen = json.load(open("config/model2maxlen.json", "r"))
max_length = model2maxlen[model_name]

# load model
if 'llama' in model_name.lower() or 'longchat' in model_name.lower():
    config = AutoConfig.from_pretrained(args.model_name_or_path,
                                        trust_remote_code=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path,
                                              trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(args.model_name_or_path,
                                                 # use_flash_attention_2=True,
                                                 # use_flash_attention_2=False,
                                                 attn_implementation="flash_attention_2",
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



if args.e:
    datasets = ["qasper", "multifieldqa_en", "hotpotqa", "2wikimqa", "gov_report", "multi_news", \
        "trec", "triviaqa", "samsum", "passage_count", "passage_retrieval_en", "lcc", "repobench-p"]
else:
    if args.dataset_subset == 0:
        datasets = ["hotpotqa", "2wikimqa", "musique",  # multi-document qa
                    "multifieldqa_en", "narrativeqa", "qasper",  # single-document qa
                    "qmsum",  # summarization
                    "triviaqa", "samsum", "trec"  # few shot
                    ]  # code
    elif args.dataset_subset == 1313: # test for ratio
        datasets = ["passage_retrieval_en", "passage_count",
                    "hotpotqa", "2wikimqa", "musique",  # multi-document qa
                    "multifieldqa_en", "narrativeqa", "qasper",  # single-document qa
                    "qmsum",  # summarization
                    "triviaqa", "samsum", "trec",  # few shot
                    ]  # code
    elif args.dataset_subset == 111:
        datasets = ["hotpotqa"]
    elif args.dataset_subset == 12:
        datasets = ["passage_retrieval_en"]
    elif args.dataset_subset == 1:
        datasets = ["gov_report", "passage_retrieval_en", "passage_count"]
    elif args.dataset_subset == 11:
        datasets = ["gov_report"]
    elif args.dataset_subset == 2:
        datasets = ['multi_news']
    elif args.dataset_subset == 3:
        datasets = ["lcc", "repobench-p"]
    elif args.dataset_subset == 31:
        datasets = ["lcc"]
    elif args.dataset_subset == 32:
        datasets = ["repobench-p"]
    elif args.dataset_subset == 123:
        datasets = ["gov_report", "passage_retrieval_en", "passage_count",
                    'multi_news',
                    "lcc", "repobench-p"]
    elif args.dataset_subset == 23:
        datasets = ['multi_news',
                    "lcc", "repobench-p"]
    elif args.dataset_subset == 92:
        datasets = ["2wikimqa"]
    else:
        datasets = ["hotpotqa", "2wikimqa", "musique",  # multi-document qa
                    "multifieldqa_en", "narrativeqa", "qasper",  # single-document qa
                    "gov_report", "qmsum", "multi_news",  # summarization
                    "triviaqa", "samsum", "trec",  # few shot
                    "passage_retrieval_en", "passage_count",  # synthetic
                    "lcc", "repobench-p"]  # code

    print(datasets)

total_cache_budget = args.sink_size + args.former_size + args.recent_size
expand_ratio = int((args.max_seq_len - total_cache_budget) / args.former_size) if args.former_size != 0 else 0

for i, dataset in enumerate(datasets):
    print(f'============{i}: {dataset} predicting=============')
    e_str = '_e' if args.e else ''
    data = load_dataset('THUDM/LongBench', f"{dataset}{e_str}", split='test', download_mode='reuse_cache_if_exists')
    os.makedirs(os.path.join(args.output_dir, f"pred{e_str}/{model_name}_{args.compression_method}"), exist_ok=True)
    if args.compression_method == 'Sink' or args.compression_method == 'CAM':
        output_path = os.path.join(args.output_dir, f"pred{e_str}/{model_name}_{args.compression_method}/{dataset}_{args.sink_size}_{args.recent_size}.jsonl")
    elif args.compression_method == 'H2O':
        output_path = os.path.join(args.output_dir, f"pred{e_str}/{model_name}_{args.compression_method}/{dataset}_{args.sink_size}_{args.former_size}_{args.recent_size}.jsonl")
    elif args.compression_method == 'SnapKV':
        output_path = os.path.join(args.output_dir, f"pred{e_str}/{model_name}_{args.compression_method}/{dataset}_{args.former_size+args.recent_size}_{args.recent_size}.jsonl")
    elif args.compression_method == 'MyAlg':
        if args.redo_pe == False:
            redo_pe = ''
        else:
            redo_pe = '_r'
        if args.scale == 1:
            scale = ''
        else:
            scale = f'_s{args.scale}'
        output_path = os.path.join(args.output_dir, f"pred{e_str}/{model_name}_{args.compression_method}/"
                                                    f"{dataset}_{args.sink_size}_{args.former_size}_{args.recent_size}_{args.max_seq_len}_{args.sim_thrd}"
                                                    f"_{args.k_merge_sel}{args.v_merge_sel}{args.class_sel}_rw{args.recent_win}_p{args.protect_size}{redo_pe}{scale}.jsonl")
    else: # FULL
        output_path = os.path.join(args.output_dir, f"pred{e_str}/{model_name}_{args.compression_method}/{dataset}.jsonl")

    f = open(output_path, "w", encoding="utf-8")
    f.close()

    dataset2prompt = json.load(open("config/dataset2prompt.json", "r"))
    dataset2maxlen = json.load(open("config/dataset2maxlen.json", "r"))
    prompt_format = dataset2prompt[dataset]
    max_gen = dataset2maxlen[dataset]

    # preds = get_pred(model, tokenizer, data, max_length, max_gen, prompt_format, dataset, device, model_name)
    preds = []
    json_idx = -1
    for json_obj in tqdm(data):
        # json_idx += 1
        # if json_idx < 3:
        #     continue
        prompt = prompt_format.format(**json_obj)
        # truncate to fit max_length (we suggest truncate in the middle, since the left and right side may contain crucial instructions)
        tokenized_prompt = tokenizer(prompt, truncation=False, return_tensors="pt").input_ids[0]
        # if "chatglm3" in model:
        #     tokenized_prompt = tokenizer(prompt, truncation=False, return_tensors="pt", add_special_tokens=False).input_ids[0]

        # # 为了做分析，暂时先把max_length截短
        # max_length = 512
        # prompt = tokenizer.decode(tokenized_prompt[:max_length], skip_special_tokens=True)

        if len(tokenized_prompt) > max_length:
            half = int(max_length / 2)
            prompt = tokenizer.decode(tokenized_prompt[:half], skip_special_tokens=True) + tokenizer.decode(
                tokenized_prompt[-half:], skip_special_tokens=True)
        if dataset not in ["trec", "triviaqa", "samsum", "lsht", "lcc",
                           "repobench-p"]:  # chat models are better off without build prompts on these tasks
            prompt = build_chat(tokenizer, prompt, model_name)
        input = tokenizer(prompt, truncation=False, return_tensors="pt").to(device)
        context_length = input.input_ids.shape[-1]

        # # decoding eos test here
        # input = tokenizer("By 68.8% (71.8% - 3%). \n\nQuestion: What is the name of the proposed model?\n\nAnswer: ", truncation=False, return_tensors="pt").to(device)
        # print(input)
        # for i in range(input['input_ids'].shape[-1]):
        #     pred = tokenizer.decode(input['input_ids'][0, i], skip_special_tokens=True)
        #     print(f'{i} - {pred}')
        # exit()

        # 理论上在做下一个sample的eval时，要先reset states
        # if dataset == "samsum":  # prevent illegal output on samsum (model endlessly repeat "\nDialogue"), might be a prompting issue
        if dataset in ["samsum", "trec", "triviaqa", "lsht", "qasper"]:
            output = model.generate(
                **input,
                max_new_tokens=max_gen,
                num_beams=1,
                do_sample=False,
                temperature=1.0,
                min_length=context_length + 1,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=[tokenizer.eos_token_id,
                              tokenizer.encode("\n", add_special_tokens=False)[-1],
                              tokenizer.encode(" \n", add_special_tokens=False)[-1],   # for samsum
                              tokenizer.encode(".\n", add_special_tokens=False)[-1],   # for samsum
                              tokenizer.encode(" \n\n", add_special_tokens=False)[-1], # for qasper on llama3
                              tokenizer.encode("\n\n", add_special_tokens=False)[-1]], # for qasper on llama3
            )[0]
        else:
            output = model.generate(
                **input,
                max_new_tokens=max_gen,
                num_beams=1,
                do_sample=False,
                temperature=1.0,
                use_cache=True,
                pad_token_id = tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id
            )[0]

        # clean cache
        if args.compression_method in ['Sink', 'H2O', 'CAM', 'MyAlg', 'SnapKV']:
            for name, m in model.named_modules():
                if isinstance(m, TAGET_MODULE[f'{args.model_type}_{args.compression_method}']):
                    m._clean_cache()

        pred = tokenizer.decode(output[context_length:], skip_special_tokens=True)
        pred = post_process(pred, model_name)
        dumped = {"pred": pred, "answers": json_obj["answers"], "all_classes": json_obj["all_classes"],
                      "length": json_obj["length"]}
        with open(output_path, "a", encoding="utf-8") as f:
            json.dump(dumped, f, ensure_ascii=False)
            f.write('\n')
        print(dumped)

    print(f'Results have been written to {output_path}.')

