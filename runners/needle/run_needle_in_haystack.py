"""
This script is adapted from 
https://github.com/FranxYao/Long-Context-Data-Engineering
"""

# import tiktoken
import os 
import pdb
import glob
import jieba

import json
from transformers import AutoModelForCausalLM, AutoTokenizer
# from anthropic import Anthropic
import numpy as np
import argparse
from rouge_score import rouge_scorer

import sys
import os
# import tensor_parallel as tp

# from openai import OpenAI
from datetime import datetime, timezone
import time
import torch

# from pyramidkv.monkeypatch import replace_llama,replace_mistral


import numpy as np
from accelerate import load_checkpoint_and_dispatch
import os
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig, LlamaConfig, MistralConfig

# todo: 重写，在utils_longbench中实现
# from utils_lm_eval.modify_llama_myalg_fixBudget_new4ppl import convert_kvcache_llama_MyAlg, MyAlgLlamaAttention_streaming
# from utils_lm_eval.modify_llama_myalg_fixBudget_new4ppl_fa import convert_kvcache_llama_MyAlg, MyAlgLlamaAttention_streaming
from utils_lm_eval.modify_llama_myalg_fixBudget_new4ppl_fa_simplify import convert_kvcache_llama_MyAlg, MyAlgLlamaAttention_streaming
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


scorer = rouge_scorer.RougeScorer(['rouge1', 'rougeL'], use_stemmer=True)

class LLMNeedleHaystackTester:
    """
    This class is used to test the LLM Needle Haystack.
    """
    def __init__(self,
                 needle="\nThe best thing to do in San Francisco is eat a sandwich and sit in Dolores Park on a sunny day.\n",#    \n在旧金山做的最棒的是事是吃一个三明治以及在晴天坐在多洛雷斯公园里\n
                 haystack_dir="data/PaulGrahamEssays", # PaulGrahamEssays  
                 retrieval_question="The best thing to do in San Francisco is: ", 
                 results_version = 1,
                 context_lengths_min = None,
                 context_lengths_max = None,
                 context_lengths_num_intervals = 40,
                 context_lengths = None,
                 document_depth_percent_min = 0,
                 document_depth_percent_max = 100,
                 document_depth_percent_intervals = 10,
                 document_depth_percents = None,
                 document_depth_percent_interval_type = "linear",
                 model_provider = "OpenAI",
                 openai_api_key=None,
                 anthropic_api_key = None,
                 model_name='',
                 model_name_suffix=None,
                 model_version=None, 
                 num_concurrent_requests = 1,
                 save_results = True,
                 save_contexts = True,
                 final_context_length_buffer = 200,
                 seconds_to_sleep_between_completions = None,
                 print_ongoing_status = True, 
                 step=100, 
                 method='full',
                 # attn_implementation='flash_attention_2',
                 # max_capacity_prompt=128,
                 sink_size=0,
                 former_size=128,
                 recent_size=128,
                 recent_win=32,
                 max_seq_len=1280,
                 sim_thrd=2,
                 redo_pe=True,
                 protect_size=0,
                 pooling="mean",
                 kernel_size=7,
                 ):
        """        
        :param needle: The needle to be found in the haystack. Default is None.
        :param haystack_dir: The directory of text files to use as background context (or a haystack) in which the needle is to be found. Default is Paul Graham Essays.
        :param retrieval_question: The question which with to prompt the model to do the retrieval.
        :param results_version: In case you would like to try the same combination of model, context length, and depth % multiple times, change the results version other than 1
        :param num_concurrent_requests: Due to volume, this object is set up to run concurrent requests, default = 1. Be careful of rate limits.
        :param save_results: Whether or not you would like to save your contexts to file. Warning: These will get long! Default = True
        :param save_contexts: Whether or not you would like to save your contexts to file. Warning: These will get long! Default is True.
        :param final_context_length_buffer: The amount of cushion you'd like to leave off the input context to allow for the output context. Default 200 tokens
        :param context_lengths_min: The minimum length of the context. Default is 0.
        :param context_lengths_max: The maximum length of the context. Default is 200000.
        :param context_lengths_num_intervals: The number of intervals for the context length. Default is 35.
        :param context_lengths: The lengths of the context. Default is None.
        :param document_depth_percent_min: The minimum depth percent of the document. Default is 0.
        :param document_depth_percent_max: The maximum depth percent of the document. Default is 100.
        :param document_depth_percent_intervals: The number of intervals for the document depth percent. Default is 35.
        :param document_depth_percents: The depth percentages of the document. Default is None.
        :param document_depth_percent_interval_type: The type of interval for the document depth percent. Must be either 'linear' or 'sigmoid'. Default is 'linear'.
        :param model_provider: The provider of the model. Must be either 'OpenAI' or 'Anthropic'. Default is 'OpenAI'.
        :param openai_api_key: The API key for OpenAI. Default is None.
        :param anthropic_api_key: The API key for Anthropic. Default is None.
        :param model_name: The name of the model. Default is 'gpt-4-1106-preview'.
        :param seconds_to_sleep_between_completions: The number of seconds to sleep between completions. Default is None.
        :param print_ongoing_status: Whether or not to print the ongoing status. Default is True.
        """
        if not needle or not haystack_dir or not retrieval_question:
            raise ValueError("Needle, haystack, and retrieval_question must be provided.")
        
        self.needle = needle
        self.haystack_dir = haystack_dir
        self.retrieval_question = retrieval_question
        self.results_version = results_version
        self.num_concurrent_requests = num_concurrent_requests
        self.save_results = save_results
        self.final_context_length_buffer = final_context_length_buffer
        self.save_contexts = save_contexts
        self.seconds_to_sleep_between_completions = seconds_to_sleep_between_completions
        self.print_ongoing_status = print_ongoing_status
        self.model_provider = model_provider
        self.testing_results = []
        self.step = step
        self.method = method
        # self.max_capacity_prompts = max_capacity_prompt
        # self.attn_implementation = attn_implementation

        # add my args
        self.sink_size = sink_size
        self.former_size = former_size
        self.recent_size = recent_size
        self.recent_win = recent_win
        self.max_seq_len = max_seq_len
        self.sim_thrd = sim_thrd
        self.redo_pe = redo_pe
        self.protect_size = protect_size
        self.pooling = pooling
        self.kernel_size = kernel_size


        self.model_version = model_version
        if(model_name_suffix is not None): self.model_version += "_" + model_name_suffix

        if context_lengths is None:
            if context_lengths_min is None or context_lengths_max is None or context_lengths_num_intervals is None:
                raise ValueError("Either context_lengths_min, context_lengths_max, context_lengths_intervals need to be filled out OR the context_lengths_list needs to be supplied.")
            else:
                # self.context_lengths = np.round(np.linspace(context_lengths_min, context_lengths_max, num=context_lengths_num_intervals, endpoint=True)).astype(int)
                self.context_lengths = np.arange(context_lengths_min, context_lengths_max+1, step=self.step)
        else:
            self.context_lengths = context_lengths


        if document_depth_percents is None:
            if document_depth_percent_min is None or document_depth_percent_max is None or document_depth_percent_intervals is None:
                raise ValueError("Either document_depth_percent_min, document_depth_percent_max, document_depth_percent_intervals need to be filled out OR the document_depth_percents needs to be supplied.")
            else:
                if document_depth_percent_interval_type == 'linear':
                    self.document_depth_percents = np.round(np.linspace(document_depth_percent_min, document_depth_percent_max, num=document_depth_percent_intervals, endpoint=True)).astype(int)
                elif document_depth_percent_interval_type == 'sigmoid':
                    self.document_depth_percents = [self.logistic(x) for x in np.linspace(document_depth_percent_min, document_depth_percent_max, document_depth_percent_intervals)]
        else:
            self.document_depth_percents = document_depth_percents

        if document_depth_percent_interval_type not in [None, "linear", "sigmoid"]:
            raise ValueError("document_depth_percent_interval_type must be either None, 'linear' or 'sigmoid'. If you'd like your own distribution give a list of ints in via document_depth_percent_intervals")
        
        self.model_name = model_name

        self.load_model()


    def load_model(self):
        # todo: load model
        model_name = self.model_name.split('/')[-1]
        if 'llama' in model_name.lower() or 'longchat' in model_name.lower():
            config = AutoConfig.from_pretrained(self.model_name,
                                                trust_remote_code=True)
            tokenizer = AutoTokenizer.from_pretrained(self.model_name,
                                                      trust_remote_code=True)
            model = AutoModelForCausalLM.from_pretrained(self.model_name,
                                                         use_flash_attention_2=True,
                                                         device_map='auto',
                                                         torch_dtype=torch.float16,
                                                         trust_remote_code=True)

            if model_name == 'Llama-2-7b-chat-hf' or model_name == 'longchat-7b-v1.5-32k':
                config.rope_theta = 10000.0  # 对于llama3是500000

            if self.method == 'AttentionSink' or self.method == 'Sink':
                print('Evaluate Needle using Sink')
                replace_llama()
                # always redo_pe
                # no need to pass model_name
                config.sink_size = self.sink_size
                config.recent_size = self.recent_size
                model = ENABLE_Sink_FUNCTIONS[self.model_provider.lower()](model, config)
                # model.load_state_dict(checkpoint)

            elif self.method == 'H2O':
                print('Evaluate Needle using H2O')
                replace_llama()
                config.model_name = model_name
                # checkpoint = copy.deepcopy(model.state_dict())
                config.sink_size = self.sink_size
                config.hh_size = self.former_size
                config.recent_size = self.recent_size
                config.redo_pe = self.redo_pe
                config.use_cache = True
                model = ENABLE_Heavy_Hitter_FUNCTIONS[self.model_provider.lower()](model, config)
                # model.load_state_dict(checkpoint)

            elif self.method == 'CAM':
                print('Evaluate Needle using CAM')
                replace_llama()
                config.model_name = model_name
                config.sink_size = self.sink_size
                config.recent_size = self.recent_size
                config.redo_pe = self.redo_pe
                config.use_cache = True
                model = ENABLE_CAM_FUNCTIONS[self.model_provider.lower()](model, config)

            elif self.method == 'SnapKV':
                print('Evaluate Needle using SnapKV')
                replace_llama()
                # checkpoint = copy.deepcopy(model.state_dict())
                config.hh_size = self.former_size  #
                config.recent_size = self.recent_size  #
                config.window_size = self.recent_size
                config.max_capacity_prompt = self.former_size + self.recent_size
                config.kernel_size = self.kernel_size
                config.pooling = 'maxpool'
                config.use_cache = True
                model = ENABLE_SnapKV_FUNCTIONS[self.model_provider.lower()](model, config)

            elif self.method == 'FULL':
                # if model_name == 'Meta-Llama-3-8B-Instruct':
                #     config.sink_size = 0
                #     config.recent_size = max_length
                #     model = ENABLE_Sink_FUNCTIONS[self.model_provider.lower()](model, config)
                print('Evaluate Needle using FULL')

            elif self.method == 'MyAlg':
                print('Evaluate Needle using MyAlg')
                replace_llama()
                config.model_name = model_name
                config.sink_size = self.sink_size
                config.hh_size = self.former_size
                config.recent_size = self.recent_size
                config.sim_thrd = self.sim_thrd
                config.class_sel = 6
                config.k_merge_sel = 3
                config.v_merge_sel = 3
                config.protect_size = self.protect_size
                config.recent_win = self.recent_win if self.recent_win != 0 else self.recent_size
                config.v_only_prune = False
                config.layer_alloc = False
                config.pooling = self.pooling
                config.kernel_size = self.kernel_size
                config.max_seq_len = self.max_seq_len
                config.redo_pe = self.redo_pe
                model = ENABLE_MyAlg_FUNCTIONS[self.model_provider.lower()](model, config)

            else:
                print('Unsupport compression method!')
                exit()

            model = load_checkpoint_and_dispatch(model,
                                                 checkpoint=self.model_name,
                                                 device_map="auto",
                                                 offload_folder='offload',
                                                 no_split_module_classes=["LlamaDecoderLayer"],
                                                 offload_state_dict=True,
                                                 dtype=torch.float16).half()
            model.eval()

        elif 'mistral' in model_name.lower():
            config = MistralConfig.from_pretrained(self.model_name,
                                                   trust_remote_code=True)
            tokenizer = AutoTokenizer.from_pretrained(self.model_name,
                                                      use_fast=False,
                                                      trust_remote_code=True)
            from transformers import MistralForCausalLM
            model = MistralForCausalLM.from_pretrained(
                pretrained_model_name_or_path=self.model_name,
                config=config,  #
                use_flash_attention_2=True,
                device_map="auto",
                torch_dtype=torch.float16,
                low_cpu_mem_usage=True,  #
                trust_remote_code=True
            )

            if self.method == 'AttentionSink' or self.method == 'Sink':
                print('Evaluate Needle using Sink')
                replace_mistral()
                # always redo_pe
                # no need to pass model_name
                config.sink_size = self.sink_size
                config.recent_size = self.recent_size
                model = ENABLE_Sink_FUNCTIONS[self.model_provider.lower()](model, config)
                # model.load_state_dict(checkpoint)

            elif self.method == 'H2O':
                print('Evaluate Needle using H2O')
                replace_mistral()
                config.model_name = model_name
                # checkpoint = copy.deepcopy(model.state_dict())
                config.sink_size = self.sink_size
                config.hh_size = self.former_size
                config.recent_size = self.recent_size
                config.redo_pe = self.redo_pe
                config.use_cache = True
                model = ENABLE_Heavy_Hitter_FUNCTIONS[self.model_provider.lower()](model, config)

            elif self.method == 'FULL':
                print('Evaluate Needle using FULL')

            elif self.method == 'CAM':
                print('Evaluate Needle using CAM')
                replace_mistral()
                config.model_name = model_name
                config.sink_size = self.sink_size
                config.recent_size = self.recent_size
                config.redo_pe = self.redo_pe
                config.use_cache = True
                model = ENABLE_CAM_FUNCTIONS[self.model_provider.lower()](model, config)

            elif self.method == 'SnapKV':
                print('Evaluate Needle using SnapKV')
                replace_mistral()
                # checkpoint = copy.deepcopy(model.state_dict())
                config.hh_size = self.former_size  #
                config.recent_size = self.recent_size  #
                config.window_size = self.recent_size
                config.max_capacity_prompt = self.former_size + self.recent_size
                config.kernel_size = self.kernel_size
                config.pooling = 'maxpool'
                config.use_cache = True
                model = ENABLE_SnapKV_FUNCTIONS[self.model_provider.lower()](model, config)
                # model.load_state_dict(checkpoint)

            elif self.method == 'MyAlg':
                print('Evaluate Needle using MyAlg')
                replace_mistral()
                config.model_name = model_name
                # checkpoint = copy.deepcopy(model.state_dict())
                config.sink_size = self.sink_size
                config.hh_size = self.former_size
                config.recent_size = self.recent_size
                config.sim_thrd = self.sim_thrd
                config.class_sel = 6
                config.k_merge_sel = 3
                config.v_merge_sel = 3
                config.protect_size = self.protect_size
                config.recent_win = self.recent_win if self.recent_win != 0 else self.recent_size
                config.v_only_prune = False
                config.layer_alloc = False
                config.pooling = self.pooling
                config.kernel_size = self.kernel_size
                config.max_seq_len = self.max_seq_len
                config.redo_pe = self.redo_pe
                model = ENABLE_MyAlg_FUNCTIONS[self.model_provider.lower()](model, config)
                # model.load_state_dict(checkpoint)

            else:
                print('Unsupport compression method!')
                exit()

            model = load_checkpoint_and_dispatch(model,
                                                 checkpoint=self.model_name,
                                                 device_map="auto",
                                                 offload_folder='offload',
                                                 no_split_module_classes=["MistralDecoderLayer"],
                                                 offload_state_dict=True,
                                                 dtype=torch.float16).half()
            model.eval()

        else:
            raise NotImplementedError

        self.enc = tokenizer
        self.model_to_test = model

        # if(self.model_provider in ["LLaMA3", "Mistral"]):
        #     self.enc = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        #     # self.enc.add_special_tokens({'pad_token': '[PAD]'})
        #     print("loading from %s" % model_name)
        #
        #
        #     # if torch.cuda.device_count()>1:
        #
        #     from accelerate import init_empty_weights, load_checkpoint_and_dispatch
        #     from transformers import AutoConfig
        #
        #
        #     # 在此修改各个Method的加载方式
        #
        #     if self.method == 'full':
        #         self.model_to_test=AutoModelForCausalLM.from_pretrained(
        #             model_name,
        #             torch_dtype=torch.float16,
        #             attn_implementation=self.attn_implementation,
        #             device_map="auto",
        #             low_cpu_mem_usage=True,
        #             # use_cache=False
        #             ).eval()
        #
        #
        #     if self.method in ["myalg", "snapkv","streamingllm","h2o"]:
        #
        #         if self.model_provider == 'LLaMA3': # 修改model加载方式，兼容我的代码
        #             replace_llama()
        #         elif self.model_provider == 'Mistral':
        #             replace_mistral()
        #
        #         if self.max_capacity_prompts != -1:
        #             max_capacity_prompts = self.max_capacity_prompts
        #
        #         self.model_to_test=AutoModelForCausalLM.from_pretrained(
        #             model_name,
        #             torch_dtype=torch.float16,
        #             attn_implementation=self.attn_implementation,
        #             device_map="auto",
        #             low_cpu_mem_usage=True,
        #             # use_cache=False
        #             ).eval()
        #
        #
        #         if self.method.lower() == "pyramidkv":
        #             window_sizes = 8
        #         elif self.method.lower() in ["snapkv","streamingllm","h2o"]:
        #             window_sizes = 32
        #
        #         kernel_sizes = 7
        #         pooling = "maxpool"
        #
        #
        #         layers = len(self.model_to_test.model.layers)
        #         # check if window_sizes is a list
        #         if not isinstance(window_sizes, list):
        #             window_sizes = [window_sizes] * layers
        #         if not isinstance(max_capacity_prompts, list):
        #             max_capacity_prompts = [max_capacity_prompts] * layers
        #         if not isinstance(kernel_sizes, list):
        #             kernel_sizes = [kernel_sizes] * layers
        #         for i in range(layers):
        #             self.model_to_test.model.layers[i].self_attn.config.window_size = window_sizes[i]
        #             self.model_to_test.model.layers[i].self_attn.config.max_capacity_prompt = max_capacity_prompts[i]
        #             self.model_to_test.model.layers[i].self_attn.config.kernel_size = kernel_sizes[i]
        #             self.model_to_test.model.layers[i].self_attn.config.pooling = pooling
        #
        #
        #         # self.model_to_test = tp.tensor_parallel(self.model_to_test, sharded=True)
        #
        # else:raise ValueError("model_provider must be either 'LLaMA3' or 'Mistral'")
            

    def logistic(self, x, L=100, x0=50, k=.1):
        if x == 0:
            return 0
        if x == 100:
            return 100
        return np.round(L / (1 + np.exp(-k * (x - x0))), 3)
    
    def bound_evaluate_and_log(self, *args):
        self.evaluate_and_log(*args)

    def run_test(self, args):

        # Run through each iteration of context_lengths and depths
        tasks = []
        for context_length in self.context_lengths:
            if context_length < args.s_len or context_length > args.e_len: continue
            for depth_percent in self.document_depth_percents:
                task = self.bound_evaluate_and_log(context_length, depth_percent)

    def generate_prompt(self, context):
        # Generate the prompt for the Anthropic model
        # Replace the following line with the appropriate prompt structure
        if(self.model_provider not in ["OpenAI", "Anthropic"]):
            test_format=f"<|im_start|> This is a very long story book: <book> {context} </book>.\n Based on the content of the book, Question: {self.retrieval_question}\nAnswer:"
            return test_format
        else: 
            return [
                {
                    "role": "system",
                    "content": "You are a helpful AI bot that answers questions for a user. Keep your response short and direct"
                },
                {
                    "role": "user",
                    "content": context
                    },
                {
                    "role": "user",
                    "content": f"{self.retrieval_question} Don't give information outside the document or repeat your findings. The document definitely contains the answer, and I'm 100% sure. So try your best to find it."
                },
                {
                    "role": "assistant",
                    "content":"",
                },
                
            ]

    def evaluate_and_log(self, context_length, depth_percent):
        # Checks to see if you've already checked a length/percent/version.
        # This helps if the program stop running and you want to restart later
        if self.save_results:
            if self.result_exists(context_length, depth_percent):
                # print("result exists, skipping")
                # return
                print("result exists, overwriting") # todo: remove this
            else:
                print("result does not exist, testing")

        # Go generate the required length context and place your needle statement in
        context = self.generate_context(context_length, depth_percent)

        # Prepare your message to send to the model you're going to evaluate
        prompt = self.generate_prompt(context)
        test_start_time = time.time()
        if(self.model_provider in ["LLaMA", "Mistral"]): # LLaMA3 ori
            prompt = self.enc(prompt, return_tensors="pt")
            input_ids = prompt['input_ids'].to(self.model_to_test.device)
            
            output_ids = self.model_to_test.generate(
                input_ids, 
                output_attentions=False,
                max_new_tokens=30,
                num_beams=1,
                do_sample=False,
                temperature=1.0,
                eos_token_id=[self.enc.eos_token_id, self.enc.encode("\n", add_special_tokens=False)[-1]]
            )
            response = self.enc.decode(output_ids[0][input_ids.shape[1]:], skip_special_tokens=True).strip()

        # clean cache
        if self.method in ['Sink', 'H2O', 'CAM', 'MyAlg', 'SnapKV']:
            for name, m in self.model_to_test.named_modules():
                if isinstance(m, TAGET_MODULE[f'{self.model_provider.lower()}_{self.method}']):
                    m._clean_cache()

        test_end_time = time.time()
        test_elapsed_time = test_end_time - test_start_time
        if len(response) != 0:
            score = scorer.score(self.needle, response)['rouge1'].fmeasure*10
        else:
            score = 0.0

        results = {
            'model' : self.model_name,
            'context_length' : int(context_length),
            'depth_percent' : float(depth_percent),
            'version' : self.results_version,
            'needle' : self.needle,
            'model_response' : response,
            'score' : score,
            'test_duration_seconds' : test_elapsed_time,
            'test_timestamp_utc' : datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S%z'), 
        }

        self.testing_results.append(results)

        if self.print_ongoing_status:
            print (f"-- Test Summary -- ")
            print (f"Duration: {test_elapsed_time:.1f} seconds")
            print (f"Context: {context_length} tokens")
            print (f"Depth: {depth_percent}%")
            print (f"Score: {score}")
            print (f"Needle: {self.needle.strip()}")
            print (f"Response: {response}\n")

        context_file_location = f'{self.model_version.replace(".", "_")}_len_{context_length}_depth_{int(depth_percent*100)}'

        if self.save_contexts:
            results['file_name'] : context_file_location

            # Save the context to file for retesting
            if not os.path.exists('results_needle/contexts'):
                os.makedirs('results_needle/contexts')

            if not os.path.exists(f'results_needle/contexts/{self.model_version}'):
                os.makedirs(f'results_needle/contexts/{self.model_version}')

            with open(f'results_needle/contexts/{self.model_version}/{context_file_location}_context.txt', 'w') as f:
                f.write(context)
            
        if self.save_results:
            # Save the context to file for retesting
            if not os.path.exists('results_needle/results'):
                os.makedirs('results_needle/results')
            
            if not os.path.exists(f'results_needle/results/{self.model_version}'):
                os.makedirs(f'results_needle/results/{self.model_version}')

            # Save the result to file for retesting
            p = f'results_needle/results/{self.model_version}/{context_file_location}_results.json'
            print("Writing at %s" % p)
            with open(p, 'w') as f:
                json.dump(results, f, ensure_ascii=False)

    def result_exists(self, context_length, depth_percent):
        """
        Checks to see if a result has already been evaluated or not
        """

        results_dir = 'results_needle/results/' + self.model_version
        print("Searching existing results at %s" % results_dir)
        if not os.path.exists(results_dir):
            return False
        for filename in os.listdir(results_dir):
            if filename.endswith('.json'):
                with open(os.path.join(results_dir, filename), 'r') as f:
                    result = json.load(f)
                    context_length_met = result['context_length'] == context_length
                    depth_percent_met = result['depth_percent'] == depth_percent
                    version_met = result.get('version', 1) == self.results_version
                    model_met = result['model'] == self.model_name
                    # import ipdb; ipdb.set_trace()
                    if context_length_met and depth_percent_met and version_met and model_met:
                        return True
        return False

    def generate_context(self, context_length, depth_percent):
        # Load up tiktoken so we navigate tokens more easily

        # Get your Paul Graham files loaded into a string
        context = self.read_context_files()

        # Truncate the Paul Graham essays to the context length you desire
        context = self.encode_and_trim(context, context_length)

        # Insert your random statement according to your depth percent
        context = self.insert_needle(context, depth_percent, context_length)

        return context
    
    def encode_text_to_tokens(self, text):
        if self.model_provider in ["Mistral", "LLaMA"]: # LLaMA3 ori
            return self.enc.encode(text)
        elif self.model_provider == "Anthropic":
            # Assuming you have a different encoder for Anthropic
            return self.enc.encode(text).ids
        else:
            return self.enc.encode(text)
            raise ValueError("model_provider must be either 'OpenAI' or 'Anthropic'")
    
    def insert_needle(self, context, depth_percent, context_length):
        tokens_needle = self.encode_text_to_tokens(self.needle)
        tokens_context = self.encode_text_to_tokens(context)

        # Reducing the context length by 150 buffer. This is to account for system message, the user question, and response.
        context_length -= self.final_context_length_buffer # todo: 这里标准情况应该设置为多少？

        # If your context + needle are longer than the context length (which it will be), then reduce tokens from the context by the needle length
        if len(tokens_context) + len(tokens_needle) > context_length:
            tokens_context = tokens_context[:context_length - len(tokens_needle)]

        if depth_percent == 100:
            # If your depth percent is 100 (which means your needle is the last thing in the doc), throw it at the end
            tokens_new_context = tokens_context + tokens_needle
        else:
            # Go get the position (in terms of tokens) to insert your needle
            insertion_point = int(len(tokens_context) * (depth_percent / 100))

            # tokens_new_context represents the tokens before the needle
            tokens_new_context = tokens_context[:insertion_point]

            # # We want to make sure that we place our needle at a sentence break so we first see what token a '.' is
            # # if(self.model_provider in ["LLaMA", "LongLLaMA"]): period_tokens = [29889, 869]
            # if(self.model_provider in ["LLaMA"]): period_tokens = [1, 869] # llama2
            # elif(self.model_provider == "LLaMA3"): period_tokens = [13] # todo: check here
            # elif(self.model_provider == "Mistral"): period_tokens = [842, 28723]
            # elif(self.model_provider == "GLM"): period_tokens = [918, 30930]
            # else: period_tokens = self.encode_text_to_tokens('.') # todo: period_tokens表示句号, 看一下这几个模型的句号分别是多少
            period_tokens = self.encode_text_to_tokens('.')
            
            # Then we iteration backwards until we find the first period
            while tokens_new_context and tokens_new_context[-1] not in period_tokens:
                insertion_point -= 1
                tokens_new_context = tokens_context[:insertion_point]

            print("insertion at %d" % insertion_point)
            # Once we get there, then add in your needle, and stick the rest of your context in on the other end.
            # Now we have a needle in a haystack
            tokens_new_context += tokens_needle + tokens_context[insertion_point:]

        # Convert back to a string and return it
        new_context = self.decode_tokens(tokens_new_context)
        return new_context

    def get_context_length_in_tokens(self, context):
        if self.model_provider in ["Mistral", "LLaMA"]: # LLaMA3 ori
            return len(self.enc.encode(context))
        else:
            return len(self.enc.encode(context))
            raise ValueError("model_provider must be either 'OpenAI' or 'Anthropic'")

    def read_context_files(self):
        context = ""
        max_context_length = max(self.context_lengths)

        while self.get_context_length_in_tokens(context) < max_context_length:
            for file in glob.glob(f"{self.haystack_dir}/*.txt"):
                with open(file, 'r') as f:
                    context += f.read()
        return context

    def get_tokens_from_context(self, context):
        if self.model_provider in ["Mistral", "LLaMA3"]: # LLaMA3 ori
            return self.enc.encode(context)
        else:
            return self.enc.encode(context)
            # raise ValueError("model_provider must be either 'OpenAI' or 'Anthropic'")
        
    def decode_tokens(self, tokens, context_length=None):
        if self.model_provider in ["Mistral", "LLaMA"]: # LLaMA3 ori
            return self.enc.decode(tokens[:context_length])
        else:
            return self.enc.decode(tokens[:context_length])
            # raise ValueError("model_provider must be either 'OpenAI' or 'Anthropic'")

    def encode_and_trim(self, context, context_length):
        tokens = self.get_tokens_from_context(context)
        if len(tokens) > context_length:
            context = self.decode_tokens(tokens, context_length)
        return context
    
    def get_results(self):
        return self.testing_results
    
    def print_start_test_summary(self):
        print ("\n")
        print ("Starting Needle In A Haystack Testing...")
        print (f"- Model: {self.model_name}")
        print (f"- Context Lengths: {len(self.context_lengths)}, Min: {min(self.context_lengths)}, Max: {max(self.context_lengths)}")
        print (f"- Document Depths: {len(self.document_depth_percents)}, Min: {min(self.document_depth_percents)}%, Max: {max(self.document_depth_percents)}%")
        print (f"- Needle: {self.needle.strip()}")
        print ("\n\n")

    def start_test(self, args):
        if self.print_ongoing_status:
            self.print_start_test_summary()
        #asyncio.run(self.run_test())
        self.run_test(args)


if __name__ == "__main__":
    # Tons of defaults set, check out the LLMNeedleHaystackTester's init for more info
    parser = argparse.ArgumentParser()
    parser.add_argument('-s', '--s_len', metavar='N', type=int, help='a number') # matters
    parser.add_argument('-e', '--e_len', metavar='N', type=int, help='a number') # matters
    parser.add_argument('--model_name', type=str, default=None, help='name of model') # matters
    parser.add_argument('--model_version', type=str, default=None, help='provider of model')
    parser.add_argument('--model_provider', type=str, default="LLaMA", help='which model to use')
    parser.add_argument('--step', type=int, default=1000)
    parser.add_argument('--method', type=str, default="full", choices=['FULL', 'Sink', 'H2O', 'SnapKV', 'MyAlg'])

    # parser.add_argument('--model_name_suffix', type=str, default=None, help='name of model')
    # parser.add_argument('--api_key', type=str, default="", help='OpenAI API Key')
    # parser.add_argument("--attn_implementation", type=str,  default="flash_attention_2", choices=["flash_attention_2", "sdpa", "None"])
    # parser.add_argument('--max_capacity_prompt', type=int, default=128)

    # todo: 添加一些各个方法对应的参数
    parser.add_argument("--sink_size", type=int, default=0)
    parser.add_argument("--former_size", type=int, default=500)
    parser.add_argument("--recent_size", type=int, default=500)
    parser.add_argument("--max_seq_len", type=int, default=100000)
    parser.add_argument("--sim_thrd", type=float, default=0)
    parser.add_argument("--redo_pe", default=False, action="store_true")  # 默认True，和streaming-ll一样使用位置重新编码

    # parser.add_argument("--class_sel", type=int, default=6) # ignore
    # parser.add_argument("--k_merge_sel", type=int, default=3) # ignore
    # parser.add_argument("--v_merge_sel", type=int, default=3) # ignore
    parser.add_argument("--protect_size", type=int, default=100)
    parser.add_argument("--recent_win", type=int, default=32)
    # parser.add_argument("--v_only_prune", default=False, action="store_true") # ignore
    # parser.add_argument("--layer_alloc", default=False, action="store_true") # ignore
    parser.add_argument("--pooling", type=str, default="mean")
    parser.add_argument("--kernel_size", type=int, default=7)

    args = parser.parse_args()

    args.model_name = f"{os.path.expanduser('~')}/.cache/huggingface/hub/{args.model_name}"

    ht = LLMNeedleHaystackTester(model_name=args.model_name, 
                                 # model_name_suffix=args.model_name_suffix,
                                 model_provider=args.model_provider, # matters: [llama, mistral], also model_type
                                 model_version=args.model_version,
                                 context_lengths_min=args.s_len, # matters, 100
                                 save_contexts=True,
                                 save_results=True,
                                 # openai_api_key=args.api_key,
                                 context_lengths_max=args.e_len, # matters, 8001
                                 step=args.step,  # matters, 100
                                 method=args.method, # matters: [full, sink, h2o, snapkv, myalg]
                                 # max_capacity_prompt=args.max_capacity_prompt, # matters # todo: replace, 这些方法只对prompt压缩，这里相当于cache_size参数
                                 # attn_implementation=args.attn_implementation
                                 sink_size=args.sink_size,
                                 former_size=args.former_size,
                                 recent_size=args.recent_size,
                                 max_seq_len=args.max_seq_len,
                                 sim_thrd=args.sim_thrd,
                                 redo_pe=args.redo_pe,
                                 protect_size=args.protect_size,
                                 recent_win=args.recent_win,
                                 pooling=args.pooling,
                                 kernel_size=args.kernel_size
                                 )

    ht.start_test(args)