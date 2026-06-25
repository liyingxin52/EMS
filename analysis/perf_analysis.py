import argparse
import copy
import time

import torch
from accelerate import load_checkpoint_and_dispatch
from tqdm import tqdm
import os
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig
from datasets import load_dataset
from torch.nn import CrossEntropyLoss
from streaming_llm.kv_cache import StartRecentKVCache

# before
# from utils_lm_eval.modify_llama_myalg_fixBudget_new4ppl import convert_kvcache_llama_MyAlg
from utils_lm_eval.modify_llama_myalg_fixBudget_new4ppl_simplify_perf import convert_kvcache_llama_MyAlg
from utils_lm_eval.modify_llama_h2o_fixBudget import convert_kvcache_llama_heavy_recent
from utils_lm_eval.modify_llama_cam_fixBudget_ppl import convert_kvcache_llama_cam
# from utils_lm_eval.modify_llama_cam_fixBudget_ppl_fa import convert_kvcache_llama_cam
# from utils_lm_eval.modify_llama_utils import replace_llama

# after
from utils_real_drop.modify_llama import H2OLlamaForCausalLM_streaming


import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
# os.chdir('/home/mingzi/workspace/H2O/h2o_hf/') # for debug on M_ps

device = "cuda"

ENABLE_CAM_FUNCTIONS = {
    "llama": convert_kvcache_llama_cam,
    # "opt": convert_kvcache_opt_heavy_recent,
    # "gpt_neox": convert_kvcache_gpt_neox_heavy_recent,
}

ENABLE_Heavy_Hitter_FUNCTIONS = {
    "llama": convert_kvcache_llama_heavy_recent,
    # "opt": convert_kvcache_opt_heavy_recent,
    # "gpt_neox": convert_kvcache_gpt_neox_heavy_recent,
}

ENABLE_MyAlg_FUNCTIONS = {
    "llama": convert_kvcache_llama_MyAlg,
    # "opt": convert_kvcache_opt_heavy_recent,
    # "gpt_neox": convert_kvcache_gpt_neox_heavy_recent,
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

    # parser.add_argument("--k_merge_sel", type=int, default=5)
    # parser.add_argument("--v_merge_sel", type=int, default=5)
    # parser.add_argument("--class_sel", type=int, default=6)
    parser.add_argument("--protect_size", type=int, default=0)
    parser.add_argument("--recent_win", type=int, default=0)
    # parser.add_argument("--kernel_size", type=int, default=7)
    # parser.add_argument("--v_only_prune", default=False, action="store_true")
    # parser.add_argument("--layer_alloc", default=False, action="store_true")
    # parser.add_argument("--pooling", type=str, default="mean")

    # Sink
    # start_size, recent_size = former_size, recent_size
    parser.add_argument("--enable_start_recent_kv_cache", default=True, action="store_true")
    parser.add_argument("--enable_pos_shift", default=True, action="store_true")

    parser.add_argument("--bsz", type=int, default=1)
    parser.add_argument("--input_len", type=int, default=4096)
    parser.add_argument("--output_len", type=int, default=4096)

    args = parser.parse_args()
    args.model_name_or_path = f"{os.path.expanduser('~')}/.cache/huggingface/hub/{args.model_name_or_path}"
    return args

args = parse_args()
model_name = args.model_name_or_path.split('/')[-1]

if args.dataset_name == 'wikitext':
    # data = load_dataset('wikitext', 'wikitext-2-raw-v1', split='test')
    # from datasets import Dataset
    # selected_dataset = Dataset.from_dict({'text': data['text'][:1000]})
    # # 将 Dataset 对象保存为 JSON 文件
    # selected_dataset.to_json('./wikitext-2-raw-v1-text/wikitext_test.json')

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
    data = load_json_lines('./wikitext-2-raw-v1-text/wikitext_test.json')

elif args.dataset_name == 'c4':
    data = load_dataset('allenai/c4', data_files={'train': 'en/c4-train.00000-of-01024.json.gz'}, split='train')
    # data = load_dataset('allenai/c4', data_files={'validation': 'en/c4-validation.00000-of-00008.json.gz'}, split='validation')
elif args.dataset_name == 'pg19':
    # data = load_dataset('pg19', split='test') # TODO: pg19还加载不了

    items = []
    with open('./deepmind-pg19/test_10146.txt', 'r', encoding='utf-8') as file:
        # 读取文件中的所有内容为一个字符串
        item = file.read()
        items.append(item)
    data = {'text': items}

else:
    print('Unsupport dataset!')
    exit()

nlls = [] # neg_log_likelihood 负对数似然
loss_fn = CrossEntropyLoss(reduction="none")
past_key_values = None

if args.compression_method == 'Sink':
    print('Evaluate PPL using Sink')
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(args.model_name_or_path, device_map="auto", torch_dtype=torch.float16,
                                                 trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is not None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
        else:
            tokenizer.pad_token_id = 0
    model.eval()
    if args.enable_start_recent_kv_cache:
        if "llama" in model.config.model_type:
            k_seq_dim = v_seq_dim = 2
        elif "mpt" in model.config.model_type:
            v_seq_dim = 2
            k_seq_dim = 3
        elif "pythia" in model.config.model_type:
            k_seq_dim = v_seq_dim = 2
        elif "falcon" in model.config.model_type:
            v_seq_dim = 1
            k_seq_dim = 1
        else:
            raise ValueError(f"got {model.config.model_type}")
        kv_cache = StartRecentKVCache(
            start_size=args.sink_size,
            recent_size=args.recent_size,
            k_seq_dim=k_seq_dim,
            v_seq_dim=v_seq_dim,
        )
    else:
        kv_cache = None
    if args.enable_pos_shift:
        if "llama" in model.config.model_type:
            from streaming_llm.pos_shift.modify_llama import enable_llama_pos_shift_attention
            enable_llama_pos_shift_attention(model)
        elif "falcon" in model.config.model_type:
            from streaming_llm.pos_shift.modify_falcon import enable_falcon_pos_shift_attention
            enable_falcon_pos_shift_attention(model)
        elif "gpt_neox" in model.config.model_type:
            from streaming_llm.pos_shift.modify_gpt_neox import enable_gpt_neox_pos_shift_attention
            enable_gpt_neox_pos_shift_attention(model)
        elif "mpt" in model.config.model_type:
            pass
        else:
            raise ValueError(f"got {model.config.model_type}")

elif args.compression_method == 'H2O':
    print('Evaluate PPL using H2O')

    # # ----------- implementation 1 -----------
    # tokenizer = AutoTokenizer.from_pretrained(
    #     args.model_name_or_path,
    #     trust_remote_code=True,
    # )
    # config = AutoConfig.from_pretrained(args.model_name_or_path, trust_remote_code=True)
    # config.hh_size = args.former_size
    # config.recent_size = args.recent_size
    # model = H2OLlamaForCausalLM_streaming.from_pretrained(
    #     args.model_name_or_path,
    #     device_map="auto",
    #     config=config,
    #     torch_dtype=torch.float16
    # ).half()
    # model.eval()

    # ----------- implementation 2 -----------
    config = AutoConfig.from_pretrained(args.model_name_or_path,
                                        trust_remote_code=True)
    if model_name == 'Llama-2-7b-chat-hf' or model_name == 'longchat-7b-v1.5-32k':
        config.rope_theta = 10000.0
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path,
                                              trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(args.model_name_or_path,
                                                 device_map='auto',
                                                 torch_dtype=torch.float16,
                                                 trust_remote_code=True)
    checkpoint = copy.deepcopy(model.state_dict())
    config.sink_size = args.sink_size
    config.hh_size = args.former_size
    config.recent_size = args.recent_size
    config.redo_pe = args.redo_pe
    model = ENABLE_Heavy_Hitter_FUNCTIONS[args.model_type](model, config)
    # model.load_state_dict(checkpoint)
    model = load_checkpoint_and_dispatch(model,
                                         checkpoint=args.model_name_or_path,
                                         device_map="auto",
                                         offload_folder='offload',
                                         no_split_module_classes=["LlamaDecoderLayer"],
                                         offload_state_dict=True,
                                         dtype=torch.float16).half()
    model.eval()

elif args.compression_method == 'CAM':
    print('Evaluate PPL using CAM')
    # replace_llama()

    config = AutoConfig.from_pretrained(args.model_name_or_path,
                                        trust_remote_code=True)
    if model_name == 'Llama-2-7b-chat-hf' or model_name == 'longchat-7b-v1.5-32k':
        config.rope_theta = 10000.0
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path,
                                              trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(args.model_name_or_path,
                                                 device_map='auto',
                                                 torch_dtype=torch.float16,
                                                 trust_remote_code=True)
    checkpoint = copy.deepcopy(model.state_dict())
    config.sink_size = args.sink_size
    config.hh_size = args.former_size
    config.recent_size = args.recent_size
    config.redo_pe = args.redo_pe
    model = ENABLE_CAM_FUNCTIONS[args.model_type](model, config)
    # model.load_state_dict(checkpoint)
    model = load_checkpoint_and_dispatch(model,
                                         checkpoint=args.model_name_or_path,
                                         device_map="auto",
                                         offload_folder='offload',
                                         no_split_module_classes=["LlamaDecoderLayer"],
                                         offload_state_dict=True,
                                         dtype=torch.float16).half()
    model.eval()

elif args.compression_method == 'FULL':
    print('Evaluate PPL using FULL')
    config = AutoConfig.from_pretrained(args.model_name_or_path,
                                        trust_remote_code=True)
    if model_name == 'Llama-2-7b-chat-hf' or model_name == 'longchat-7b-v1.5-32k':
        config.rope_theta = 10000.0
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path,
                                              trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(args.model_name_or_path,
                                                 device_map='auto',
                                                 torch_dtype=torch.float16,
                                                 trust_remote_code=True)
    #checkpoint = copy.deepcopy(model.state_dict())
    #config.sink_size = args.sink_size
    #config.hh_size = args.former_size
    #config.recent_size = args.recent_size
    #config.redo_pe = args.redo_pe
    #model = ENABLE_Heavy_Hitter_FUNCTIONS[args.model_type](model, config)
    # model.load_state_dict(checkpoint)
    model = load_checkpoint_and_dispatch(model,
                                         checkpoint=args.model_name_or_path,
                                         device_map="auto",
                                         offload_folder='offload',
                                         no_split_module_classes=["LlamaDecoderLayer"],
                                         offload_state_dict=True,
                                         dtype=torch.float16).half()
    model.eval()


elif args.compression_method == 'MyAlg':
    print('Evaluate PPL using MyAlg')
    config = AutoConfig.from_pretrained(args.model_name_or_path,
                                        trust_remote_code=True)
    if model_name == 'Llama-2-7b-chat-hf' or model_name == 'longchat-7b-v1.5-32k':
        config.rope_theta = 10000.0
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path,
                                              trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(args.model_name_or_path,
                                                 device_map='auto',
                                                 torch_dtype=torch.float16,
                                                 trust_remote_code=True)
    checkpoint = copy.deepcopy(model.state_dict())
    # config.sink_size = args.sink_size
    config.hh_size = args.former_size
    config.recent_size = args.recent_size
    config.max_seq_len = args.max_seq_len
    config.sim_thrd = args.sim_thrd
    # config.k_merge_sel = args.k_merge_sel
    # config.v_merge_sel = args.v_merge_sel
    config.protect_size = args.protect_size
    config.recent_win = args.recent_win
    # config.v_only_prune = args.v_only_prune
    # config.layer_alloc = args.layer_alloc
    # config.pooling = args.pooling
    # config.class_sel = args.class_sel
    config.redo_pe = args.redo_pe
    model = ENABLE_MyAlg_FUNCTIONS[args.model_type](model, config)
    # model.load_state_dict(checkpoint)
    model = load_checkpoint_and_dispatch(model,
                                         checkpoint=args.model_name_or_path,
                                         device_map="auto",
                                         offload_folder='offload',
                                         no_split_module_classes=["LlamaDecoderLayer"],
                                         offload_state_dict=True,
                                         dtype=torch.float16).half()

else:
    print('Unsupport compression method!')
    exit()

compress_rate = (args.former_size + args.recent_size) / args.num_eval_tokens
file_name = f'{args.dataset_name}_{args.num_eval_tokens}_{args.sink_size}_{args.former_size}_{args.recent_size}'

os.makedirs(args.output_dir, exist_ok=True)
os.makedirs(f"{args.output_dir}/{args.compression_method}_log", exist_ok=True)
# f = open(f"{args.output_dir}/{args.compression_method}_{args.dataset_name}_log_v2_1_ratio{args.max_seq_len}.txt", "w")
# f = open(f"{args.output_dir}/{args.compression_method}_log/{file_name}.txt", "w")

num_eval_tokens = 0
processed_text = ''

time_output_path = f'./outputs/time/{args.compression_method}/{file_name}_time_analysis.txt'
if not os.path.exists(os.path.dirname(time_output_path)):
    os.makedirs(os.path.dirname(time_output_path))
with open(time_output_path, "w") as f_time:
    f_time.truncate()

# f.close()
print(args)


# start_time = time.time()
# print(f"start time: {time.strftime('%Y-%m-%d %H:%M:%S',time.localtime(start_time))}]")
start_event_total = torch.cuda.Event(enable_timing=True)
end_event_total = torch.cuda.Event(enable_timing=True)
# 记录总时间开始 +++++++++++++++++++++++++++++++++++++++++++
torch.cuda.synchronize()
start_event_total.record()

# batched inference with fix io length
# bsz = 1
# input_length = 4096  # Specify your input length
# generation_length = 4096  # Specify the length for generation

# # before
# texts = data["text"][:args.bsz]
# for i in range(args.bsz):
#     print(f"---------{i}--{len(texts[i])}-------")
#     print(texts[i])

# 将其拼接，直到达到
bsz_i, bsz_len = 0, 0
text_i, text_len = 0, 0
texts = [""] * args.bsz
while bsz_i < args.bsz:
    while text_len < args.input_len * 5:
        cur_len = len(data["text"][text_i])
        texts[bsz_i] += data["text"][text_i][:min(cur_len, args.input_len * 5 - text_len)]
        text_len += cur_len
        text_i += 1
    text_i += 1
    text_len = 0
    bsz_i += 1
    print(f"{bsz_i} - {len(texts[bsz_i - 1])}")

# Tokenize the batch of texts
tokenizer.pad_token = '[PAD]'
encodings = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=args.input_len)
input_ids = encodings.input_ids.to(model.device)  # Move input to the correct device

print(encodings.input_ids.shape)
print(input_ids.shape)

# Specify the past_key_values and cache usage
print('start generating')
generated_outputs = model.generate(
    input_ids,
    max_new_tokens=args.output_len,  # Define the number of tokens to generate
    past_key_values=past_key_values,   # Use past key values for efficient generation
    use_cache=True,                    # Enable cache usage for batched inference
    num_return_sequences=1,            # You can adjust this based on how many outputs per input you want
    do_sample=False                    # Set to True if sampling is desired instead of greedy decoding
)

# end_time = time.time()
# print(f'time: {end_time - start_time}')
# time_stamp = time.strftime('%Y-%m-%d %H:%M:%S',time.localtime(end_time))

# 记录总时间结束 +++++++++++++++++++++++++++++++++++++++++++
torch.cuda.synchronize()
end_event_total.record()
# 等待事件完成并计算时间
torch.cuda.synchronize()
time_total = start_event_total.elapsed_time(end_event_total)
print("============================")
print(f"total generating time: {time_total/1000} s")


print(f'generate_len: {generated_outputs[0].shape}\n')

# for i, text in enumerate(data["text"][: args.num_samples]):
#     print('------ processing text id: ' + str(i))
#     encodings = tokenizer(text, return_tensors="pt")
#
#     # print(encodings.input_ids[:, :10])
#
#     seq_len = encodings.input_ids.size(1)
#     # print(f"seq_len: {seq_len}")
#     pbar = tqdm(range(0, seq_len - 1))
#
#     for idx in pbar:
#         input_ids = encodings.input_ids[:, idx : idx + 1].to(model.device)
#         with torch.no_grad():
#             # 打开一个文件，将time1,2,3输出到文件
#             with open(time_output_path, "a") as f_time:
#                 f_time.write(f"decoding_idx: {i}-{idx}\n")
#
#             if args.compression_method == 'Sink':
#                 outputs = model(input_ids, past_key_values=past_key_values, use_cache=True) # 输出和输入相同数量的tokens
#                 logits = outputs.logits.view(-1, model.config.vocab_size)
#                 past_key_values = outputs.past_key_values
#                 label = encodings.input_ids[:, idx + 1 : idx + 2].to(logits.device).view(-1)
#                 neg_log_likelihood = loss_fn(logits, label)
#                 if logits.shape[0] != 1:
#                     print('logits.shape[0] != 1')
#                 if kv_cache is not None:
#                     past_key_values = kv_cache(past_key_values) # 取 Sink + Local window
#
#             elif args.compression_method == 'H2O' or args.compression_method == 'FULL' or args.compression_method == 'CAM':
#                 outputs = model(input_ids, past_key_values=past_key_values, use_cache=True)
#                 logits = outputs.logits.view(-1, model.config.vocab_size)
#                 past_key_values = outputs.past_key_values
#                 label = encodings.input_ids[:, idx + 1: idx + 2].to(logits.device).view(-1)
#                 neg_log_likelihood = loss_fn(logits, label)
#                 if logits.shape[0] != 1:
#                     print('logits.shape[0] != 1')
#
#             elif args.compression_method == 'MyAlg':
#                 outputs = model(input_ids, past_key_values=past_key_values, use_cache=True)
#                 logits = outputs.logits.view(-1, model.config.vocab_size)
#                 past_key_values = outputs.past_key_values
#                 label = encodings.input_ids[:, idx + 1: idx + 2].to(logits.device).view(-1)
#                 neg_log_likelihood = loss_fn(logits, label)
#                 if logits.shape[0] != 1:
#                     print('logits.shape[0] != 1')
#
#             else:
#                 print('Unsupport compression method!')
#                 exit()
#         nlls.append(neg_log_likelihood)
#         pbar.set_description(
#             f"[{num_eval_tokens}/{args.num_eval_tokens}] nll: {neg_log_likelihood.item():.2f}, ppl: {torch.exp(neg_log_likelihood).item():.2f}"
#         )
#         print(neg_log_likelihood.item(), file=f, flush=True)
#         num_eval_tokens += 1
#         if args.num_eval_tokens is not None and num_eval_tokens >= args.num_eval_tokens:
#             processed_text = processed_text + text[:idx + 1]
#             break
#     if args.num_eval_tokens is not None and num_eval_tokens >= args.num_eval_tokens:
#         processed_text = processed_text + text
#         break
#     processed_text = processed_text + text
#
# f.close()
#
# print('----------Start Print Processed Text-----------')
# # print(processed_text)
# print('----------End Print Processed Text-----------')
#
# ppl = torch.exp(torch.stack(nlls).mean())
# print(f'PPL: {ppl.item()}')
# # with open(f"{args.output_dir}/{args.dataset_name}_ppl_{args.compression_method}_rs{args.recent_size}_total{args.former_size+args.recent_size}_max{args.max_seq_len}.txt", "a") as f:
# with open(f"{args.output_dir}/{args.dataset_name}_ppl.txt", "a") as f:
#     end_time = time.time()
#     print(f'time: {end_time - start_time}')
#     time_stamp = time.strftime('%Y-%m-%d %H:%M:%S',time.localtime(end_time))
#
#     f.write(f"[{time_stamp}]  model_name: {model_name}, compression_method: {args.compression_method}, num_eval_tokens: {args.num_eval_tokens}, "
#             f"sink_size: {args.sink_size}, former_size: {args.former_size}, recent_size: {args.recent_size}, "
#             f"sim_thrd: {args.sim_thrd}, protect_size: {args.protect_size}, "
#             f"k_merge_sel: {args.k_merge_sel}, v_merge_sel: {args.v_merge_sel}, class_sel: {args.class_sel}, "
#             f"kernel_size: {args.kernel_size}, pooling: {args.pooling}, "
#             f"redo_pe: {args.redo_pe}, max_seq_len:{args.max_seq_len}, time: {(end_time - start_time)}\n")
#     f.write(f"PPL: {ppl.item()}\n\n")
