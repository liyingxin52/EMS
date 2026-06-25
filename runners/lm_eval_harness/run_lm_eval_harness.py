import argparse
import json, tqdm
import os

import torch
import copy


from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig

from utils_lm_eval.modify_llama import convert_kvcache_llama_heavy_recent, LlamaAttention_heavy_hitter
from utils_lm_eval.modify_llama_myalg_ratioBudget import convert_kvcache_llama_myalg, LlamaAttention_myalg
from utils_lm_eval.modify_llama_cam_ratioBudget import convert_kvcache_llama_cam, LlamaAttention_cam
from utils_lm_eval.modify_llama_sink_ratioBudget import convert_kvcache_llama_sink, LlamaAttention_sink
# from utils_lm_eval.modify_gptneox import convert_kvcache_gpt_neox_heavy_recent, GPTNeoXAttention_Mask
from utils_lm_eval.modify_opt import convert_kvcache_opt_heavy_recent, OPTAttention_Mask

# os.environ["CUDA_VISIBLE_DEVICES"] = '5'

ENABLE_Heavy_Hitter_FUNCTIONS = {
    "llama": convert_kvcache_llama_heavy_recent,
    "opt": convert_kvcache_opt_heavy_recent,
    # "gpt_neox": convert_kvcache_gpt_neox_heavy_recent,
}

ENABLE_MyAlg_FUNCTIONS = {
    "llama": convert_kvcache_llama_myalg,
    "opt": convert_kvcache_opt_heavy_recent,
    # "gpt_neox": convert_kvcache_gpt_neox_heavy_recent,
}

ENABLE_Sink_FUNCTIONS = {
    "llama": convert_kvcache_llama_sink,
    "opt": convert_kvcache_opt_heavy_recent,
    # "gpt_neox": convert_kvcache_gpt_neox_heavy_recent,
}

ENABLE_CAM_FUNCTIONS = {
    "llama": convert_kvcache_llama_cam,
    "opt": convert_kvcache_opt_heavy_recent,
    # "gpt_neox": convert_kvcache_gpt_neox_heavy_recent,
}

if __name__ == '__main__':

    parser = argparse.ArgumentParser(
                        prog = 'ProgramName',
                        description = 'What the program does',
                        epilog = 'Text at the bottom of help')

    parser.add_argument('--task', type=str, default='copa')
    parser.add_argument('--shots', type=int, default=0)
    # parser.add_argument('--input-path', type=str, default=None)
    # parser.add_argument('--output-path', type=str, default=None)
    parser.add_argument('--enable_small_cache', action='store_true')
    parser.add_argument('--model-path', type=str, default='/home/mingzi/workspace/llama/llama-2-7b-hf')
    parser.add_argument('--model-type', type=str, default='llama')
    parser.add_argument("--cache-dir", type=str, default='../../checkpoint/')

    parser.add_argument("--sink-size", type=int, default=4)
    parser.add_argument("--heavy-ratio", type=float, default=0.1)
    parser.add_argument("--recent-ratio", type=float, default=0.1)
    parser.add_argument("--expand-ratio", type=int, default=0) # 默认Inf
    parser.add_argument('--method', type=str, default='h2o') # 调用时可以改为 myalg
    args = parser.parse_args()

    input_path = os.path.join('./outputs/lm_eval/datasets/', f'{args.task}-{args.shots}.jsonl')
    if args.method == 'myalg':
        print(f'expand_ratio: {args.expand_ratio}')
        output_path = os.path.join(f'./outputs/lm_eval/{args.method}_{args.expand_ratio}_results2/',
                                   f'{args.task}-{args.shots}-{args.model_type}-{args.method}.jsonl')
    elif args.method == 'sink' or args.method == 'cam':
        output_path = os.path.join(f'./outputs/lm_eval/{args.method}_start{args.sink_size}_results2/',
                                   f'{args.task}-{args.shots}-{args.model_type}-{args.method}.jsonl')
    else:
        output_path = os.path.join(f'./outputs/lm_eval/{args.method}_results2/',
                                   f'{args.task}-{args.shots}-{args.model_type}-{args.method}.jsonl')
    if not os.path.exists(os.path.dirname(output_path)):
        os.mkdir(os.path.dirname(output_path))
    model_path = args.model_path

    config = AutoConfig.from_pretrained(model_path, cache_dir=args.cache_dir)
    tokenizer = AutoTokenizer.from_pretrained(model_path, cache_dir=args.cache_dir)
    model = AutoModelForCausalLM.from_pretrained(model_path, cache_dir=args.cache_dir, torch_dtype=torch.float16)

    if args.enable_small_cache:
        print('Enable Small Cache Size')
        checkpoint = copy.deepcopy(model.state_dict())
        config.heavy_ratio = args.heavy_ratio
        config.recent_ratio = args.recent_ratio
        if args.method == 'myalg':
            config.expand_ratio = args.expand_ratio
            model = ENABLE_MyAlg_FUNCTIONS[args.model_type](model, config)
        elif args.method == 'cam':
            config.sink_size = args.sink_size
            config.total_ratio = args.heavy_ratio + args.recent_ratio
            config.merge_token = True
            model = ENABLE_CAM_FUNCTIONS[args.model_type](model, config)
        elif args.method == 'sink':
            config.sink_size = args.sink_size
            config.total_ratio = args.heavy_ratio + args.recent_ratio
            model = ENABLE_Sink_FUNCTIONS[args.model_type](model, config)
        else:
            model = ENABLE_Heavy_Hitter_FUNCTIONS[args.model_type](model, config)
        model.load_state_dict(checkpoint)

    model.half().eval().cuda() # 只用1张卡就够了吗？

    requests = []
    with open(input_path, 'r') as f:
        for line in f:
            if line.strip() != '':
                requests.append(json.loads(line))

    results = []
    with torch.no_grad():
        # i = 0
        for request in tqdm.tqdm(requests):
            result = {'request': request, 'result': {}}
            # print(f'{i} - request: {request}')
            # i += 1
            prompt = request['prompt']
            input_ids = tokenizer(prompt, add_special_tokens=False, return_tensors='pt').input_ids.to(model.device)

            logits = model(input_ids).logits.log_softmax(dim=-1) # 仅返回一个token

            values, indices = logits.squeeze(0).topk(dim=-1, k=1)
            tokens = tokenizer.convert_ids_to_tokens(input_ids.squeeze(0))
            
            gold_indices = input_ids[:, 1:] # skip first
            logprobs = [None] + torch.gather(logits, -1, gold_indices.unsqueeze(-1)).squeeze(-1).squeeze(0).detach().cpu().tolist()
            top_logprobs = [None] + [{tokenizer.convert_ids_to_tokens(i.item()): v.item()} for v, i in zip(values.squeeze(-1), indices.squeeze(-1))]
            
            result['result'] = {
                "choices": [
                    {
                        "text": prompt, 
                        "logprobs": {
                            "tokens": tokens, # prompt编码后的tokens
                            "token_logprobs": logprobs, # 原tokens对应生成结果的对数似然
                            "top_logprobs": top_logprobs, # 生成结果中最大似然结果对应的 值和对数似然
                            "text_offset": []
                        }, 
                        "finish_reason": "length"
                    }
                ], 
                "request_time": {
                    "batch_time": 0, 
                    "batch_size": 1}
            }
            
            results.append(result)
            # model._reset_masks()

    with open(output_path, 'w') as f:
        for result in results:
            f.write(json.dumps(result) + '\n')