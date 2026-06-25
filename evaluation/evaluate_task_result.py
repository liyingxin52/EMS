import argparse
import json
import os
import datetime

from lm_eval import evaluator, tasks
from tasks import EvalHarnessAdaptor

def json_to_key(obj):
    return json.dumps(obj)


if __name__ == '__main__':
    

    parser = argparse.ArgumentParser(
                        prog = 'ProgramName',
                        description = 'What the program does',
                        epilog = 'Text at the bottom of help')

    parser.add_argument('--method', type=str, default='h2o')
    # parser.add_argument('--result-file', type=str, default='result.jsonl')
    parser.add_argument('--task', type=str, default='copa')
    parser.add_argument('--model-type', type=str, default='llama')
    parser.add_argument('--debug', action='store_true', default=False)
    parser.add_argument('--shots', type=int, default=0)
    parser.add_argument('--sink-size', type=int, default=0)
    parser.add_argument('--expand-ratio', type=int, default=0)
    args = parser.parse_args()

    result_file = f'{args.task}-{args.shots}-{args.model_type}-{args.method}.jsonl'
    if args.method == 'myalg':
        result_file = os.path.join(f'./outputs/lm_eval/{args.method}_{args.expand_ratio}_results2/', result_file)
    elif args.method == 'sink' or args.method == 'cam':
        result_file = os.path.join(f'./outputs/lm_eval/{args.method}_start{args.sink_size}_results2/', result_file)
    else:
        result_file = os.path.join(f'./outputs/lm_eval/{args.method}_results2/', result_file)
    dump_results_dir = os.path.dirname(result_file)
    dump_results_path = os.path.join(dump_results_dir, 'results_' + args.task + '.txt')

    if args.model_type == 'opt':
        os.environ['MODEL_NAME'] = "facebook/opt-66b"
    elif args.model_type == 'bloom':
        os.environ['MODEL_NAME'] = "bigscience/bloom"
    elif args.model_type == 'gpt_neox':
        os.environ['MODEL_NAME'] = "EleutherAI/gpt-neox-20b"
    elif args.model_type == 'llama':
        os.environ['MODEL_NAME'] = "huggyllama/llama-7b"
    else:
        assert False

    seq = 1024
    total_batch = 1
    pe = 'fixed'

    class RealRunner:
        
        def __init__(self, args):
            
            self.results = {}
            
            with open(result_file, 'r') as f:
                
                for line in f:
                    if line.strip() == '':
                        continue
                    
                    item = json.loads(line)
                    
                    request = item['request']
                    result = item['result']
                    
                    self.results[json_to_key(request)] = result
            
            print(f"{len(self.results)} items in the cache")
        
        def eval(self, batch):
            
            from tasks.eval_harness import tokenizer
            
            mask_loss = []
            each_correct = []

            for i, text in enumerate(batch['text']):
                
                request = {
                        "best_of": 1, 
                        "echo": True, 
                        "logprobs": 1, 
                        "max_tokens": 0, 
                        "model": "x", 
                        "n": 1, 
                        "prompt": text, 
                        "request_type": "language-model-inference", 
                        "stop": None, 
                        "temperature": 0, 
                        "top_p": 1
                    }
                
                key = json_to_key(request)
                
                correct = True
                
                if key in self.results:
                    result = self.results[key]
                    
                    token_logprobs = result['choices'][0]['logprobs']['token_logprobs']
                    tokens = result['choices'][0]['logprobs']['tokens']
                    top_logprobs = result['choices'][0]['logprobs']['top_logprobs']
                    assert token_logprobs[0] is None
                    
                    token_ids = tokenizer.convert_tokens_to_ids(tokens)
                    
                    obs = batch['obs'][i]
                    target = batch['target'][i]
                    eval_mask = batch['eval_mask'][i] # ?? # 每个任务是不是有不同的mask？
                    
                    n_positive = 0
                    sum_lobprob = 0
                    if args.debug:
                        print(target)
                    for i, mask in enumerate(eval_mask):
                        try:
                            
                            if i+1 >= len(tokens):
                                break
                            
                            if mask == True: # 猜测mask应该是从某处p开始为True，从p开始往后完全一致才算正确
                                if args.debug:
                                    print(tokens[i+1], next(iter(top_logprobs[i+1].keys())))
                                correct = correct and (tokens[i+1] == next(iter(top_logprobs[i+1].keys())))
                                sum_lobprob += token_logprobs[i+1]
                                n_positive += 1
                        except Exception as e:
                            raise e
                    
                    # avg_logprob = sum(token_logprobs[1:]) / (len(token_logprobs) - 1)
                    avg_logprob = sum_lobprob / n_positive
                    
                    mask_loss.append( - avg_logprob)
            
                    each_correct.append( correct )
                    
                else:
                    assert False
                

            out = {
                'mask_loss': mask_loss,
                'each_correct': each_correct,
            }
            
            
            return out

    t = RealRunner(args)

    adaptor = EvalHarnessAdaptor(t, seq, total_batch, shrink=pe != "fixed")

    results = evaluator.evaluate(adaptor, tasks.get_task_dict([args.task
                                                               #"lambada_openai",
                                                               #"piqa",
                                                               #"hellaswag",
                                                               #"winogrande", # ok
                                                               #"mathqa",
                                                               #"pubmedqa",
                                                               # "boolq",
                                                               # "cb",
                                                               # "copa", # ok
                                                               # "multirc",
                                                               # "record",
                                                               # "wic",
                                                               # "wsc",
                                                               ]), False, args.shots, None)
    
    dumped = json.dumps(results, indent=2)
    with open(dump_results_path, 'a') as f:
        print(f'write to {dump_results_path}')
        f.write(f'[{datetime.datetime.now()}] task: {args.task}, model_type: {args.model_type}, shots: {str(args.shots)}\n')
        f.write(dumped)
        f.write('\n')
    print(dumped)