import glob
import os
import json
import argparse
import time

import numpy as np

from utils_longbench.metrics import (
    qa_f1_score, #
    rouge_zh_score,
    qa_f1_zh_score,
    rouge_score, #
    classification_score,
    retrieval_score,
    retrieval_zh_score,
    count_score,
    code_sim_score,
)

dataset2metric = {
    "narrativeqa": qa_f1_score, #
    "qasper": qa_f1_score, #
    "multifieldqa_en": qa_f1_score, #
    "multifieldqa_zh": qa_f1_zh_score,
    "hotpotqa": qa_f1_score, #
    "2wikimqa": qa_f1_score,
    "musique": qa_f1_score,
    "dureader": rouge_zh_score,
    "gov_report": rouge_score, #
    "qmsum": rouge_score,
    "multi_news": rouge_score,
    "vcsum": rouge_zh_score,
    "trec": classification_score,
    "triviaqa": qa_f1_score, #
    "samsum": rouge_score,
    "lsht": classification_score,
    "passage_retrieval_en": retrieval_score,
    "passage_count": count_score,
    "passage_retrieval_zh": retrieval_zh_score,
    "lcc": code_sim_score,
    "repobench-p": code_sim_score,
}

dataset2length = {
    "narrativeqa": 200, #
    "qasper": 200, #
    "multifieldqa_en": 150, #
    "multifieldqa_zh": 200,
    "hotpotqa": 200, #
    "2wikimqa": 200,
    "musique": 200,
    "dureader": 200,
    "gov_report": 200, #
    "qmsum": 200,
    "multi_news": 200,
    "vcsum": 200,
    "trec": 200,
    "triviaqa": 200, #
    "samsum": 200,
    "lsht": 200,
    "passage_retrieval_en": 200,
    "passage_count": 200,
    "passage_retrieval_zh": 200,
    "lcc": 500,
    "repobench-p": 500,
}

def parse_args(args=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default=None)
    parser.add_argument('--e', action='store_true', help="Evaluate on LongBench-E")
    parser.add_argument("--model_name_or_path", type=str, default=f"Llama-2-7b-chat-hf")

    # general parameters
    parser.add_argument("--compression_method", type=str, default='FULL')  # {'AttentionSink', 'H2O', 'MyAlg'}
    parser.add_argument("--dataset", type=str, default=None)
    parser.add_argument("--input_dir", type=str, default="outputs/eval_longbench")
    parser.add_argument("--output_dir", type=str, default="outputs/eval_longbench")

    parser.add_argument("--sink_size", type=int, default=0)
    parser.add_argument("--former_size", type=int, default=500)
    parser.add_argument("--recent_size", type=int, default=500)
    parser.add_argument("--max_seq_len", type=int, default=100000)
    parser.add_argument("--sim_thrd", type=float, default=0)
    parser.add_argument("--class_sel", type=int, default=1)
    parser.add_argument("--k_merge_sel", type=int, default=1)
    parser.add_argument("--v_merge_sel", type=int, default=3)
    parser.add_argument("--recent_win", type=int, default=0)
    parser.add_argument("--protect_size", type=int, default=0)
    parser.add_argument("--layer_alloc", default=False, action="store_true")
    parser.add_argument("--pooling", type=str, default="mean")

    return parser.parse_args(args)

def scorer_e(dataset, predictions, answers, lengths, all_classes):
    scores = {"0-4k": [], "4-8k": [], "8k+": []}
    for (prediction, ground_truths, length) in zip(predictions, answers, lengths):
        score = 0.
        if dataset in ["trec", "triviaqa", "samsum", "lsht"]:
            prediction = prediction.lstrip('\n').split('\n')[0]
        for ground_truth in ground_truths:
            score = max(score, dataset2metric[dataset](prediction, ground_truth, all_classes=all_classes))
        if length < 4000:
            scores["0-4k"].append(score)
        elif length < 8000:
            scores["4-8k"].append(score)
        else:
            scores["8k+"].append(score)
    for key in scores.keys():
        scores[key] = round(100 * np.mean(scores[key]), 2)
    return scores

def scorer(dataset, predictions, answers, all_classes):
    if len(predictions) == 0:
        return 0.0
    total_score = 0.
    for (prediction, ground_truths) in zip(predictions, answers):
        score = 0.
        if dataset in ["trec", "triviaqa", "samsum", "lsht", "qasper"]: # 这意味着llama3上其他的也需要重新eval？
            prediction = prediction.lstrip('\n').split('\n')[0]
        for ground_truth in ground_truths:
            score = max(score, dataset2metric[dataset](prediction, ground_truth, all_classes=all_classes))
        total_score += score
    return round(100 * total_score / len(predictions), 2)

if __name__ == '__main__':
    args = parse_args()
    args.model_name_or_path = f"{os.path.expanduser('~')}/.cache/huggingface/hub/{args.model_name_or_path}"
    # args.recent_win = args.recent_win if args.recent_win != 0 else args.recent_size

    total_cache_budget = args.sink_size + args.former_size + args.recent_size
    # expand_ratio = int((args.max_seq_len - total_cache_budget) / args.former_size)

    model_name = args.model_name_or_path.split('/')[-1]
    scores = dict()
    if args.e:
        path = os.path.join(args.input_dir, f"pred_e/{model_name}_{args.compression_method}/")
    else:
        path = os.path.join(args.input_dir, f"pred/{model_name}_{args.compression_method}/")
    # if args.dataset is None:
    #     all_files = os.listdir(path)
    # else:
    #     all_files = [os.path.join(path, f'{args.dataset}.jsonl')]

    e_str = '_e' if args.e else ''
    if args.compression_method == 'Sink' or args.compression_method == 'CAM':
        ext_str = f'_{args.sink_size}_{args.recent_size}'
    elif args.compression_method == 'H2O':
        ext_str = f"_{args.sink_size}_{args.former_size}_{args.recent_size}"
    elif args.compression_method == 'SnapKV':
        ext_str = f"_{args.former_size+args.recent_size}_{args.recent_size}"
    elif args.compression_method == 'MyAlg':
        if args.layer_alloc:
            la = '_la'
        else:
            la = ''
        if args.pooling == 'max':
            pooling = '_max'
        else:
            pooling = ''
        ext_str = (f"_{args.sink_size}_{args.former_size}_{args.recent_size}_{args.max_seq_len}_{args.sim_thrd}"
                   f"_{args.k_merge_sel}{args.v_merge_sel}{args.class_sel}_rw{args.recent_win}_p{args.protect_size}{pooling}{la}")
    else: # FULL
        ext_str = ""
    all_files = sorted(glob.glob(os.path.join(path, f'*{ext_str}.jsonl')))

    print("Evaluating on:", all_files)

    if args.e:
        datasets = ["qasper", "multifieldqa_en", "hotpotqa", "2wikimqa", "gov_report", "multi_news",
                    "trec", "triviaqa", "samsum", "passage_count", "passage_retrieval_en", "lcc", "repobench-p"]
    else:
        datasets = ["hotpotqa", "2wikimqa", "musique",  # multi-document qa
                    "multifieldqa_en", "narrativeqa", "qasper",  # single-document qa
                    "gov_report", "qmsum", "multi_news",  # summarization
                    "triviaqa", "samsum", "trec",  # few shot
                    "passage_retrieval_en", "passage_count",  # synthetic
                    "lcc", "repobench-p"]  # code

    for dataset_name in datasets:
        predictions, answers, lengths = [], [], []
        filename = None
        dataset = None
        match = False
        for filename in all_files:
            if not filename.endswith("jsonl"):
                continue
            dataset = filename.split('/')[-1][:-6]
            if dataset_name in dataset:
                dataset = dataset_name
                match = True
                break
        if not match:
        #     print(f'no match file for dataset {dataset_name}')
            continue

        unique_json_objects = set()

        # 打开 .jsonl 文件并读取数据
        with open(f"{filename}", 'r') as file:
            for line in file:
                # 将每行的 JSON 字符串转换为 Python 字典
                json_obj = json.loads(line.strip())
                # 将 Python 字典转换回 JSON 字符串，并将其添加到集合中以去除重复项
                # 使用 json.dumps 的 sort_keys 参数确保键的顺序一致，以便相同内容的 JSON 对象生成相同的字符串
                unique_json_objects.add(json.dumps(json_obj, sort_keys=True))

        # 将去重后的 JSON 对象写回到新的 .jsonl 文件
        with open(f"{filename[:-6]}_de.jsonl", 'w') as file:
            for json_str in unique_json_objects:
                file.write(json_str + '\n')

        with open(f"{filename[:-6]}_de.jsonl", "r", encoding="utf-8") as f:
            for line in f:
                data = json.loads(line)
                predictions.append(data["pred"])
                answers.append(data["answers"])
                all_classes = data["all_classes"]
                if "length" in data:
                    lengths.append(data["length"])

        for data in unique_json_objects:
            predictions.append(data["pred"])
            answers.append(data["answers"])
            all_classes = data["all_classes"]
            if "length" in data:
                lengths.append(data["length"])

        if len(predictions) != dataset2length[dataset]:
            print(f'predicted dataset {dataset} is not enough')
            print(f'predicted length: {len(predictions)}, total length: {dataset2length[dataset]}')

        if args.e:
            score = scorer_e(dataset, predictions, answers, lengths, all_classes)
        else:
            score = scorer(dataset, predictions, answers, all_classes)
        scores[dataset] = score

    out_path = os.path.join(path, "results.txt")
    with open(out_path, "a") as f:
        time_stamp = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(time.time()))

        e_str = '_e' if args.e else ''
        if args.compression_method == 'Sink' or args.compression_method == 'CAM':
            ext_str = f'_sink{args.sink_size}_recent{args.recent_size}'
        elif args.compression_method == 'H2O':
            ext_str = f"_sink{args.sink_size}_hh{args.former_size}_recent{args.recent_size}"
        elif args.compression_method == 'MyAlg':
            ext_str = (f"_sink{args.sink_size}_hh{args.former_size}_recent{args.recent_size}_max{args.max_seq_len}_thrd{args.sim_thrd}"
                       f"_{args.k_merge_sel}{args.v_merge_sel}{args.class_sel}")
        else:  # FULL
            ext_str = ""
        all_files = sorted(glob.glob(os.path.join(path, f'*{ext_str}.jsonl')))

        total_sum = sum(scores.values())
        num_values = len(scores)
        mean_score = total_sum / num_values if num_values != 0 else 0

        f.write(f'[{time_stamp}]  {ext_str}\n')
        json.dump(scores, f, ensure_ascii=False, indent=4)

        print(f'[{time_stamp}] (num: {num_values}, avg: {mean_score})')
        print(scores)
        print('')