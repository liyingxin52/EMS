# PPL 

3090*2

```shell
dataset=wikitext # or c4

# FULL
CUDA_VISIBLE_DEVICES=0,1  python3 run_ppl_eval.py --compression_method FULL --num_eval_tokens 4096 --dataset_name ${dataset}

# Sink
CUDA_VISIBLE_DEVICES=0,1  python3 run_ppl_eval.py --compression_method AttentionSink --redo_pe --sink_size 4 --former_size 0 --recent_size 78 --num_eval_tokens 4096 --dataset_name ${dataset}
CUDA_VISIBLE_DEVICES=0,1  python3 run_ppl_eval.py --compression_method H2O --redo_pe --sink_size 4 --former_size 0 --recent_size 78 --num_eval_tokens 4096 --dataset_name ${dataset} # 或者用H2O加上Sink就好

# H2O
CUDA_VISIBLE_DEVICES=0,1  python3 run_ppl_eval.py --compression_method H2O --sink_size 0 --former_size 41 --recent_size 41 --num_eval_tokens 4096 --dataset_name ${dataset} --redo_pe

# MyAlg3
thrd=0.9
CUDA_VISIBLE_DEVICES=0,1  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 0 --former_size 41 --recent_size 41 --sim_thrd ${thrd} --num_eval_tokens 4096 --dataset_name ${dataset} --redo_pe --max_seq_len 82 # ratio 0
CUDA_VISIBLE_DEVICES=0,1  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 0 --former_size 41 --recent_size 41 --sim_thrd ${thrd} --num_eval_tokens 4096 --dataset_name ${dataset} --redo_pe --max_seq_len 205 # ratio 3
CUDA_VISIBLE_DEVICES=0,1  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 0 --former_size 41 --recent_size 41 --sim_thrd ${thrd} --num_eval_tokens 4096 --dataset_name ${dataset} --redo_pe --max_seq_len 287 # ratio 5
CUDA_VISIBLE_DEVICES=0,1  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 0 --former_size 41 --recent_size 41 --sim_thrd ${thrd} --num_eval_tokens 4096 --dataset_name ${dataset} --redo_pe --max_seq_len 492 # ratio 10
CUDA_VISIBLE_DEVICES=0,1  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 0 --former_size 41 --recent_size 41 --sim_thrd ${thrd} --num_eval_tokens 4096 --dataset_name ${dataset} --redo_pe # ratio Inf
```



# LongBench

3090*3

dataset的选择在 `run_longbench_pred.py` 文件中197行，选择要测试的数据集。

```shell
# FULL
# pred
CUDA_VISIBLE_DEVICES=0,1,2 python run_longbench_pred.py --compression_method FULL --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
# eval
python run_longbench_eval.py --compression_method FULL --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'

# Sink
# pred
CUDA_VISIBLE_DEVICES=0,1,2 python run_longbench_pred.py --compression_method Sink --sink_size 4 --former_size 1 --recent_size 252 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
# eval
python run_longbench_eval.py --compression_method Sink --sink_size 4 --recent_size 252 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'

# H2O
CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=0,1,2 python run_longbench_pred.py --compression_method H2O --redo_pe --sink_size 0 --former_size 128 --recent_size 128 --max_seq_len 640 --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
# eval
python run_longbench_eval.py --compression_method H2O --sink_size 0 --former_size 128 --recent_size 128 --max_seq_len 640 --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'

# MyAlg
k_merge_sel=5
v_merge_sel=5
class_sel=4
sim_thrd=0.9
# pred
CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=0,1,2 python run_longbench_pred.py --compression_method MyAlg --redo_pe --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd ${sim_thrd} --max_seq_len 640 --k_merge_sel ${k_merge_sel} --v_merge_sel ${v_merge_sel} --class_sel ${class_sel} --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
# eval
python run_longbench_eval.py --compression_method MyAlg --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd ${sim_thrd} --max_seq_len 640 --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
```





2024/8/29

- `run_longbench_pred.py` 用streaming跑 Transformers 3.37
  - 跑H2O、FULL
  - todo：添加对Sink、CAM、MyAlg的支持
- `run_longbench_pred_ori.py` 用streaming2跑（原来的）
  - 跑Sink、CAM、MyAlg

- `run_ppl_eval` 用streaming2跑（原来的）Transformers 3.33

