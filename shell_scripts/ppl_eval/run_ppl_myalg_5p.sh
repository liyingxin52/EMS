#!/bin/bash

module purge
module load anaconda/2021.11 compilers/gcc/11.3.0 compilers/cuda/11.8 nccl/2.11.4-1_cuda11.8 cudnn/8.8.1.3_cuda12.x

source activate llama

export PYTHONUNBUFFERED=1
export HF_ENDPOINT=https://hf-mirror.com

CUDA_VISIBLE_DEVICES=0


k_merge_sel=3
v_merge_sel=3
class_sel=6

recent_size=32
#recent_size=32
recent_win=$recent_size

#cache_size=82  # 2% cache
cache_size=205 # 5% cache
#cache_size=410 # 10% cache

former_size=$(( cache_size - recent_size ))

dataset_name='wikitext'

#for protect_size in 100; do  # 这里设置
#  for max_seq_len in 615 1025; do
#    for thrd in 0.7 0.8 0.9 0.75 0.85 0.65; do
##  for thrd in 0.7 0.8 0.9 0.75 0.85 0.65; do
##    for times in 3 5 10; do # 这里设置
##      max_seq_len=$(( times * cache_size ))
#
#      python3 -u run_ppl_eval.py --compression_method MyAlg --redo_pe \
#        --sink_size 0 --former_size ${former_size} --recent_size ${recent_size} --recent_win ${recent_win} \
#        --max_seq_len ${max_seq_len} --protect_size ${protect_size} \
#        --sim_thrd ${thrd} --num_eval_tokens 4096 --dataset_name wikitext
#    done
#  done
#done

for protect_size in 100 0; do  # 这里设置
  for max_seq_len in 1025; do
    for thrd in 0.7 0.8 0.9 0.75 0.85 0.65; do
#  for thrd in 0.7 0.8 0.9 0.75 0.85 0.65; do
#    for times in 3 5 10; do # 这里设置
#      max_seq_len=$(( times * cache_size ))

      python3 -u run_ppl_eval.py --compression_method MyAlg --redo_pe \
        --sink_size 0 --former_size ${former_size} --recent_size ${recent_size} --recent_win ${recent_win} \
        --max_seq_len ${max_seq_len} --protect_size ${protect_size} \
        --k_merge_sel $k_merge_sel --v_merge_sel $v_merge_sel --class_sel $class_sel \
        --sim_thrd ${thrd} --num_eval_tokens 4096 --dataset_name ${dataset_name}
    done
  done
done

for protect_size in 100 0; do  # 这里设置
  for max_seq_len in 1025; do
    for thrd in 0.7; do
#  for thrd in 0.7 0.8 0.9 0.75 0.85 0.65; do
#    for times in 3 5 10; do # 这里设置
#      max_seq_len=$(( times * cache_size ))

      python3 -u run_ppl_eval.py --compression_method MyAlg --redo_pe \
        --sink_size 0 --former_size ${former_size} --recent_size ${recent_size} --recent_win ${recent_win} \
        --max_seq_len ${max_seq_len} --protect_size ${protect_size} \
        --k_merge_sel $k_merge_sel --v_merge_sel $v_merge_sel --class_sel $class_sel \
        --sim_thrd ${thrd} --num_eval_tokens 40000 --dataset_name ${dataset_name}
    done
  done
done

