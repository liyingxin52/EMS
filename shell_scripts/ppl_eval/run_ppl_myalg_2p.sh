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

recent_size=32  # 这里设置
#recent_size=32
recent_win=$recent_size

#cache_size=82  # 2% cache
#cache_size=205 # 5% cache
#cache_size=410 # 10% cache

#former_size=$(( cache_size - recent_size ))

#dataset_name='c4'

### llama2 - 40000 - pg19
#thrd=0.7
#for protect_size in 100 0; do # [在测]
#  for dataset_name in "pg19"; do
#    cache_size=82
#    former_size=$(( cache_size - recent_size ))
#    max_seq_len=$(( 5 * cache_size ))
#    python3 -u run_ppl_eval.py --compression_method MyAlg --redo_pe \
#        --sink_size 0 --former_size ${former_size} --recent_size ${recent_size} --recent_win ${recent_win} \
#        --max_seq_len ${max_seq_len} --protect_size ${protect_size} \
#        --sim_thrd ${thrd} --num_eval_tokens 40000 --dataset_name ${dataset_name}
#
#    cache_size=205
#    former_size=$(( cache_size - recent_size ))
#    max_seq_len=$(( 4 * cache_size ))
#    python3 -u run_ppl_eval.py --compression_method MyAlg --redo_pe \
#        --sink_size 0 --former_size ${former_size} --recent_size ${recent_size} --recent_win ${recent_win} \
#        --max_seq_len ${max_seq_len} --protect_size ${protect_size} \
#        --sim_thrd ${thrd} --num_eval_tokens 40000 --dataset_name ${dataset_name}
#
#    cache_size=410
#    former_size=$(( cache_size - recent_size ))
#    max_seq_len=$(( 3 * cache_size ))
#    python3 -u run_ppl_eval.py --compression_method MyAlg --redo_pe \
#        --sink_size 0 --former_size ${former_size} --recent_size ${recent_size} --recent_win ${recent_win} \
#        --max_seq_len ${max_seq_len} --protect_size ${protect_size} \
#        --sim_thrd ${thrd} --num_eval_tokens 40000 --dataset_name ${dataset_name}
#
#  done
#done

## longchat 32000 - wikitext, c4, pg19 【26号上午来跑这个】
thrd=0.7
for protect_size in 100 0; do
#  for dataset_name in "wikitext", "c4", "pg19"; do # 在测
  for dataset_name in "pg19"; do
    cache_size=320
    former_size=$(( cache_size - recent_size ))
    max_seq_len=$(( 4 * cache_size ))
    python3 -u run_ppl_eval.py --compression_method MyAlg --redo_pe \
        --sink_size 0 --former_size ${former_size} --recent_size ${recent_size} --recent_win ${recent_win} \
        --max_seq_len ${max_seq_len} --protect_size ${protect_size} \
        --sim_thrd ${thrd} --num_eval_tokens 32000 --dataset_name ${dataset_name} \
        --model_name_or_path longchat-7b-v1.5-32k

    cache_size=640
    former_size=$(( cache_size - recent_size ))
    max_seq_len=$(( 3 * cache_size ))
    python3 -u run_ppl_eval.py --compression_method MyAlg --redo_pe \
        --sink_size 0 --former_size ${former_size} --recent_size ${recent_size} --recent_win ${recent_win} \
        --max_seq_len ${max_seq_len} --protect_size ${protect_size} \
        --sim_thrd ${thrd} --num_eval_tokens 32000 --dataset_name ${dataset_name} \
        --model_name_or_path longchat-7b-v1.5-32k

    cache_size=1600
    former_size=$(( cache_size - recent_size ))
    max_seq_len=$(( 2 * cache_size ))
    python3 -u run_ppl_eval.py --compression_method MyAlg --redo_pe \
        --sink_size 0 --former_size ${former_size} --recent_size ${recent_size} --recent_win ${recent_win} \
        --max_seq_len ${max_seq_len} --protect_size ${protect_size} \
        --sim_thrd ${thrd} --num_eval_tokens 32000 --dataset_name ${dataset_name} \
        --model_name_or_path longchat-7b-v1.5-32k

  done
done




#protect_size=16 # 0, 16, 32, 41, 100

#for protect_size in 100; do  # 这里设置
#  for max_seq_len in 410 512 574 820; do
#    for thrd in 0.7 0.8 0.9 0.75 0.85 0.65; do
##    for thrd in 0.0 2.0 0.9 0.8 0.7 0.6 0.5 0.4 0.3 0.2 0.1; do
##      for times in 5; do # 这里设置
##        max_seq_len=$(( times * cache_size ))
#
#      python3 -u run_ppl_eval.py --compression_method MyAlg --redo_pe \
#        --sink_size 0 --former_size ${former_size} --recent_size ${recent_size} --recent_win ${recent_win} \
#        --max_seq_len ${max_seq_len} --protect_size ${protect_size} \
#        --sim_thrd ${thrd} --num_eval_tokens 4096 --dataset_name wikitext --kernel_size 7
#    done
#  done
#done

#for protect_size in 100 0; do  # 这里设置
#  for max_seq_len in 410; do
#    for thrd in 0.65 0.7 0.75; do
##    for thrd in 0.0 2.0 0.9 0.8 0.7 0.6 0.5 0.4 0.3 0.2 0.1; do
##      for times in 5; do # 这里设置
##        max_seq_len=$(( times * cache_size ))
#
#      python3 -u run_ppl_eval.py --compression_method MyAlg --redo_pe \
#        --sink_size 0 --former_size ${former_size} --recent_size ${recent_size} --recent_win ${recent_win} \
#        --max_seq_len ${max_seq_len} --protect_size ${protect_size} \
#        --k_merge_sel $k_merge_sel --v_merge_sel $v_merge_sel --class_sel $class_sel \
#        --sim_thrd ${thrd} --num_eval_tokens 4096 --dataset_name ${dataset_name} --kernel_size 7
#    done
#  done
#done


#for protect_size in 100 0; do  # 这里设置
#  for max_seq_len in 410; do
#    for thrd in 0.65; do
##    for thrd in 0.0 2.0 0.9 0.8 0.7 0.6 0.5 0.4 0.3 0.2 0.1; do
##      for times in 5; do # 这里设置
##        max_seq_len=$(( times * cache_size ))
#
#      python3 -u run_ppl_eval.py --compression_method MyAlg --redo_pe \
#        --sink_size 0 --former_size ${former_size} --recent_size ${recent_size} --recent_win ${recent_win} \
#        --max_seq_len ${max_seq_len} --protect_size ${protect_size} \
#        --sim_thrd ${thrd} --num_eval_tokens 40000 --dataset_name ${dataset_name} --kernel_size 7
#    done
#  done
#done
