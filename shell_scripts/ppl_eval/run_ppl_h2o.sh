#!/bin/bash

module purge
module load anaconda/2021.11 compilers/gcc/11.3.0 compilers/cuda/11.8 nccl/2.11.4-1_cuda11.8 cudnn/8.8.1.3_cuda12.x

source activate llama

export PYTHONUNBUFFERED=1
export HF_ENDPOINT=https://hf-mirror.com

CUDA_VISIBLE_DEVICES=0




#cache_size=205 # 5% cache
#cache_size=410 # 10% cache

for dataset_name in 'pg19'; do
  for num_eval_tokens in  40000 4096; do

    former_size=41
    cache_size=82  # 2% cache 82
    recent_size=$(( cache_size - former_size ))
    python3 -u run_ppl_eval.py --compression_method H2O --redo_pe \
      --sink_size 0 --former_size ${former_size} --recent_size ${recent_size} \
      --num_eval_tokens ${num_eval_tokens} --dataset_name ${dataset_name} --dataset_name ${dataset_name} # --model_name_or_path longchat-7b-v1.5-32k

    former_size=102
    cache_size=205  # 5% cache 205
    recent_size=$(( cache_size - former_size ))
    python3 -u run_ppl_eval.py --compression_method H2O --redo_pe \
      --sink_size 0 --former_size ${former_size} --recent_size ${recent_size} \
      --num_eval_tokens ${num_eval_tokens} --dataset_name ${dataset_name} --dataset_name ${dataset_name} # --model_name_or_path longchat-7b-v1.5-32k

    former_size=205
    cache_size=410  # 10% cache 410
    recent_size=$(( cache_size - former_size ))
    python3 -u run_ppl_eval.py --compression_method H2O --redo_pe \
      --sink_size 0 --former_size ${former_size} --recent_size ${recent_size} \
      --num_eval_tokens ${num_eval_tokens} --dataset_name ${dataset_name} --dataset_name ${dataset_name} # --model_name_or_path longchat-7b-v1.5-32k

  done
done

#for dataset_name in 'pg19'; do
#  for num_eval_tokens in  32000; do
#
#    former_size=160
#    cache_size=320  # 1% cache 320
#    recent_size=$(( cache_size - former_size ))
#    python3 -u run_ppl_eval.py --compression_method H2O --redo_pe \
#      --sink_size 0 --former_size ${former_size} --recent_size ${recent_size} \
#      --num_eval_tokens ${num_eval_tokens} --dataset_name ${dataset_name} --dataset_name ${dataset_name} --model_name_or_path longchat-7b-v1.5-32k
#
#    former_size=320
#    cache_size=640  # 2% cache 640
#    recent_size=$(( cache_size - former_size ))
#    python3 -u run_ppl_eval.py --compression_method H2O --redo_pe \
#      --sink_size 0 --former_size ${former_size} --recent_size ${recent_size} \
#      --num_eval_tokens ${num_eval_tokens} --dataset_name ${dataset_name} --dataset_name ${dataset_name} --model_name_or_path longchat-7b-v1.5-32k
#
#
#    former_size=800
#    cache_size=1600  # 5% cache 1600
#    recent_size=$(( cache_size - former_size ))
#    python3 -u run_ppl_eval.py --compression_method H2O --redo_pe \
#      --sink_size 0 --former_size ${former_size} --recent_size ${recent_size} \
#      --num_eval_tokens ${num_eval_tokens} --dataset_name ${dataset_name} --dataset_name ${dataset_name} --model_name_or_path longchat-7b-v1.5-32k
#
#  done
#done