#!/bin/bash

module purge
module load anaconda/2021.11 compilers/gcc/11.3.0 compilers/cuda/11.8 nccl/2.11.4-1_cuda11.8 cudnn/8.8.1.3_cuda12.x

source activate llama

export PYTHONUNBUFFERED=1
export HF_ENDPOINT=https://hf-mirror.com


CUDA_VISIBLE_DEVICES=0,1


#cache_size=205 # 5% cache
#cache_size=410 # 10% cache

for dataset_name in 'wikitext' 'pg19'; do
  python3 -u run_ppl_eval.py --compression_method FULL --num_eval_tokens 32000 --dataset_name ${dataset_name} --model_name_or_path longchat-7b-v1.5-32k
done

for dataset_name in 'pg19'; do
  python3 -u run_ppl_eval.py --compression_method FULL --num_eval_tokens 40000 --dataset_name ${dataset_name}
done
for dataset_name in 'pg19'; do
  python3 -u run_ppl_eval.py --compression_method FULL --num_eval_tokens 4096 --dataset_name ${dataset_name}
done


