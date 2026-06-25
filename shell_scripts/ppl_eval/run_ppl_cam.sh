#!/bin/bash

module purge
module load anaconda/2021.11 compilers/gcc/11.3.0 compilers/cuda/11.8 nccl/2.11.4-1_cuda11.8 cudnn/8.8.1.3_cuda12.x

source activate llama

export PYTHONUNBUFFERED=1
export HF_ENDPOINT=https://hf-mirror.com

CUDA_VISIBLE_DEVICES=0




former_size=0


#for dataset_name in 'wikitext' 'c4' 'pg19'; do
#  for num_eval_tokens in  40000 4096; do
#
##    sink_size=4
##    cache_size=82  # 2% cache
##    recent_size=$(( cache_size - sink_size ))
##    python3 -u run_ppl_eval.py --compression_method CAM --redo_pe \
##      --sink_size 4 --former_size ${former_size} --recent_size ${recent_size} \
##      --num_eval_tokens ${num_eval_tokens} --dataset_name ${dataset_name} --dataset_name ${dataset_name} # --model_name_or_path longchat-7b-v1.5-32k
#
##    sink_size=4
##    cache_size=205  # 5% cache
##    recent_size=$(( cache_size - sink_size ))
##    python3 -u run_ppl_eval.py --compression_method CAM --redo_pe \
##      --sink_size 4 --former_size ${former_size} --recent_size ${recent_size} \
##      --num_eval_tokens ${num_eval_tokens} --dataset_name ${dataset_name} --dataset_name ${dataset_name} # --model_name_or_path longchat-7b-v1.5-32k
#
#    sink_size=4
#    cache_size=410  # 10% cache
#    recent_size=$(( cache_size - sink_size ))
#    python3 -u run_ppl_eval.py --compression_method CAM --redo_pe \
#      --sink_size 4 --former_size ${former_size} --recent_size ${recent_size} \
#      --num_eval_tokens ${num_eval_tokens} --dataset_name ${dataset_name} --dataset_name ${dataset_name} # --model_name_or_path longchat-7b-v1.5-32k
#
#  done
#done


for dataset_name in 'wikitext' 'c4' 'pg19'; do
  for num_eval_tokens in 32000; do

#    sink_size=4
#    cache_size=320  # 1% cache
#    recent_size=$(( cache_size - sink_size ))
#    python3 -u run_ppl_eval.py --compression_method CAM --redo_pe \
#      --sink_size 4 --former_size ${former_size} --recent_size ${recent_size} \
#      --num_eval_tokens ${num_eval_tokens} --dataset_name ${dataset_name} --dataset_name ${dataset_name} --model_name_or_path longchat-7b-v1.5-32k

#    sink_size=4
#    cache_size=640  # 2% cache
#    recent_size=$(( cache_size - sink_size ))
#    python3 -u run_ppl_eval.py --compression_method CAM --redo_pe \
#      --sink_size 4 --former_size ${former_size} --recent_size ${recent_size} \
#      --num_eval_tokens ${num_eval_tokens} --dataset_name ${dataset_name} --dataset_name ${dataset_name} --model_name_or_path longchat-7b-v1.5-32k

    sink_size=4
    cache_size=1600  # 5% cache
    recent_size=$(( cache_size - sink_size ))
    python3 -u run_ppl_eval.py --compression_method CAM --redo_pe \
      --sink_size 4 --former_size ${former_size} --recent_size ${recent_size} \
      --num_eval_tokens ${num_eval_tokens} --dataset_name ${dataset_name} --dataset_name ${dataset_name} --model_name_or_path longchat-7b-v1.5-32k

  done
done

