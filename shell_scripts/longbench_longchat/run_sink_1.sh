#!/bin/bash

module purge
module load anaconda/2021.11 compilers/cuda/12.1  compilers/cuda/12.1 nccl/2.19.1-1_cuda12.1 cudnn/8.9.5.29_cuda12.x

source activate streaming

export PYTHONUNBUFFERED=1
export HF_ENDPOINT=https://hf-mirror.com

CUDA_VISIBLE_DEVICES=0

total_size=256  # 256, 512, 1024, 2048
#for total_size in 256, 512, 1024, 2048
recent_size=$((total_size - 4))

model_name_or_path='longchat-7b-v1.5-32k'

# dataset_subset 0 (core test)
python -u run_longbench_pred.py --compression_method Sink --sink_size 4 --former_size 0 --recent_size ${recent_size} \
  --model_name_or_path ${model_name_or_path} --dataset_subset 100
echo "Sink, ${former_size}+${recent_size}, dataset_subset 0123" \
  >>  ./scripts/longbench_longchat/lb_eval_log.txt
python run_longbench_eval.py --compression_method Sink --sink_size 4 --former_size 0 --recent_size ${recent_size} \
  --model_name_or_path ${model_name_or_path} \
  >>  ./scripts/longbench_longchat/lb_eval_log.txt


## dataset_subset 0 (core test)
#python -u run_longbench_pred.py --compression_method Sink --sink_size 4 --former_size 0 --recent_size ${recent_size} \
#  --model_name_or_path ${model_name_or_path}
#echo "Sink, ${former_size}+${recent_size}, dataset_subset 0" \
#  >>  ./scripts/longbench_llama3/lb_eval_log.txt
#python run_longbench_eval.py --compression_method Sink --sink_size 4 --former_size 0 --recent_size ${recent_size} \
#  --model_name_or_path ${model_name_or_path} \
#  >>  ./scripts/longbench_llama3/lb_eval_log.txt
#
## dataset_subset 123 (supplement test)
#python -u run_longbench_pred.py --compression_method Sink --sink_size 4 --former_size 0 --recent_size ${recent_size} \
#  --model_name_or_path ${model_name_or_path}
#echo "Sink, ${former_size}+${recent_size}, dataset_subset 123" \
#  >>  ./scripts/longbench_llama3/lb_eval_log.txt
#python run_longbench_eval.py --compression_method Sink --sink_size 4 --former_size 0 --recent_size ${recent_size} \
#  --model_name_or_path ${model_name_or_path} \
#  >>  ./scripts/longbench_llama3/lb_eval_log.txt

# sbatch -N 1 --gres=gpu:1 -p vip_gpu_ailab -A ai4multi ./test_run0.sh
# tail -f slurm-$jobid.out