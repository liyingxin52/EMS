#!/bin/bash

module purge
module load anaconda/2021.11 compilers/cuda/12.1  compilers/cuda/12.1 nccl/2.19.1-1_cuda12.1 cudnn/8.9.5.29_cuda12.x

source activate streaming

export PYTHONUNBUFFERED=1
export HF_ENDPOINT=https://hf-mirror.com
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

CUDA_VISIBLE_DEVICES=0

#total_size=2048  # 256, 512, 1024, 2048

#for total_size in 256 512 1024 2048; do
#
#  recent_size=$((total_size / 2))
#  former_size=$((total_size - recent_size))
#
#  model_name_or_path='Mistral-7B-Instruct-v0.2'
#
#  # dataset_subset 0 (core test)
#  python -u run_longbench_pred.py --compression_method H2O --former_size ${former_size} --recent_size ${recent_size} \
#    --model_name_or_path ${model_name_or_path} --model_type mistral --dataset_subset 0
#  echo "H2O, ${former_size}+${recent_size}, dataset_subset 0" \
#    >>  ./scripts/longbench_mistral/lb_eval_log.txt
#  python run_longbench_eval.py --compression_method H2O  --former_size ${former_size} --recent_size ${recent_size} \
#    --model_name_or_path ${model_name_or_path} \
#    >>  ./scripts/longbench_mistral/lb_eval_log.txt
#
#  # dataset_subset 123 (supplement test)
#  python -u run_longbench_pred.py --compression_method H2O --former_size ${former_size} --recent_size ${recent_size} \
#    --model_name_or_path ${model_name_or_path} --model_type mistral --dataset_subset 1230
#  echo "H2O, ${former_size}+${recent_size}, dataset_subset 1230" \
#    >>  ./scripts/longbench_mistral/lb_eval_log.txt
#  python run_longbench_eval.py --compression_method H2O  --former_size ${former_size} --recent_size ${recent_size} \
#    --model_name_or_path ${model_name_or_path} \
#    >>  ./scripts/longbench_mistral/lb_eval_log.txt
#
#done

for total_size in 512; do

  recent_size=$((total_size / 2))
  former_size=$((total_size - recent_size))

  model_name_or_path='Mistral-7B-Instruct-v0.2'

#  # dataset_subset 0 (core test)
#  python -u run_longbench_pred.py --compression_method H2O --former_size ${former_size} --recent_size ${recent_size} \
#    --model_name_or_path ${model_name_or_path} --model_type mistral --dataset_subset 0
#  echo "H2O, ${former_size}+${recent_size}, dataset_subset 0" \
#    >>  ./scripts/longbench_mistral/lb_eval_log.txt
#  python run_longbench_eval.py --compression_method H2O  --former_size ${former_size} --recent_size ${recent_size} \
#    --model_name_or_path ${model_name_or_path} \
#    >>  ./scripts/longbench_mistral/lb_eval_log.txt
#
#  # dataset_subset 123 (supplement test)
#  python -u run_longbench_pred.py --compression_method H2O --former_size ${former_size} --recent_size ${recent_size} \
#    --model_name_or_path ${model_name_or_path} --model_type mistral --dataset_subset 1230
  echo "H2O, ${former_size}+${recent_size}, dataset_subset 1230" \
    >>  ./scripts/longbench_mistral/lb_eval_log.txt
  python run_longbench_eval.py --compression_method H2O  --former_size ${former_size} --recent_size ${recent_size} \
    --model_name_or_path ${model_name_or_path} \
    >>  ./scripts/longbench_mistral/lb_eval_log.txt

done

# sbatch -N 1 --gres=gpu:1 -p vip_gpu_ailab -A ai4multi ./test_run0.sh
# tail -f slurm-$jobid.out