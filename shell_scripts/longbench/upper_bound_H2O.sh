#!/bin/bash

module purge
module load anaconda/2021.11 compilers/gcc/11.3.0 compilers/cuda/11.8 nccl/2.11.4-1_cuda11.8 cudnn/8.8.1.3_cuda12.x

source activate llama 

export PYTHONUNBUFFERED=1
export HF_ENDPOINT=https://hf-mirror.com

CUDA_VISIBLE_DEVICES=0


method='H2O'

for i in 0 3 5 7 10
do
  recent_size=128
  times=$(( i + 1 ))
  former_size=$(( times * recent_size ))
  max_seq_len=$(( former_size + recent_size ))

  python -u run_longbench_pred.py --compression_method ${method} \
    --sink_size 0 --former_size ${former_size} --recent_size ${recent_size}
  echo "${method}, ${former_size} + ${recent_size} = ${max_seq_len}" \
    >>  ./scripts/longbench/lb_eval_log_upperbound.txt
  python run_longbench_eval.py --compression_method ${method} \
    --sink_size 0 --former_size ${former_size} --recent_size ${recent_size} \
    >>  ./scripts/longbench/lb_eval_log_upperbound.txt
done


# sbatch -N 1 --gres=gpu:1 -p vip_gpu_ailab -A ai4multi ./test_run0.sh
# tail -f slurm-$jobid.out