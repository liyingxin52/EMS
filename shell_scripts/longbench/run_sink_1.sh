#!/bin/bash

module purge
module load anaconda/2021.11 compilers/gcc/11.3.0 compilers/cuda/11.8 nccl/2.11.4-1_cuda11.8 cudnn/8.8.1.3_cuda12.x

source activate llama

export PYTHONUNBUFFERED=1
export HF_ENDPOINT=https://hf-mirror.com

CUDA_VISIBLE_DEVICES=0

total_size=512
sink_size=4
recent_size=$((total_size - sink_size))

python -u run_longbench_pred.py --compression_method Sink --redo_pe --sink_size 4 --former_size 0 --recent_size ${recent_size}
echo "Sink, ${total_size}"  >>  ./scripts/longbench/lb_eval_log.txt
python run_longbench_eval.py --compression_method Sink  --sink_size 4 --former_size 0 --recent_size ${recent_size} \
  >>  ./scripts/longbench/lb_eval_log.txt

total_size=1024
sink_size=4
recent_size=$((total_size - sink_size))

python -u run_longbench_pred.py --compression_method Sink --redo_pe --sink_size 4 --former_size 0 --recent_size ${recent_size}
echo "Sink, ${total_size}"  >>  ./scripts/longbench/lb_eval_log.txt
python run_longbench_eval.py --compression_method Sink  --sink_size 4 --former_size 0 --recent_size ${recent_size} \
  >>  ./scripts/longbench/lb_eval_log.txt

# sbatch -N 1 --gres=gpu:1 -p vip_gpu_ailab -A ai4multi ./test_run0.sh
# tail -f slurm-$jobid.out