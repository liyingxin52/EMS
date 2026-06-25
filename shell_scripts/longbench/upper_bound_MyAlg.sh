#!/bin/bash

module purge
module load anaconda/2021.11 compilers/gcc/11.3.0 compilers/cuda/11.8 nccl/2.11.4-1_cuda11.8 cudnn/8.8.1.3_cuda12.x

source activate llama 

export PYTHONUNBUFFERED=1
export HF_ENDPOINT=https://hf-mirror.com

CUDA_VISIBLE_DEVICES=0

k_merge_sel=5
v_merge_sel=5
class_sel=6
protect_size=0 # this means auto protect, protect those > avg

thrd=2

method='MyAlg'

for i in 0 3 5 7 10
do
  unit_size=128
  recent_size=32
  recent_win=$recent_size
  times=$(( i + 2 ))
  max_seq_len=$(( unit_size * times ))
  former_size=$(( max_seq_len - recent_size ))

  python -u run_longbench_pred.py --compression_method ${method} --redo_pe \
    --sink_size 0 --former_size ${former_size} --recent_size ${recent_size} --max_seq_len ${max_seq_len} \
    --sim_thrd ${thrd} --k_merge_sel $k_merge_sel --v_merge_sel $v_merge_sel --class_sel $class_sel \
    --recent_win $recent_win --protect_size $protect_size
  echo "${method}, ${former_size} + ${recent_size} = ${max_seq_len}" \
    >>  ./scripts/longbench/lb_eval_log_upperbound.txt
  python run_longbench_eval.py --compression_method ${method} \
    --sink_size 0 --former_size ${former_size} --recent_size ${recent_size} --max_seq_len ${max_seq_len} \
    --sim_thrd ${thrd} --k_merge_sel $k_merge_sel --v_merge_sel $v_merge_sel --class_sel $class_sel \
    --recent_win $recent_win --protect_size $protect_size \
    >>  ./scripts/longbench/lb_eval_log_upperbound.txt
done


# sbatch -N 1 --gres=gpu:1 -p vip_gpu_ailab -A ai4multi ./test_run0.sh
# tail -f slurm-$jobid.out