#!/bin/bash

module purge
module load anaconda/2021.11 compilers/gcc/11.3.0 compilers/cuda/11.8 nccl/2.11.4-1_cuda11.8 cudnn/8.8.1.3_cuda12.x

source activate llama 

export PYTHONUNBUFFERED=1
export HF_ENDPOINT=https://hf-mirror.com

CUDA_VISIBLE_DEVICES=0

k_merge_sel=1
v_merge_sel=3
class_sel=3
protect_size=32
recent_win=32

for thrd in 0.9 0.8 2.0 0.7
do
  python -u run_longbench_pred.py --compression_method MyAlg --redo_pe \
    --sink_size 0 --former_size 128 --recent_size 128 --max_seq_len 896 \
    --sim_thrd $thrd --k_merge_sel $k_merge_sel --v_merge_sel $v_merge_sel --class_sel $class_sel \
    --recent_win $recent_win --protect_size $protect_size
  echo "MyAlg5, ${k_merge_sel}${v_merge_sel}${class_sel}, thrd${thrd}, protect_size${protect_size}, rw${recent_win}"
  python run_longbench_eval.py --compression_method MyAlg \
    --sink_size 0 --former_size 128 --recent_size 128 --max_seq_len 640 \
    --sim_thrd $thrd --k_merge_sel $k_merge_sel --v_merge_sel $v_merge_sel --class_sel $class_sel \
    --recent_win $recent_win --protect_size $protect_size \
    >>  ./scripts/longbench/lb_eval_log.txt
done


# sbatch -N 1 --gres=gpu:1 -p vip_gpu_ailab -A ai4multi ./test_run0.sh
# tail -f slurm-$jobid.out