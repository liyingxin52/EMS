#!/bin/bash

module purge
module load anaconda/2021.11 compilers/gcc/11.3.0 compilers/cuda/11.8 nccl/2.11.4-1_cuda11.8 cudnn/8.8.1.3_cuda12.x

source activate llama 

export PYTHONUNBUFFERED=1
export HF_ENDPOINT=https://hf-mirror.com

CUDA_VISIBLE_DEVICES=0
python -u run_longbench_pred.py --compression_method MyAlg --redo_pe \
  --sink_size 0 --former_size 128 --recent_size 128 --max_seq_len 640 \
   --sim_thrd 0.9 --k_merge_sel 1 --v_merge_sel 3 --class_sel 3 \
   --recent_win 16 --protect_size 64
