#!/bin/bash

module purge
module load anaconda/2021.11 compilers/cuda/12.1  compilers/cuda/12.1 nccl/2.19.1-1_cuda12.1 cudnn/8.9.5.29_cuda12.x

source activate streaming

export PYTHONUNBUFFERED=1
export HF_ENDPOINT=https://hf-mirror.com
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

CUDA_VISIBLE_DEVICES=0

for bsz in 1 4 8 16 2; do

  CUDA_VISIBLE_DEVICES=6,7 python perf_analysis_tk.py --compression_method MyAlg --redo_pe \
    --sink_size 0 --former_size 224 --recent_size 32 --sim_thrd 0.6 --max_seq_len 1024 --recent_win 32 \
    --bsz ${bsz} --input_len 4096 --output_len 128 --test_num 2

  CUDA_VISIBLE_DEVICES=6,7 python perf_analysis_tk.py --compression_method MyAlg --redo_pe \
    --sink_size 0 --former_size 224 --recent_size 32 --sim_thrd 0.6 --max_seq_len 1024 --recent_win 32 \
    --bsz ${bsz} --input_len 4096 --output_len 1024 --test_num 2

  CUDA_VISIBLE_DEVICES=6,7 python perf_analysis_tk.py --compression_method MyAlg --redo_pe \
    --sink_size 0 --former_size 224 --recent_size 32 --sim_thrd 0.6 --max_seq_len 1024 --recent_win 32 \
    --bsz ${bsz} --input_len 4096 --output_len 4096 --test_num 2

  ############

  CUDA_VISIBLE_DEVICES=6,7 python perf_analysis_tk.py --compression_method MyAlg --redo_pe \
    --sink_size 0 --former_size 224 --recent_size 32 --sim_thrd 0.6 --max_seq_len 1024 --recent_win 32 \
    --bsz ${bsz} --input_len 1024 --output_len 128 --test_num 2

  CUDA_VISIBLE_DEVICES=6,7 python perf_analysis_tk.py --compression_method MyAlg --redo_pe \
    --sink_size 0 --former_size 224 --recent_size 32 --sim_thrd 0.6 --max_seq_len 1024 --recent_win 32 \
    --bsz ${bsz} --input_len 1024 --output_len 1024 --test_num 2

  CUDA_VISIBLE_DEVICES=6,7 python perf_analysis_tk.py --compression_method MyAlg --redo_pe \
    --sink_size 0 --former_size 224 --recent_size 32 --sim_thrd 0.6 --max_seq_len 1024 --recent_win 32 \
    --bsz ${bsz} --input_len 1024 --output_len 4096 --test_num 2

  ############

  CUDA_VISIBLE_DEVICES=6,7 python perf_analysis_tk.py --compression_method MyAlg --redo_pe \
    --sink_size 0 --former_size 224 --recent_size 32 --sim_thrd 0.6 --max_seq_len 1024 --recent_win 32 \
    --bsz ${bsz} --input_len 128 --output_len 128 --test_num 2

  CUDA_VISIBLE_DEVICES=6,7 python perf_analysis_tk.py --compression_method MyAlg --redo_pe \
    --sink_size 0 --former_size 224 --recent_size 32 --sim_thrd 0.6 --max_seq_len 1024 --recent_win 32 \
    --bsz ${bsz} --input_len 128 --output_len 1024 --test_num 2

  CUDA_VISIBLE_DEVICES=6,7 python perf_analysis_tk.py --compression_method MyAlg --redo_pe \
    --sink_size 0 --former_size 224 --recent_size 32 --sim_thrd 0.6 --max_seq_len 1024 --recent_win 32 \
    --bsz ${bsz} --input_len 128 --output_len 4096 --test_num 2

done