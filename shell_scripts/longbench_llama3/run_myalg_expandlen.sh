#!/bin/bash

module purge
module load anaconda/2021.11 compilers/cuda/12.1  compilers/cuda/12.1 nccl/2.19.1-1_cuda12.1 cudnn/8.9.5.29_cuda12.x

source activate streaming

export PYTHONUNBUFFERED=1
export HF_ENDPOINT=https://hf-mirror.com

CUDA_VISIBLE_DEVICES=0



model_name_or_path='Meta-Llama-3-8B-Instruct'

k_merge_sel=3
v_merge_sel=3
class_sel=6
protect_size=100

total_size=256  # 256, 512, 1024
recent_size=32
recent_win=$recent_size
former_size=$(( total_size - recent_size ))

thrd=2

for times in 100; do # 1 2 | 3 4 | 5 ok | 6 7 | 8 100
  max_seq_len=$(( times * total_size)) # [for total_size 1024]   2048 √, 3072, 4096

  dataset_subset=0
  python -u run_longbench_pred.py --compression_method MyAlg --redo_pe --model_name_or_path ${model_name_or_path} \
    --sink_size 0 --former_size ${former_size} --recent_size ${recent_size} --max_seq_len ${max_seq_len} \
    --sim_thrd $thrd --k_merge_sel $k_merge_sel --v_merge_sel $v_merge_sel --class_sel $class_sel \
    --recent_win $recent_win --protect_size $protect_size --dataset_subset ${dataset_subset}
  echo "MyAlg${total_size}-${max_seq_len}, thrd${thrd}, protect_size${protect_size}, dataset_subset${dataset_subset}" \
    >>  ./scripts/longbench_llama3/lb_eval_log_myalg.txt
  python run_longbench_eval.py --compression_method MyAlg --model_name_or_path ${model_name_or_path} \
    --sink_size 0 --former_size ${former_size} --recent_size ${recent_size} --max_seq_len ${max_seq_len} \
    --sim_thrd $thrd --k_merge_sel $k_merge_sel --v_merge_sel $v_merge_sel --class_sel $class_sel \
    --recent_win $recent_win --protect_size $protect_size \
    >>  ./scripts/longbench_llama3/lb_eval_log_myalg.txt

  dataset_subset=123
  python -u run_longbench_pred.py --compression_method MyAlg --redo_pe --model_name_or_path ${model_name_or_path} \
    --sink_size 0 --former_size ${former_size} --recent_size ${recent_size} --max_seq_len ${max_seq_len} \
    --sim_thrd $thrd --k_merge_sel $k_merge_sel --v_merge_sel $v_merge_sel --class_sel $class_sel \
    --recent_win $recent_win --protect_size $protect_size --dataset_subset ${dataset_subset}
  echo "MyAlg${total_size}-${max_seq_len}, thrd${thrd}, protect_size${protect_size}, dataset_subset${dataset_subset}" \
    >>  ./scripts/longbench_llama3/lb_eval_log_myalg.txt
  python run_longbench_eval.py --compression_method MyAlg --model_name_or_path ${model_name_or_path} \
    --sink_size 0 --former_size ${former_size} --recent_size ${recent_size} --max_seq_len ${max_seq_len} \
    --sim_thrd $thrd --k_merge_sel $k_merge_sel --v_merge_sel $v_merge_sel --class_sel $class_sel \
    --recent_win $recent_win --protect_size $protect_size \
    >>  ./scripts/longbench_llama3/lb_eval_log_myalg.txt

done
