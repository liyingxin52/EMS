#!/bin/bash

module purge
module load anaconda/2021.11 compilers/cuda/12.1  compilers/cuda/12.1 nccl/2.19.1-1_cuda12.1 cudnn/8.9.5.29_cuda12.x

source activate streaming

export PYTHONUNBUFFERED=1
export HF_ENDPOINT=https://hf-mirror.com
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

CUDA_VISIBLE_DEVICES=0



model_name_or_path='Mistral-7B-Instruct-v0.2'

k_merge_sel=3
v_merge_sel=3
class_sel=6
protect_size=100

total_size=256  # 256, 512, 1024
#max_seq_len=896
#max_seq_len=1024
max_seq_len=1280

#total_size=512  # 256, 512, 1024
#max_seq_len=2048

#total_size=1024  # 256, 512, 1024
#max_seq_len=4096

recent_size=32
recent_win=$recent_size
former_size=$(( total_size - recent_size ))

# dataset_subset 0
for thrd in 0.8 # 0.7 0.75 0.65 0.8 0.6 0.55
do
  dataset_subset=0
  python -u run_longbench_pred.py --compression_method MyAlg \
    --model_name_or_path ${model_name_or_path}  --model_type mistral \
    --sink_size 0 --former_size ${former_size} --recent_size ${recent_size} --max_seq_len ${max_seq_len} \
    --sim_thrd $thrd --k_merge_sel $k_merge_sel --v_merge_sel $v_merge_sel --class_sel $class_sel \
    --recent_win $recent_win --protect_size $protect_size --dataset_subset ${dataset_subset}
  echo "MyAlg${total_size}-${max_seq_len}, ${k_merge_sel}${v_merge_sel}${class_sel}, thrd${thrd}, no redo_pe, dataset_subset${dataset_subset}" \
    >>  ./scripts/longbench_mistral/lb_eval_log_myalg.txt
  python run_longbench_eval.py --compression_method MyAlg --model_name_or_path ${model_name_or_path} \
    --sink_size 0 --former_size ${former_size} --recent_size ${recent_size} --max_seq_len ${max_seq_len} \
    --sim_thrd $thrd --k_merge_sel $k_merge_sel --v_merge_sel $v_merge_sel --class_sel $class_sel \
    --recent_win $recent_win --protect_size $protect_size \
    >>  ./scripts/longbench_mistral/lb_eval_log_myalg.txt

  dataset_subset=123
  python -u run_longbench_pred.py --compression_method MyAlg \
    --model_name_or_path ${model_name_or_path}  --model_type mistral \
    --sink_size 0 --former_size ${former_size} --recent_size ${recent_size} --max_seq_len ${max_seq_len} \
    --sim_thrd $thrd --k_merge_sel $k_merge_sel --v_merge_sel $v_merge_sel --class_sel $class_sel \
    --recent_win $recent_win --protect_size $protect_size --dataset_subset ${dataset_subset}
  echo "MyAlg${total_size}-${max_seq_len}, ${k_merge_sel}${v_merge_sel}${class_sel}, thrd${thrd}, no redo_pe, dataset_subset${dataset_subset}" \
    >>  ./scripts/longbench_mistral/lb_eval_log_myalg.txt
  python run_longbench_eval.py --compression_method MyAlg --model_name_or_path ${model_name_or_path} \
    --sink_size 0 --former_size ${former_size} --recent_size ${recent_size} --max_seq_len ${max_seq_len} \
    --sim_thrd $thrd --k_merge_sel $k_merge_sel --v_merge_sel $v_merge_sel --class_sel $class_sel \
    --recent_win $recent_win --protect_size $protect_size \
    >>  ./scripts/longbench_mistral/lb_eval_log_myalg.txt
done

