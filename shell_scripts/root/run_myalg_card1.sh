#!/bin/bash

model_name_or_path='Llama-2-7b-chat-hf'

k_merge_sel=3
v_merge_sel=3
class_sel=6
protect_size=100

total_size=256  # 256, 512, 1024
recent_size=32
recent_win=$recent_size
former_size=$(( total_size - recent_size ))

#max_seq_len=896  # [for total_size 256]    768, (896 √,) 1024, 1280
#for thrd in 0.6 0.65 0.7 0.75 0.8
#do
#  dataset_subset=2
#  CUDA_VISIBLE_DEVICES=2,3 python -u run_longbench_pred_ori.py --compression_method MyAlg --redo_pe --model_name_or_path ${model_name_or_path} \
#    --sink_size 0 --former_size ${former_size} --recent_size ${recent_size} --max_seq_len ${max_seq_len} \
#    --sim_thrd $thrd --k_merge_sel $k_merge_sel --v_merge_sel $v_merge_sel --class_sel $class_sel \
#    --recent_win $recent_win --protect_size $protect_size --dataset_subset ${dataset_subset}
#  echo "MyAlg${total_size}-${max_seq_len}, ${k_merge_sel}${v_merge_sel}${class_sel}, thrd${thrd}, dataset_subset${dataset_subset}, redo_pe" \
#    >>  ./scripts/longbench/lb_eval_log_myalg.txt
#  python run_longbench_eval.py --compression_method MyAlg --model_name_or_path ${model_name_or_path} \
#    --sink_size 0 --former_size ${former_size} --recent_size ${recent_size} --max_seq_len ${max_seq_len} \
#    --sim_thrd $thrd --k_merge_sel $k_merge_sel --v_merge_sel $v_merge_sel --class_sel $class_sel \
#    --recent_win $recent_win --protect_size $protect_size \
#    >>  ./scripts/longbench/lb_eval_log_myalg.txt
#done

max_seq_len=1024  # [for total_size 256]    768, (896 √,) 1024, 1280
for thrd in 0.6 0.65 0.7 0.75 0.8
do
  dataset_subset=2
  CUDA_VISIBLE_DEVICES=2,3 python -u run_longbench_pred_ori.py --compression_method MyAlg --redo_pe --model_name_or_path ${model_name_or_path} \
    --sink_size 0 --former_size ${former_size} --recent_size ${recent_size} --max_seq_len ${max_seq_len} \
    --sim_thrd $thrd --k_merge_sel $k_merge_sel --v_merge_sel $v_merge_sel --class_sel $class_sel \
    --recent_win $recent_win --protect_size $protect_size --dataset_subset ${dataset_subset}
  echo "MyAlg${total_size}-${max_seq_len}, ${k_merge_sel}${v_merge_sel}${class_sel}, thrd${thrd}, dataset_subset${dataset_subset}, redo_pe" \
    >>  ./scripts/longbench/lb_eval_log_myalg.txt
  python run_longbench_eval.py --compression_method MyAlg --model_name_or_path ${model_name_or_path} \
    --sink_size 0 --former_size ${former_size} --recent_size ${recent_size} --max_seq_len ${max_seq_len} \
    --sim_thrd $thrd --k_merge_sel $k_merge_sel --v_merge_sel $v_merge_sel --class_sel $class_sel \
    --recent_win $recent_win --protect_size $protect_size \
    >>  ./scripts/longbench/lb_eval_log_myalg.txt
done
