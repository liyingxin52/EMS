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
protect_size=100 # this means auto protect, protect those > avg


former_size=224
recent_size=32
recent_win=$recent_size

###############
#max_seq_len=1024 # 3:640, 5:896, 7:1152, 10:1536, Inf:10000
#
#for thrd in 0.7 0.8 0.9
#do
#  python -u run_longbench_pred.py --compression_method MyAlg --redo_pe \
#    --sink_size 0 --former_size ${former_size} --recent_size ${recent_size} --max_seq_len ${max_seq_len} \
#    --sim_thrd $thrd --k_merge_sel $k_merge_sel --v_merge_sel $v_merge_sel --class_sel $class_sel \
#    --recent_win $recent_win --protect_size $protect_size
#  echo "MyAlg256-${max_seq_len}-mean, ${k_merge_sel}${v_merge_sel}${class_sel}, thrd${thrd}, protect_size${protect_size}, rw${recent_win} global prune" \
#    >>  ./scripts/longbench/lb_eval_log_rsrw.txt
#  python run_longbench_eval.py --compression_method MyAlg \
#    --sink_size 0 --former_size ${former_size} --recent_size ${recent_size} --max_seq_len ${max_seq_len} \
#    --sim_thrd $thrd --k_merge_sel $k_merge_sel --v_merge_sel $v_merge_sel --class_sel $class_sel \
#    --recent_win $recent_win --protect_size $protect_size \
#    >>  ./scripts/longbench/lb_eval_log_rsrw.txt
#done


###############
#max_seq_len=1024 # 3:640, 5:896, 7:1152, 10:1536, Inf:10000
#
#for thrd in 0.7 0.8 0.9
#do
#  python -u run_longbench_pred.py --compression_method MyAlg --redo_pe \
#    --sink_size 0 --former_size ${former_size} --recent_size ${recent_size} --max_seq_len ${max_seq_len} \
#    --sim_thrd $thrd --k_merge_sel $k_merge_sel --v_merge_sel $v_merge_sel --class_sel $class_sel \
#    --recent_win $recent_win --protect_size $protect_size --pooling max
#  echo "MyAlg256-${max_seq_len}-max, ${k_merge_sel}${v_merge_sel}${class_sel}, thrd${thrd}, protect_size${protect_size}, rw${recent_win} global prune" \
#    >>  ./scripts/longbench/lb_eval_log_rsrw.txt
#  python run_longbench_eval.py --compression_method MyAlg \
#    --sink_size 0 --former_size ${former_size} --recent_size ${recent_size} --max_seq_len ${max_seq_len} \
#    --sim_thrd $thrd --k_merge_sel $k_merge_sel --v_merge_sel $v_merge_sel --class_sel $class_sel \
#    --recent_win $recent_win --protect_size $protect_size --pooling max \
#    >>  ./scripts/longbench/lb_eval_log_rsrw.txt
#done


################
#max_seq_len=768 # 3:640, 5:896, 7:1152, 10:1536, Inf:10000
#
#for thrd in 0.7 0.8 0.9
#do
#  python -u run_longbench_pred.py --compression_method MyAlg --redo_pe \
#    --sink_size 0 --former_size ${former_size} --recent_size ${recent_size} --max_seq_len ${max_seq_len} \
#    --sim_thrd $thrd --k_merge_sel $k_merge_sel --v_merge_sel $v_merge_sel --class_sel $class_sel \
#    --recent_win $recent_win --protect_size $protect_size --pooling max
#  echo "MyAlg256-${max_seq_len}-max, ${k_merge_sel}${v_merge_sel}${class_sel}, thrd${thrd}, protect_size${protect_size}, rw${recent_win} global prune" \
#    >>  ./scripts/longbench/lb_eval_log_rsrw.txt
#  python run_longbench_eval.py --compression_method MyAlg \
#    --sink_size 0 --former_size ${former_size} --recent_size ${recent_size} --max_seq_len ${max_seq_len} \
#    --sim_thrd $thrd --k_merge_sel $k_merge_sel --v_merge_sel $v_merge_sel --class_sel $class_sel \
#    --recent_win $recent_win --protect_size $protect_size --pooling max \
#    >>  ./scripts/longbench/lb_eval_log_rsrw.txt
#done


# 补测896
# rs32, 0.5 0.7
#       0.6 0.8
# rs16, 0.6 0.8
#       0.5 0.7
former_size=240
recent_size=16
recent_win=$recent_size

max_seq_len=896 # 3:640, 5:896, 7:1152, 10:1536, Inf:10000
for thrd in 0.5 0.7
do
  python -u run_longbench_pred.py --compression_method MyAlg --redo_pe \
    --sink_size 0 --former_size ${former_size} --recent_size ${recent_size} --max_seq_len ${max_seq_len} \
    --sim_thrd $thrd --k_merge_sel $k_merge_sel --v_merge_sel $v_merge_sel --class_sel $class_sel \
    --recent_win $recent_win --protect_size $protect_size
  echo "MyAlg256-${max_seq_len}-mean, ${k_merge_sel}${v_merge_sel}${class_sel}, thrd${thrd}, protect_size${protect_size}, rw${recent_win} global prune" \
    >>  ./scripts/longbench/lb_eval_log_rsrw.txt
  python run_longbench_eval.py --compression_method MyAlg \
    --sink_size 0 --former_size ${former_size} --recent_size ${recent_size} --max_seq_len ${max_seq_len} \
    --sim_thrd $thrd --k_merge_sel $k_merge_sel --v_merge_sel $v_merge_sel --class_sel $class_sel \
    --recent_win $recent_win --protect_size $protect_size \
    >>  ./scripts/longbench/lb_eval_log_rsrw.txt
done


# sbatch -N 1 --gres=gpu:1 -p vip_gpu_ailab -A ai4multi ./test_run0.sh
# tail -f slurm-$jobid.out