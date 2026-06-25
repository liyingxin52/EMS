#!/bin/bash

module purge
module load anaconda/2021.11 compilers/gcc/11.3.0 compilers/cuda/11.8 nccl/2.11.4-1_cuda11.8 cudnn/8.8.1.3_cuda12.x

source activate llama

export PYTHONUNBUFFERED=1
export HF_ENDPOINT=https://hf-mirror.com

CUDA_VISIBLE_DEVICES=0,1


#model_name_or_path='longchat-7b-v1.5-32k'
model_name_or_path='Meta-Llama-3-8B-Instruct'

### FULL
#python -u run_longbench_pred.py --compression_method FULL --model_name_or_path ${model_name_or_path}
#echo "FULL - ${model_name}" \
#  >>  ./scripts/longbench/lb_eval_log_rsrw_longchat.txt
#python run_longbench_eval.py --compression_method FULL --model_name_or_path ${model_name_or_path} \
#  >>  ./scripts/longbench/lb_eval_log_rsrw_longchat.txt

### Sink
cache_size=256
sink_size=4
former_size=0
recent_size=$(( cache_size - sink_size ))
python -u run_longbench_pred.py --compression_method Sink --redo_pe --model_name_or_path ${model_name_or_path} \
  --sink_size ${sink_size} --former_size ${former_size} --recent_size ${recent_size}
#echo "Sink - ${model_name}" \
#  >>  ./scripts/longbench/lb_eval_log_rsrw_longchat.txt
#python run_longbench_eval.py --compression_method Sink --redo_pe --model_name_or_path ${model_name_or_path} \
#  --sink_size ${sink_size} --former_size ${former_size} --recent_size ${recent_size} \
#  >>  ./scripts/longbench/lb_eval_log_rsrw_longchat.txt

#### H2O
#cache_size=256
#sink_size=0
#former_size=128
#recent_size=128
#python -u run_longbench_pred.py --compression_method H2O --redo_pe --model_name_or_path ${model_name_or_path} \
#  --sink_size ${sink_size} --former_size ${former_size} --recent_size ${recent_size}
#echo "H2O - ${model_name}" \
#  >>  ./scripts/longbench/lb_eval_log_rsrw_longchat.txt
#python run_longbench_eval.py --compression_method H2O --redo_pe --model_name_or_path ${model_name_or_path} \
#  --sink_size ${sink_size} --former_size ${former_size} --recent_size ${recent_size} \
#  >>  ./scripts/longbench/lb_eval_log_rsrw_longchat.txt
#
#### MyAlg
#k_merge_sel=3
#v_merge_sel=3
#class_sel=6
#protect_size=100
#former_size=224
#recent_size=32
#recent_win=$recent_size
#max_seq_len=896 # 3:640, 5:896, 7:1152, 10:1536, Inf:10000
#thrd=0.7
#python -u run_longbench_pred.py --compression_method MyAlg --redo_pe \
#  --sink_size 0 --former_size ${former_size} --recent_size ${recent_size} --max_seq_len ${max_seq_len} \
#  --sim_thrd $thrd --k_merge_sel $k_merge_sel --v_merge_sel $v_merge_sel --class_sel $class_sel \
#  --recent_win $recent_win --protect_size $protect_size \
#   --model_name_or_path ${model_name_or_path}
#echo "MyAlg256-${max_seq_len}, ${k_merge_sel}${v_merge_sel}${class_sel}, thrd${thrd}, protect_size${protect_size}, rw${recent_win} global prune" \
#  >>  ./scripts/longbench/lb_eval_log_rsrw_longchat.txt
#python run_longbench_eval.py --compression_method MyAlg \
#  --sink_size 0 --former_size ${former_size} --recent_size ${recent_size} --max_seq_len ${max_seq_len} \
#  --sim_thrd $thrd --k_merge_sel $k_merge_sel --v_merge_sel $v_merge_sel --class_sel $class_sel \
#  --recent_win $recent_win --protect_size $protect_size \
#  >>  ./scripts/longbench/lb_eval_log_rsrw_longchat.txt \
#   --model_name_or_path ${model_name_or_path}


# sbatch -N 1 --gres=gpu:1 -p vip_gpu_ailab -A ai4multi ./test_run0.sh
# tail -f slurm-$jobid.out