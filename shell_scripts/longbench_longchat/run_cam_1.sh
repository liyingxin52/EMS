#!/bin/bash

module purge
module load anaconda/2021.11 compilers/cuda/12.1  compilers/cuda/12.1 nccl/2.19.1-1_cuda12.1 cudnn/8.9.5.29_cuda12.x

source activate streaming

export PYTHONUNBUFFERED=1
export HF_ENDPOINT=https://hf-mirror.com
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

CUDA_VISIBLE_DEVICES=0


model_name_or_path='longchat-7b-v1.5-32k'

total_size=256 # 256 512
sink_size=4
recent_size=$((total_size - sink_size))


#dataset_subset=0
#python -u run_longbench_pred.py --compression_method CAM --redo_pe --sink_size 4 --former_size 0 --recent_size ${recent_size} --dataset_subset ${dataset_subset}  --model_name_or_path ${model_name_or_path}
#echo "CAM, ${total_size}"  >>  ./scripts/longbench_longchat/lb_eval_log.txt
#python run_longbench_eval.py --compression_method CAM --sink_size 4 --former_size 0 --recent_size ${recent_size} --model_name_or_path ${model_name_or_path} \
#  >>  ./scripts/longbench_longchat/lb_eval_log.txt

#dataset_subset=123
#python -u run_longbench_pred.py --compression_method CAM --redo_pe --sink_size 4 --former_size 0 --recent_size ${recent_size} --dataset_subset ${dataset_subset}  --model_name_or_path ${model_name_or_path}
echo "CAM, ${total_size}"  >>  ./scripts/longbench_longchat/lb_eval_log.txt
python run_longbench_eval.py --compression_method CAM --sink_size 4 --former_size 0 --recent_size ${recent_size} --model_name_or_path ${model_name_or_path} \
  >>  ./scripts/longbench_longchat/lb_eval_log.txt

# sbatch -N 1 --gres=gpu:1 -p vip_gpu_ailab -A ai4multi ./test_run0.sh
# tail -f slurm-$jobid.out