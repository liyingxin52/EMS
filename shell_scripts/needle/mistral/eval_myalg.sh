# This script is adapted from 
# https://github.com/FranxYao/Long-Context-Data-Engineering.git
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

mkdir -p ./results_needle/img_logs/
mkdir -p ./results_needle/logs/
mkdir -p ./results_needle/img/

METHOD='MyAlg'       # ['FULL', 'Sink', 'H2O', 'SnapKV', 'MyAlg']

########################################## Single Test ##################################################

#total_size=512
#recent_size=32
#former_size=$(( total_size - recent_size ))
#recent_win=$recent_size
#max_seq_len=$(( total_size * 4 ))
#sim_thrd=0.7
#protect_size=100
#
#sim_thrd_str=$(echo "scale=0; $sim_thrd * 100" | bc)
#sim_thrd_str=$(echo "$sim_thrd_str / 1" | bc)
#TAG="${total_size}_${max_seq_len}_${sim_thrd_str}_${protect_size}"
#
#s_len=1000 # s_len: context_lengths_min
#e_len=32001 # e_len: context_lengths_max # 8001
#depth_num=15
#step=$(( (e_len - s_len) / depth_num ))
#
## For Llama
#model_provider=Mistral
#model_name="Mistral-7B-Instruct-v0.2" # 'Llama-2-7b-chat-hf', 'Meta-Llama-3-8B-Instruct', 'longchat-7b-v1.5-32k'
#
#(
#CUDA_VISIBLE_DEVICES=6,7 python -u run_needle_in_haystack.py \
#    --sink_size 0 --former_size ${former_size} --recent_size ${recent_size} --recent_win ${recent_win} \
#    --max_seq_len ${max_seq_len} --sim_thrd ${sim_thrd} \
#    --s_len ${s_len} \
#    --e_len ${e_len} \
#    --model_provider ${model_provider} \
#    --model_name ${model_name} \
#    --step ${step} \
#    --method $METHOD \
#    --model_version "${model_name}_${METHOD}_${TAG}"
#) 2>&1  | tee results_needle/logs/${model_name}_${METHOD}_${TAG}.log


########################################### 256 Test ##################################################

total_size=256
recent_size=32
former_size=$(( total_size - recent_size ))
recent_win=$recent_size
#max_seq_len=$(( total_size * 4 ))
max_seq_len=1024

for sim_thrd in 0.5; do
#for sim_thrd in 0.5 0.55 0.6 0.65 0.7 0.75 0.8 0.85 0.9 0.95 2 0.45 0.4 0.35 0.3 0.25 0.2 0.15 0.1 0.05 0; do
  protect_size=100

  sim_thrd_str=$(echo "scale=0; $sim_thrd * 100" | bc)
  sim_thrd_str=$(echo "$sim_thrd_str / 1" | bc)
  TAG="${total_size}_${max_seq_len}_${sim_thrd_str}_${protect_size}"

  s_len=1000 # s_len: context_lengths_min
  e_len=32001 # e_len: context_lengths_max # 8001
  depth_num=15
  step=$(( (e_len - s_len) / depth_num ))

  # For Llama
  model_provider=Mistral
  model_name="Mistral-7B-Instruct-v0.2" # 'Llama-2-7b-chat-hf', 'Meta-Llama-3-8B-Instruct', 'longchat-7b-v1.5-32k'

  if [ -d "./results_needle/contexts/${model_name}_${METHOD}_${TAG}" ]; then
    rm -r ./results_needle/contexts/${model_name}_${METHOD}_${TAG}
  fi
  if [ -d "./results_needle/results/${model_name}_${METHOD}_${TAG}" ]; then
    rm -r ./results_needle/results/${model_name}_${METHOD}_${TAG}
  fi

  (
  CUDA_VISIBLE_DEVICES=2,3 python -u run_needle_in_haystack.py \
      --sink_size 0 --former_size ${former_size} --recent_size ${recent_size} --recent_win ${recent_win} \
      --max_seq_len ${max_seq_len} --sim_thrd ${sim_thrd} \
      --s_len ${s_len} \
      --e_len ${e_len} \
      --model_provider ${model_provider} \
      --model_name ${model_name} \
      --step ${step} \
      --method $METHOD \
      --model_version "${model_name}_${METHOD}_${TAG}"
  ) 2>&1  | tee results_needle/logs/${model_name}_${METHOD}_${TAG}.log

  python -u ./scripts/needle/visualize.py \
      --method $METHOD --model_name $model_name --tag $TAG \
      | tee -a results_needle/img_logs/needle_${METHOD}.log

done


########################################## 512 Test ##################################################

#total_size=512
#recent_size=32
#former_size=$(( total_size - recent_size ))
#recent_win=$recent_size
#max_seq_len=$(( total_size * 4 ))
#
#for sim_thrd in 0.5 0.55 0.6 0.65 0.7 0.75 0.8 0.85 0.9 0.95 2 0.45 0.4 0.35 0.3 0.25 0.2 0.15 0.1 0.05 0; do
#  protect_size=100
#
#  sim_thrd_str=$(echo "scale=0; $sim_thrd * 100" | bc)
#  sim_thrd_str=$(echo "$sim_thrd_str / 1" | bc)
#  TAG="${total_size}_${max_seq_len}_${sim_thrd_str}_${protect_size}"
#
#  s_len=1000 # s_len: context_lengths_min
#  e_len=32001 # e_len: context_lengths_max # 8001
#  depth_num=15
#  step=$(( (e_len - s_len) / depth_num ))
#
#  # For Llama
#  model_provider=Mistral
#  model_name="Mistral-7B-Instruct-v0.2" # 'Llama-2-7b-chat-hf', 'Meta-Llama-3-8B-Instruct', 'longchat-7b-v1.5-32k'
#
#  if [ -d "./results_needle/contexts/${model_name}_${METHOD}_${TAG}" ]; then
#    rm -r ./results_needle/contexts/${model_name}_${METHOD}_${TAG}
#  fi
#  if [ -d "./results_needle/results/${model_name}_${METHOD}_${TAG}" ]; then
#    rm -r ./results_needle/results/${model_name}_${METHOD}_${TAG}
#  fi
#
#  (
#  CUDA_VISIBLE_DEVICES=2,3 python -u run_needle_in_haystack.py \
#      --sink_size 0 --former_size ${former_size} --recent_size ${recent_size} --recent_win ${recent_win} \
#      --max_seq_len ${max_seq_len} --sim_thrd ${sim_thrd} \
#      --s_len ${s_len} \
#      --e_len ${e_len} \
#      --model_provider ${model_provider} \
#      --model_name ${model_name} \
#      --step ${step} \
#      --method $METHOD \
#      --model_version "${model_name}_${METHOD}_${TAG}"
#  ) 2>&1  | tee results_needle/logs/${model_name}_${METHOD}_${TAG}.log
#
#  python -u ./scripts/needle/visualize.py \
#      --method $METHOD --model_name $model_name --tag $TAG \
#      | tee -a results_needle/img_logs/needle_${METHOD}.log
#
#done

