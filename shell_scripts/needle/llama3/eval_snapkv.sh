# This script is adapted from 
# https://github.com/FranxYao/Long-Context-Data-Engineering.git
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

mkdir -p ./results_needle/logs/
mkdir -p ./results_needle/img/

METHOD='SnapKV'       # ['FULL', 'Sink', 'H2O', 'SnapKV', 'MyAlg']

total_size=256
recent_size=32
former_size=$(( total_size - recent_size ))

TAG=$total_size

s_len=1000 # s_len: context_lengths_min
e_len=8001 # e_len: context_lengths_max # 8001
depth_num=15
step=$(( (e_len - s_len) / depth_num ))

# For Llama
model_provider=LLaMA
model_name="Meta-Llama-3-8B-Instruct" # 'Llama-2-7b-chat-hf', 'Meta-Llama-3-8B-Instruct', 'longchat-7b-v1.5-32k'

#( # 是否需要redo_pe? 暂时No
#CUDA_VISIBLE_DEVICES=0,1 python -u run_needle_in_haystack.py \
#    --sink_size 0 --former_size ${former_size} --recent_size ${recent_size} \
#    --s_len ${s_len} \
#    --e_len ${e_len} \
#    --model_provider ${model_provider} \
#    --model_name ${model_name} \
#    --step ${step} \
#    --method $METHOD \
#    --model_version "${model_name}_${METHOD}_${TAG}"
#) 2>&1  | tee results_needle/logs/${model_name}_${METHOD}_${TAG}.log

python -u ./scripts/needle/visualize.py \
      --method $METHOD --model_name $model_name --tag $TAG \
      | tee -a results_needle/img_logs/needle_${METHOD}.log



# (
# python -u run_needle_in_haystack.py --s_len 400 --e_len 32001\
#     --model_provider Mistral \
#     --model_name YOU_PATH_TO_MISTRAL_2 \
#     --step 400 \
#     --method $METHOD \
#     --max_capacity_prompt $MAX_CAPACITY_PROMPT \
#     --model_version Mistral2_${METHOD}_${MAX_CAPACITY_PROMPT}_${TAG}
# ) 2>&1  | tee logs/Mistral2_${METHOD}_${MAX_CAPACITY_PROMPT}_${TAG}.log