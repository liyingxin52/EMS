# parameters
method=$1 # streaming, h2o, myalg, full
task=$2   # copa, openbookqa, winogrande, ...
shots=$3  # 0, 1, 5
cuda=$4

#model=/home/mingzi/workspace/llama/llama-2-7b-hf
model_arch=llama

# Inference, and generate output json file
CUDA_VISIBLE_DEVICES=${cuda} python -u run_lm_eval_harness.py --method ${method} --input-path ${task}-${shots}.jsonl --output-path ${task}-${shots}-${model_arch}-${method}.jsonl --enable_small_cache --expand_ratio 8 # --model-name ${model} --model-type ${model_arch}

# Evaluate results
CUDA_VISIBLE_DEVICES=${cuda} python -u evaluate_task_result.py --method ${method} --result-file ${task}-${shots}-${model_arch}-${method}.jsonl --task-name ${task} --num-fewshot ${shots} # --model-type ${model_arch}