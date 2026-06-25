# ## Obtain inference data
task=$1
shots=$4 # modified here
output_dir=$5 # modified here
mkdir -p ${output_dir}
python -u generate_task_data.py --output-file ${output_dir}/${task}-${shots}.jsonl --task-name ${task} --num-fewshot ${shots}

## Inference, and generate output json file
model=$2
model_arch=$3
CUDA_VISIBLE_DEVICES=${cuda} python -u run_lm_eval_harness.py --input-path ${output_dir}/${task}-${shots}.jsonl --output-path ${output_dir}/${task}-${shots}-${model_arch}-h2o.jsonl --model-name ${model} --model-type ${model_arch} --heavy_ratio 0.1 --recent_ratio 0.1 --enable_small_cache

## Evaluate results
python -u evaluate_task_result.py --result-file ${output_dir}/${task}-${shots}-${model_arch}-h2o.jsonl --task-name ${task} --num-fewshot ${shots} --model-type ${model_arch}