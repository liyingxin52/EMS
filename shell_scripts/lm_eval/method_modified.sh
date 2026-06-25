# ## Obtain inference data
task=$1
shots=$4 # modified here
output_dir=$5 # modified here
method=$6 # modified here

## generate task_data
#mkdir -p ${output_dir}
#python -u generate_task_data.py --output-file ${output_dir}/${task}-${shots}.jsonl --task-name ${task} --num-fewshot ${shots}

## Inference, and generate output json file
model=$2
model_arch=$3
mkdir -p ${output_dir}/${method}_results
if [ ${method} = "h2o" ]; then
  python -u run_lm_eval_harness.py --input-path ${output_dir}/${task}-${shots}.jsonl --output-path ${output_dir}/${method}_results/${task}-${shots}-${model_arch}.jsonl --model-name ${model} --model-type ${model_arch} --heavy_ratio 0.1 --recent_ratio 0.1 --enable_small_cache
elif [ ${method} = "local" ]; then
  python -u run_lm_eval_harness.py --input-path ${output_dir}/${task}-${shots}.jsonl --output-path ${output_dir}/${method}_results/${task}-${shots}-${model_arch}.jsonl --model-name ${model} --model-type ${model_arch} --heavy_ratio 0 --recent_ratio 0.2 --enable_small_cache
elif [ ${method} = "full" ]; then
  python -u run_lm_eval_harness.py --input-path ${output_dir}/${task}-${shots}.jsonl --output-path ${output_dir}/${method}_results/${task}-${shots}-${model_arch}.jsonl --model-name ${model} --model-type ${model_arch}
elif [ ${method} = "MyAlg" ]; then
  python -u run_lm_eval_harness.py --input-path ${output_dir}/${task}-${shots}.jsonl --output-path ${output_dir}/${method}_results/${task}-${shots}-${model_arch}.jsonl --model-name ${model} --model-type ${model_arch} --heavy_ratio 0.3 --recent_ratio 0.3 --enable_small_cache --method MyAlg
else
  echo 'No match for method!'
  exit
fi

## Evaluate results
python -u evaluate_task_result.py --result-file ${output_dir}/${method}_results/${task}-${shots}-${model_arch}.jsonl --task-name ${task} --num-fewshot ${shots} --model-type ${model_arch}