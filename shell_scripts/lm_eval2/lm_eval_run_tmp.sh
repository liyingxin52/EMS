
# 批量测试在此for循环

#method=h2o # streaming, h2o, myalg, full
#task=copa   # arc_challenge arc_easy copa gsm8k hellaswag mathqa openbookqa piqa rte winogrande ...(lm-eval 0.3.0 没有 )
#shots=0  # 0, 1, 5
#model=/home/mingzi/workspace/llama/llama-2-7b-hf
#model_arch=llama

# Obtain inference data
#python -u generate_task_data.py --output-file ${task}-${shots}.jsonl --task-name ${task} --num-fewshot ${shots}

# Inference and evaluate (单个测试)
#bash scripts/lm_eval2/infer_eval.sh ${method} ${task} ${shots}

## Inference (多个测试)
method=$1 #h2o
cuda=$2
for shots in 0 # 1 5
do
  for task in copa rte openbookqa winogrande piqa mathqa
  do
    date
    echo "method: ${method}, task: ${task}, shots: ${shots}"
    bash scripts/lm_eval2/infer_eval_tmp.sh ${method} ${task} ${shots} ${cuda}
  done
done

# arc_challenge arc_easy copa hellaswag mathqa openbookqa piqa rte winogrande
# gsm8k mmlu 有问题
# mathqa, hellaswag 可以通过修改datasets版本为2.14.6解决