# tasks={openbookqa, copa, winogrande} # 写个for循环
# shots={0,1,5}
model_arch=llama
model_path=/mnt/mnt1/lyx/workspace/llama/llama-2-7b-hf
output_dir=h2o_test

for task in openbookqa copa winogrande
do
    for shot in 0 1 5
    do
	    echo "=================================="
	    echo ${task} ${shot}
	    bash scripts/lm_eval/h2o_modified.sh ${task} ${model_path} ${model_arch} ${shot} ${output_dir}
	done
done