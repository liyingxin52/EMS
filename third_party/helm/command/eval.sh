TASK=$1  # xsum
ARCH=$2  # llama
METHOD=$3  # h2o
JSONL=${TASK}-${ARCH}-${METHOD}.jsonl # Jsonl file for evaluation
OUTPUT=${TASK}_${ARCH}_${METHOD}_helm_summarize # result-output-direction
# arch in [opt, gptneox, llama]
#pwd
python scripts/offline_eval/import_results.py together ${JSONL} --cache-dir prod_env/cache
#helm-run --conf src/helm/benchmark/presentation/${TASK}/run_specs_${ARCH}.conf --local --max-eval-instances 1000 --num-train-trials=1 --suite ${OUTPUT} -n 1
#helm-summarize --suite ${OUTPUT}

# bash helm/command/eval.sh xsum llama h2o