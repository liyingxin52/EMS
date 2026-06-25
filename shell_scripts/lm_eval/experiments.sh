## OPT-30B
bash scripts/lm_eval/full_cache.sh openbookqa facebook/opt-30b opt
bash scripts/lm_eval/h2o.sh openbookqa facebook/opt-30b opt
bash scripts/lm_eval/local.sh openbookqa facebook/opt-30b opt

bash scripts/lm_eval/full_cache.sh copa facebook/opt-30b opt
bash scripts/lm_eval/h2o.sh copa facebook/opt-30b opt
bash scripts/lm_eval/local.sh copa facebook/opt-30b opt

## LLaMA-7B
# huggyllama/llama-7b
bash scripts/lm_eval/full_cache.sh openbookqa /mnt/mnt1/lyx/workspace/llama/llama-2-7b-hf llama
bash scripts/lm_eval/h2o.sh openbookqa /mnt/mnt1/lyx/workspace/llama/llama-2-7b-hf llama
bash scripts/lm_eval/local.sh openbookqa /mnt/mnt1/lyx/workspace/llama/llama-2-7b-hf llama

bash scripts/lm_eval/full_cache.sh copa /mnt/mnt1/lyx/workspace/llama/llama-2-7b-hf llama
bash scripts/lm_eval/h2o.sh copa /mnt/mnt1/lyx/workspace/llama/llama-2-7b-hf llama
bash scripts/lm_eval/local.sh copa /mnt/mnt1/lyx/workspace/llama/llama-2-7b-hf llama

# piqa


## GPT-Neox-20b
bash scripts/lm_eval/full_cache.sh openbookqa EleutherAI/gpt-neox-20b gpt_neox
bash scripts/lm_eval/h2o.sh openbookqa EleutherAI/gpt-neox-20b gpt_neox
bash scripts/lm_eval/local.sh openbookqa EleutherAI/gpt-neox-20b gpt_neox

bash scripts/lm_eval/full_cache.sh copa EleutherAI/gpt-neox-20b gpt_neox
bash scripts/lm_eval/h2o.sh copa EleutherAI/gpt-neox-20b gpt_neox
bash scripts/lm_eval/local.sh copa EleutherAI/gpt-neox-20b gpt_neox

