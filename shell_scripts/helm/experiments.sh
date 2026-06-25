bash scripts/helm/full_cache.sh xsum facebook/opt-30b opt
bash scripts/helm/h2o.sh xsum facebook/opt-30b opt
bash scripts/helm/local.sh xsum facebook/opt-30b opt

# huggyllama/llama-7b
bash scripts/helm/full_cache.sh xsum /mnt/mnt1/lyx/workspace/llama/llama-2-7b-hf llama
bash scripts/helm/h2o.sh xsum /mnt/mnt1/lyx/workspace/llama/llama-2-7b-hf llama
bash scripts/helm/local.sh xsum /mnt/mnt1/lyx/workspace/llama/llama-2-7b-hf llama

bash scripts/helm/full_cache.sh xsum EleutherAI/gpt-neox-20b gpt_neox llama
bash scripts/helm/h2o.sh xsum EleutherAI/gpt-neox-20b gpt_neox llama
bash scripts/helm/local.sh xsum EleutherAI/gpt-neox-20b gpt_neox llama





