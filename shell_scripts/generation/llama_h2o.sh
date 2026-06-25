CUDA_VISIBLE_DEVICES=4,5,6 python -u run_text_generation.py \
    --model_arch llama \
    --model_name /mnt/mnt1/lyx/workspace/llama/llama-2-7b-hf \
    --recent_ratio 0.1 --heavy_ratio 0.1 \
    --fp16