for i in {0..31}
do
    echo "=================================="
    echo "CUDA_VISIBLE_DEVICES=7,8 python run_ppl_eval.py --compression_method H2O --former_size 41 --recent_size 41 --num_eval_tokens 4096 --dataset_name wikitext --assign_idx ${i}"
    CUDA_VISIBLE_DEVICES=7,8 python run_ppl_eval.py --compression_method H2O --former_size 41 --recent_size 41 --num_eval_tokens 4096 --dataset_name wikitext --assign_idx ${i}
done