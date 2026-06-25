# 2%
CUDA_VISIBLE_DEVICES=1,2  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 0 --former_size 41 --recent_size 41 --num_eval_tokens 4096 --dataset_name wikitext --redo_pe # ratio Inf
CUDA_VISIBLE_DEVICES=1,2  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 0 --former_size 41 --recent_size 41 --num_eval_tokens 4096 --dataset_name wikitext --redo_pe --max_seq_len 82 # ratio 0
CUDA_VISIBLE_DEVICES=1,2  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 0 --former_size 41 --recent_size 41 --num_eval_tokens 4096 --dataset_name wikitext --redo_pe --max_seq_len 205 # ratio 3
CUDA_VISIBLE_DEVICES=1,2  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 0 --former_size 41 --recent_size 41 --num_eval_tokens 4096 --dataset_name wikitext --redo_pe --max_seq_len 287 # ratio 5
CUDA_VISIBLE_DEVICES=1,2  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 0 --former_size 41 --recent_size 41 --num_eval_tokens 4096 --dataset_name wikitext --redo_pe --max_seq_len 492 # ratio 10

CUDA_VISIBLE_DEVICES=1,2  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 0 --former_size 41 --recent_size 41 --num_eval_tokens 4096 --dataset_name c4 --redo_pe # ratio Inf
CUDA_VISIBLE_DEVICES=1,2  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 0 --former_size 41 --recent_size 41 --num_eval_tokens 4096 --dataset_name c4 --redo_pe --max_seq_len 82 # ratio 0
CUDA_VISIBLE_DEVICES=1,2  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 0 --former_size 41 --recent_size 41 --num_eval_tokens 4096 --dataset_name c4 --redo_pe --max_seq_len 205 # ratio 3
CUDA_VISIBLE_DEVICES=1,2  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 0 --former_size 41 --recent_size 41 --num_eval_tokens 4096 --dataset_name c4 --redo_pe --max_seq_len 287 # ratio 5
CUDA_VISIBLE_DEVICES=1,2  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 0 --former_size 41 --recent_size 41 --num_eval_tokens 4096 --dataset_name c4 --redo_pe --max_seq_len 492 # ratio 10

# 5%
CUDA_VISIBLE_DEVICES=1,2  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 0 --former_size 102 --recent_size 102 --num_eval_tokens 4096 --dataset_name wikitext --redo_pe # ratio Inf
CUDA_VISIBLE_DEVICES=1,2  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 0 --former_size 102 --recent_size 102 --num_eval_tokens 4096 --dataset_name wikitext --redo_pe --max_seq_len 204 # ratio 0
CUDA_VISIBLE_DEVICES=1,2  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 0 --former_size 102 --recent_size 102 --num_eval_tokens 4096 --dataset_name wikitext --redo_pe --max_seq_len 510 # ratio 3
CUDA_VISIBLE_DEVICES=1,2  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 0 --former_size 102 --recent_size 102 --num_eval_tokens 4096 --dataset_name wikitext --redo_pe --max_seq_len 714 # ratio 5
CUDA_VISIBLE_DEVICES=1,2  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 0 --former_size 102 --recent_size 102 --num_eval_tokens 4096 --dataset_name wikitext --redo_pe --max_seq_len 1224 # ratio 10

CUDA_VISIBLE_DEVICES=1,2  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 0 --former_size 102 --recent_size 102 --num_eval_tokens 4096 --dataset_name c4 --redo_pe # ratio Inf
CUDA_VISIBLE_DEVICES=1,2  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 0 --former_size 102 --recent_size 102 --num_eval_tokens 4096 --dataset_name c4 --redo_pe --max_seq_len 204 # ratio 0
CUDA_VISIBLE_DEVICES=1,2  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 0 --former_size 102 --recent_size 102 --num_eval_tokens 4096 --dataset_name c4 --redo_pe --max_seq_len 510 # ratio 3
CUDA_VISIBLE_DEVICES=1,2  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 0 --former_size 102 --recent_size 102 --num_eval_tokens 4096 --dataset_name c4 --redo_pe --max_seq_len 714 # ratio 5
CUDA_VISIBLE_DEVICES=1,2  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 0 --former_size 102 --recent_size 102 --num_eval_tokens 4096 --dataset_name c4 --redo_pe --max_seq_len 1224 # ratio 10

# 10%
CUDA_VISIBLE_DEVICES=1,2  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 0 --former_size 204 --recent_size 204 --num_eval_tokens 4096 --dataset_name wikitext --redo_pe # ratio Inf
CUDA_VISIBLE_DEVICES=1,2  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 0 --former_size 204 --recent_size 204 --num_eval_tokens 4096 --dataset_name wikitext --redo_pe --max_seq_len 408 # ratio 0
CUDA_VISIBLE_DEVICES=1,2  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 0 --former_size 204 --recent_size 204 --num_eval_tokens 4096 --dataset_name wikitext --redo_pe --max_seq_len 1020 # ratio 3
CUDA_VISIBLE_DEVICES=1,2  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 0 --former_size 204 --recent_size 204 --num_eval_tokens 4096 --dataset_name wikitext --redo_pe --max_seq_len 1428 # ratio 5
CUDA_VISIBLE_DEVICES=1,2  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 0 --former_size 204 --recent_size 204 --num_eval_tokens 4096 --dataset_name wikitext --redo_pe --max_seq_len 2448 # ratio 10

CUDA_VISIBLE_DEVICES=1,2  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 0 --former_size 204 --recent_size 204 --num_eval_tokens 4096 --dataset_name c4 --redo_pe # ratio Inf
CUDA_VISIBLE_DEVICES=1,2  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 0 --former_size 204 --recent_size 204 --num_eval_tokens 4096 --dataset_name c4 --redo_pe --max_seq_len 408 # ratio 0
CUDA_VISIBLE_DEVICES=1,2  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 0 --former_size 204 --recent_size 204 --num_eval_tokens 4096 --dataset_name c4 --redo_pe --max_seq_len 1020 # ratio 3
CUDA_VISIBLE_DEVICES=1,2  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 0 --former_size 204 --recent_size 204 --num_eval_tokens 4096 --dataset_name c4 --redo_pe --max_seq_len 1428 # ratio 5
CUDA_VISIBLE_DEVICES=1,2  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 0 --former_size 204 --recent_size 204 --num_eval_tokens 4096 --dataset_name c4 --redo_pe --max_seq_len 2448 # ratio 10
