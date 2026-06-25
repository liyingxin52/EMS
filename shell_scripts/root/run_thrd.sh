dataset=wikitext


# ==================================== H2O =======================================
CUDA_VISIBLE_DEVICES=5,6  python3 run_ppl_eval.py --compression_method H2O --sink_size 0 --former_size 41 --recent_size 41 --sim_thrd ${thrd} --num_eval_tokens 4096 --dataset_name ${dataset} --redo_pe # ratio Inf
CUDA_VISIBLE_DEVICES=5,6  python3 run_ppl_eval.py --compression_method H2O --sink_size 4 --former_size 39 --recent_size 39 --sim_thrd ${thrd} --num_eval_tokens 4096 --dataset_name ${dataset} --redo_pe # ratio Inf

# ==================================== Sink =======================================
CUDA_VISIBLE_DEVICES=5,6  python3 run_ppl_eval.py --compression_method H2O --sink_size 4 --former_size 1 --recent_size 78 --sim_thrd ${thrd} --num_eval_tokens 4096 --dataset_name ${dataset} --redo_pe # ratio Inf


# ==================================== MyAlg =======================================
thrd=1.0
CUDA_VISIBLE_DEVICES=5,6  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 0 --former_size 41 --recent_size 41 --sim_thrd ${thrd} --num_eval_tokens 4096 --dataset_name ${dataset} --redo_pe --max_seq_len 82 # ratio 0
CUDA_VISIBLE_DEVICES=5,6  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 0 --former_size 41 --recent_size 41 --sim_thrd ${thrd} --num_eval_tokens 4096 --dataset_name ${dataset} --redo_pe --max_seq_len 205 # ratio 3
CUDA_VISIBLE_DEVICES=5,6  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 0 --former_size 41 --recent_size 41 --sim_thrd ${thrd} --num_eval_tokens 4096 --dataset_name ${dataset} --redo_pe --max_seq_len 287 # ratio 5
CUDA_VISIBLE_DEVICES=5,6  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 0 --former_size 41 --recent_size 41 --sim_thrd ${thrd} --num_eval_tokens 4096 --dataset_name ${dataset} --redo_pe --max_seq_len 492 # ratio 10
CUDA_VISIBLE_DEVICES=5,6  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 0 --former_size 41 --recent_size 41 --sim_thrd ${thrd} --num_eval_tokens 4096 --dataset_name ${dataset} --redo_pe # ratio Inf

thrd=0.9
CUDA_VISIBLE_DEVICES=5,6  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 0 --former_size 41 --recent_size 41 --sim_thrd ${thrd} --num_eval_tokens 4096 --dataset_name ${dataset} --redo_pe --max_seq_len 82 # ratio 0
CUDA_VISIBLE_DEVICES=5,6  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 0 --former_size 41 --recent_size 41 --sim_thrd ${thrd} --num_eval_tokens 4096 --dataset_name ${dataset} --redo_pe --max_seq_len 205 # ratio 3
CUDA_VISIBLE_DEVICES=5,6  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 0 --former_size 41 --recent_size 41 --sim_thrd ${thrd} --num_eval_tokens 4096 --dataset_name ${dataset} --redo_pe --max_seq_len 287 # ratio 5
CUDA_VISIBLE_DEVICES=5,6  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 0 --former_size 41 --recent_size 41 --sim_thrd ${thrd} --num_eval_tokens 4096 --dataset_name ${dataset} --redo_pe --max_seq_len 492 # ratio 10
CUDA_VISIBLE_DEVICES=5,6  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 0 --former_size 41 --recent_size 41 --sim_thrd ${thrd} --num_eval_tokens 4096 --dataset_name ${dataset} --redo_pe # ratio Inf

thrd=0.8
CUDA_VISIBLE_DEVICES=5,6  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 0 --former_size 41 --recent_size 41 --sim_thrd ${thrd} --num_eval_tokens 4096 --dataset_name ${dataset} --redo_pe --max_seq_len 82 # ratio 0
CUDA_VISIBLE_DEVICES=5,6  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 0 --former_size 41 --recent_size 41 --sim_thrd ${thrd} --num_eval_tokens 4096 --dataset_name ${dataset} --redo_pe --max_seq_len 205 # ratio 3
CUDA_VISIBLE_DEVICES=5,6  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 0 --former_size 41 --recent_size 41 --sim_thrd ${thrd} --num_eval_tokens 4096 --dataset_name ${dataset} --redo_pe --max_seq_len 287 # ratio 5
CUDA_VISIBLE_DEVICES=5,6  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 0 --former_size 41 --recent_size 41 --sim_thrd ${thrd} --num_eval_tokens 4096 --dataset_name ${dataset} --redo_pe --max_seq_len 492 # ratio 10
CUDA_VISIBLE_DEVICES=5,6  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 0 --former_size 41 --recent_size 41 --sim_thrd ${thrd} --num_eval_tokens 4096 --dataset_name ${dataset} --redo_pe # ratio Inf

thrd=0.7
CUDA_VISIBLE_DEVICES=5,6  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 0 --former_size 41 --recent_size 41 --sim_thrd ${thrd} --num_eval_tokens 4096 --dataset_name ${dataset} --redo_pe --max_seq_len 82 # ratio 0
CUDA_VISIBLE_DEVICES=5,6  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 0 --former_size 41 --recent_size 41 --sim_thrd ${thrd} --num_eval_tokens 4096 --dataset_name ${dataset} --redo_pe --max_seq_len 205 # ratio 3
CUDA_VISIBLE_DEVICES=5,6  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 0 --former_size 41 --recent_size 41 --sim_thrd ${thrd} --num_eval_tokens 4096 --dataset_name ${dataset} --redo_pe --max_seq_len 287 # ratio 5
CUDA_VISIBLE_DEVICES=5,6  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 0 --former_size 41 --recent_size 41 --sim_thrd ${thrd} --num_eval_tokens 4096 --dataset_name ${dataset} --redo_pe --max_seq_len 492 # ratio 10
CUDA_VISIBLE_DEVICES=5,6  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 0 --former_size 41 --recent_size 41 --sim_thrd ${thrd} --num_eval_tokens 4096 --dataset_name ${dataset} --redo_pe # ratio Inf

thrd=0.6
CUDA_VISIBLE_DEVICES=5,6  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 0 --former_size 41 --recent_size 41 --sim_thrd ${thrd} --num_eval_tokens 4096 --dataset_name ${dataset} --redo_pe --max_seq_len 82 # ratio 0
CUDA_VISIBLE_DEVICES=5,6  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 0 --former_size 41 --recent_size 41 --sim_thrd ${thrd} --num_eval_tokens 4096 --dataset_name ${dataset} --redo_pe --max_seq_len 205 # ratio 3
CUDA_VISIBLE_DEVICES=5,6  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 0 --former_size 41 --recent_size 41 --sim_thrd ${thrd} --num_eval_tokens 4096 --dataset_name ${dataset} --redo_pe --max_seq_len 287 # ratio 5
CUDA_VISIBLE_DEVICES=5,6  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 0 --former_size 41 --recent_size 41 --sim_thrd ${thrd} --num_eval_tokens 4096 --dataset_name ${dataset} --redo_pe --max_seq_len 492 # ratio 10
CUDA_VISIBLE_DEVICES=5,6  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 0 --former_size 41 --recent_size 41 --sim_thrd ${thrd} --num_eval_tokens 4096 --dataset_name ${dataset} --redo_pe # ratio Inf

thrd=1.0
CUDA_VISIBLE_DEVICES=5,6  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 4 --former_size 39 --recent_size 39 --sim_thrd ${thrd} --num_eval_tokens 4096 --dataset_name ${dataset} --redo_pe --max_seq_len 82 # ratio 0
CUDA_VISIBLE_DEVICES=5,6  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 4 --former_size 39 --recent_size 39 --sim_thrd ${thrd} --num_eval_tokens 4096 --dataset_name ${dataset} --redo_pe --max_seq_len 205 # ratio 3
CUDA_VISIBLE_DEVICES=5,6  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 4 --former_size 39 --recent_size 39 --sim_thrd ${thrd} --num_eval_tokens 4096 --dataset_name ${dataset} --redo_pe --max_seq_len 287 # ratio 5
CUDA_VISIBLE_DEVICES=5,6  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 4 --former_size 39 --recent_size 39 --sim_thrd ${thrd} --num_eval_tokens 4096 --dataset_name ${dataset} --redo_pe --max_seq_len 492 # ratio 10
CUDA_VISIBLE_DEVICES=5,6  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 4 --former_size 39 --recent_size 39 --sim_thrd ${thrd} --num_eval_tokens 4096 --dataset_name ${dataset} --redo_pe # ratio Inf

thrd=0.9
CUDA_VISIBLE_DEVICES=5,6  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 4 --former_size 39 --recent_size 39 --sim_thrd ${thrd} --num_eval_tokens 4096 --dataset_name ${dataset} --redo_pe --max_seq_len 82 # ratio 0
CUDA_VISIBLE_DEVICES=5,6  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 4 --former_size 39 --recent_size 39 --sim_thrd ${thrd} --num_eval_tokens 4096 --dataset_name ${dataset} --redo_pe --max_seq_len 205 # ratio 3
CUDA_VISIBLE_DEVICES=5,6  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 4 --former_size 39 --recent_size 39 --sim_thrd ${thrd} --num_eval_tokens 4096 --dataset_name ${dataset} --redo_pe --max_seq_len 287 # ratio 5
CUDA_VISIBLE_DEVICES=5,6  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 4 --former_size 39 --recent_size 39 --sim_thrd ${thrd} --num_eval_tokens 4096 --dataset_name ${dataset} --redo_pe --max_seq_len 492 # ratio 10
CUDA_VISIBLE_DEVICES=5,6  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 4 --former_size 39 --recent_size 39 --sim_thrd ${thrd} --num_eval_tokens 4096 --dataset_name ${dataset} --redo_pe # ratio Inf

thrd=0.8
CUDA_VISIBLE_DEVICES=5,6  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 4 --former_size 39 --recent_size 39 --sim_thrd ${thrd} --num_eval_tokens 4096 --dataset_name ${dataset} --redo_pe --max_seq_len 82 # ratio 0
CUDA_VISIBLE_DEVICES=5,6  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 4 --former_size 39 --recent_size 39 --sim_thrd ${thrd} --num_eval_tokens 4096 --dataset_name ${dataset} --redo_pe --max_seq_len 205 # ratio 3
CUDA_VISIBLE_DEVICES=5,6  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 4 --former_size 39 --recent_size 39 --sim_thrd ${thrd} --num_eval_tokens 4096 --dataset_name ${dataset} --redo_pe --max_seq_len 287 # ratio 5
CUDA_VISIBLE_DEVICES=5,6  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 4 --former_size 39 --recent_size 39 --sim_thrd ${thrd} --num_eval_tokens 4096 --dataset_name ${dataset} --redo_pe --max_seq_len 492 # ratio 10
CUDA_VISIBLE_DEVICES=5,6  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 4 --former_size 39 --recent_size 39 --sim_thrd ${thrd} --num_eval_tokens 4096 --dataset_name ${dataset} --redo_pe # ratio Inf

thrd=0.7
CUDA_VISIBLE_DEVICES=5,6  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 4 --former_size 39 --recent_size 39 --sim_thrd ${thrd} --num_eval_tokens 4096 --dataset_name ${dataset} --redo_pe --max_seq_len 82 # ratio 0
CUDA_VISIBLE_DEVICES=5,6  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 4 --former_size 39 --recent_size 39 --sim_thrd ${thrd} --num_eval_tokens 4096 --dataset_name ${dataset} --redo_pe --max_seq_len 205 # ratio 3
CUDA_VISIBLE_DEVICES=5,6  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 4 --former_size 39 --recent_size 39 --sim_thrd ${thrd} --num_eval_tokens 4096 --dataset_name ${dataset} --redo_pe --max_seq_len 287 # ratio 5
CUDA_VISIBLE_DEVICES=5,6  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 4 --former_size 39 --recent_size 39 --sim_thrd ${thrd} --num_eval_tokens 4096 --dataset_name ${dataset} --redo_pe --max_seq_len 492 # ratio 10
CUDA_VISIBLE_DEVICES=5,6  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 4 --former_size 39 --recent_size 39 --sim_thrd ${thrd} --num_eval_tokens 4096 --dataset_name ${dataset} --redo_pe # ratio Inf

thrd=0.6
CUDA_VISIBLE_DEVICES=5,6  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 4 --former_size 39 --recent_size 39 --sim_thrd ${thrd} --num_eval_tokens 4096 --dataset_name ${dataset} --redo_pe --max_seq_len 82 # ratio 0
CUDA_VISIBLE_DEVICES=5,6  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 4 --former_size 39 --recent_size 39 --sim_thrd ${thrd} --num_eval_tokens 4096 --dataset_name ${dataset} --redo_pe --max_seq_len 205 # ratio 3
CUDA_VISIBLE_DEVICES=5,6  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 4 --former_size 39 --recent_size 39 --sim_thrd ${thrd} --num_eval_tokens 4096 --dataset_name ${dataset} --redo_pe --max_seq_len 287 # ratio 5
CUDA_VISIBLE_DEVICES=5,6  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 4 --former_size 39 --recent_size 39 --sim_thrd ${thrd} --num_eval_tokens 4096 --dataset_name ${dataset} --redo_pe --max_seq_len 492 # ratio 10
CUDA_VISIBLE_DEVICES=5,6  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 4 --former_size 39 --recent_size 39 --sim_thrd ${thrd} --num_eval_tokens 4096 --dataset_name ${dataset} --redo_pe # ratio Inf

