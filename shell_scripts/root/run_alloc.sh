dataset=wikitext
total_tokens=4096

thrd=0.7
size=102
CUDA_VISIBLE_DEVICES=5,6  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 0 --former_size ${size} --recent_size ${size} --sim_thrd ${thrd} \
  --num_eval_tokens ${total_tokens} --dataset_name ${dataset} --redo_pe --max_seq_len $(expr $size \* 7) # ratio 5
size=204
CUDA_VISIBLE_DEVICES=5,6  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 0 --former_size ${size} --recent_size ${size} --sim_thrd ${thrd} \
  --num_eval_tokens ${total_tokens} --dataset_name ${dataset} --redo_pe --max_seq_len $(expr $size \* 7) # ratio 5

thrd=0.8
size=102
CUDA_VISIBLE_DEVICES=5,6  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 0 --former_size ${size} --recent_size ${size} --sim_thrd ${thrd} \
  --num_eval_tokens ${total_tokens} --dataset_name ${dataset} --redo_pe --max_seq_len $(expr $size \* 7) # ratio 5
size=204
CUDA_VISIBLE_DEVICES=5,6  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 0 --former_size ${size} --recent_size ${size} --sim_thrd ${thrd} \
  --num_eval_tokens ${total_tokens} --dataset_name ${dataset} --redo_pe --max_seq_len $(expr $size \* 7) # ratio 5

thrd=0.9
size=102
CUDA_VISIBLE_DEVICES=5,6  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 0 --former_size ${size} --recent_size ${size} --sim_thrd ${thrd} \
  --num_eval_tokens ${total_tokens} --dataset_name ${dataset} --redo_pe --max_seq_len $(expr $size \* 7) # ratio 5
size=204
CUDA_VISIBLE_DEVICES=5,6  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 0 --former_size ${size} --recent_size ${size} --sim_thrd ${thrd} \
  --num_eval_tokens ${total_tokens} --dataset_name ${dataset} --redo_pe --max_seq_len $(expr $size \* 7) # ratio 5



#CUDA_VISIBLE_DEVICES=5,6  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 0 --former_size ${size} --recent_size ${size} --sim_thrd ${thrd} \
#  --num_eval_tokens ${total_tokens} --dataset_name ${dataset} --redo_pe --max_seq_len $(expr $size \* 2) # ratio 0
#CUDA_VISIBLE_DEVICES=5,6  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 0 --former_size ${size} --recent_size ${size} --sim_thrd ${thrd} \
#  --num_eval_tokens ${total_tokens} --dataset_name ${dataset} --redo_pe --max_seq_len $(expr $size \* 5) # ratio 3
#CUDA_VISIBLE_DEVICES=5,6  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 0 --former_size ${size} --recent_size ${size} --sim_thrd ${thrd} \
#  --num_eval_tokens ${total_tokens} --dataset_name ${dataset} --redo_pe --max_seq_len $(expr $size \* 7) # ratio 5
#CUDA_VISIBLE_DEVICES=5,6  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 0 --former_size ${size} --recent_size ${size} --sim_thrd ${thrd} \
#  --num_eval_tokens ${total_tokens} --dataset_name ${dataset} --redo_pe --max_seq_len $(expr $size \* 12) # ratio 10
#CUDA_VISIBLE_DEVICES=5,6  python3 run_ppl_eval.py --compression_method MyAlg --sink_size 0 --former_size ${size} --recent_size ${size} --sim_thrd ${thrd} \
#  --num_eval_tokens ${total_tokens} --dataset_name ${dataset} --redo_pe --max_seq_len ${total_tokens} # ratio Inf

