
dataset_name="pg19"
thrd=0.6
recent_size=32
recent_win=$recent_size
#
#cache_size=82
#  former_size=$(( cache_size - recent_size ))
#  max_seq_len=410
#  protect_size=0
#  CUDA_VISIBLE_DEVICES=1,2 python3 -u run_ppl_eval.py --compression_method MyAlg --redo_pe \
#      --sink_size 0 --former_size ${former_size} --recent_size ${recent_size} --recent_win ${recent_win} \
#      --max_seq_len ${max_seq_len} --protect_size ${protect_size} \
#      --sim_thrd ${thrd} --num_eval_tokens 40000 --dataset_name ${dataset_name}
#
#cache_size=82
#  former_size=$(( cache_size - recent_size ))
#  max_seq_len=410
#  protect_size=100
#  CUDA_VISIBLE_DEVICES=1,2 python3 -u run_ppl_eval.py --compression_method MyAlg --redo_pe \
#      --sink_size 0 --former_size ${former_size} --recent_size ${recent_size} --recent_win ${recent_win} \
#      --max_seq_len ${max_seq_len} --protect_size ${protect_size} \
#      --sim_thrd ${thrd} --num_eval_tokens 40000 --dataset_name ${dataset_name}



# llama3, 40k, pg19, thrd 0.5/0.6,  no protect for 2%
for times in 5 4; do

  cache_size=82
  former_size=$(( cache_size - recent_size ))
  max_seq_len=$(( times * cache_size ))
  protect_size=0
  CUDA_VISIBLE_DEVICES=1,2 python3 -u run_ppl_eval.py --compression_method MyAlg --redo_pe \
      --sink_size 0 --former_size ${former_size} --recent_size ${recent_size} --recent_win ${recent_win} \
      --max_seq_len ${max_seq_len} --protect_size ${protect_size} \
      --sim_thrd ${thrd} --num_eval_tokens 40000 --dataset_name ${dataset_name}

  cache_size=82
  former_size=$(( cache_size - recent_size ))
  max_seq_len=$(( times * cache_size ))
  protect_size=100
  CUDA_VISIBLE_DEVICES=1,2 python3 -u run_ppl_eval.py --compression_method MyAlg --redo_pe \
      --sink_size 0 --former_size ${former_size} --recent_size ${recent_size} --recent_win ${recent_win} \
      --max_seq_len ${max_seq_len} --protect_size ${protect_size} \
      --sim_thrd ${thrd} --num_eval_tokens 40000 --dataset_name ${dataset_name}

  cache_size=205
  former_size=$(( cache_size - recent_size ))
  max_seq_len=$(( times * cache_size ))
  protect_size=100
  CUDA_VISIBLE_DEVICES=1,2 python3 -u run_ppl_eval.py --compression_method MyAlg --redo_pe \
      --sink_size 0 --former_size ${former_size} --recent_size ${recent_size} --recent_win ${recent_win} \
      --max_seq_len ${max_seq_len} --protect_size ${protect_size} \
      --sim_thrd ${thrd} --num_eval_tokens 40000 --dataset_name ${dataset_name}

  cache_size=410
  former_size=$(( cache_size - recent_size ))
  max_seq_len=$(( times * cache_size ))
  protect_size=100
  CUDA_VISIBLE_DEVICES=1,2 python3 -u run_ppl_eval.py --compression_method MyAlg --redo_pe \
      --sink_size 0 --former_size ${former_size} --recent_size ${recent_size} --recent_win ${recent_win} \
      --max_seq_len ${max_seq_len} --protect_size ${protect_size} \
      --sim_thrd ${thrd} --num_eval_tokens 40000 --dataset_name ${dataset_name}

done





