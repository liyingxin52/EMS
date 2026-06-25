
dataset_name="pg19"
thrd=0.5
recent_size=32
recent_win=recent_size

for times in 4 5; do

  # longchat
  cache_size=320
  former_size=$(( cache_size - recent_size ))
  max_seq_len=$(( times * cache_size ))
  protect_size=0
  python3 -u run_ppl_eval.py --compression_method MyAlg --redo_pe \
      --sink_size 0 --former_size ${former_size} --recent_size ${recent_size} --recent_win ${recent_win} \
      --max_seq_len ${max_seq_len} --protect_size ${protect_size} \
      --sim_thrd ${thrd} --num_eval_tokens 32000 --dataset_name ${dataset_name} \
      --model_name_or_path longchat-7b-v1.5-32k

  cache_size=320
  former_size=$(( cache_size - recent_size ))
  max_seq_len=$(( times * cache_size ))
  protect_size=100
  python3 -u run_ppl_eval.py --compression_method MyAlg --redo_pe \
      --sink_size 0 --former_size ${former_size} --recent_size ${recent_size} --recent_win ${recent_win} \
      --max_seq_len ${max_seq_len} --protect_size ${protect_size} \
      --sim_thrd ${thrd} --num_eval_tokens 32000 --dataset_name ${dataset_name} \
      --model_name_or_path longchat-7b-v1.5-32k

  cache_size=640
  former_size=$(( cache_size - recent_size ))
  max_seq_len=$(( times * cache_size ))
  protect_size=100
  python3 -u run_ppl_eval.py --compression_method MyAlg --redo_pe \
      --sink_size 0 --former_size ${former_size} --recent_size ${recent_size} --recent_win ${recent_win} \
      --max_seq_len ${max_seq_len} --protect_size ${protect_size} \
      --sim_thrd ${thrd} --num_eval_tokens 32000 --dataset_name ${dataset_name} \
      --model_name_or_path longchat-7b-v1.5-32k

  cache_size=1600
  former_size=$(( cache_size - recent_size ))
  max_seq_len=$(( times * cache_size ))
  protect_size=100
  python3 -u run_ppl_eval.py --compression_method MyAlg --redo_pe \
      --sink_size 0 --former_size ${former_size} --recent_size ${recent_size} --recent_win ${recent_win} \
      --max_seq_len ${max_seq_len} --protect_size ${protect_size} \
      --sim_thrd ${thrd} --num_eval_tokens 32000 --dataset_name ${dataset_name} \
      --model_name_or_path longchat-7b-v1.5-32k

done

