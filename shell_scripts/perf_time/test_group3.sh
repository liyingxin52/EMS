former_size=992  # [224,  480,  992]
max_seq_len=4096 # [1024, 2048, 4096]

for bsz in 1 2 4 8 16 32; do

  CUDA_VISIBLE_DEVICES=4,5 python perf_analysis_tk.py --compression_method MyAlg --redo_pe \
    --sink_size 0 --former_size $former_size --recent_size 32 --sim_thrd 0.6 --max_seq_len $max_seq_len --recent_win 32 \
    --bsz ${bsz} --input_len 128 --output_len 4096 --test_num 2

  CUDA_VISIBLE_DEVICES=4,5 python perf_analysis_tk.py --compression_method MyAlg --redo_pe \
    --sink_size 0 --former_size $former_size --recent_size 32 --sim_thrd 0.6 --max_seq_len $max_seq_len --recent_win 32 \
    --bsz ${bsz} --input_len 128 --output_len 6144 --test_num 2

  CUDA_VISIBLE_DEVICES=4,5 python perf_analysis_tk.py --compression_method MyAlg --redo_pe \
    --sink_size 0 --former_size $former_size --recent_size 32 --sim_thrd 0.6 --max_seq_len $max_seq_len --recent_win 32 \
    --bsz ${bsz} --input_len 4096 --output_len 128 --test_num 2

  CUDA_VISIBLE_DEVICES=4,5 python perf_analysis_tk.py --compression_method MyAlg --redo_pe \
    --sink_size 0 --former_size $former_size --recent_size 32 --sim_thrd 0.6 --max_seq_len $max_seq_len --recent_win 32 \
    --bsz ${bsz} --input_len 4096 --output_len 4096 --test_num 2

  CUDA_VISIBLE_DEVICES=4,5 python perf_analysis_tk.py --compression_method MyAlg --redo_pe \
    --sink_size 0 --former_size $former_size --recent_size 32 --sim_thrd 0.6 --max_seq_len $max_seq_len --recent_win 32 \
    --bsz ${bsz} --input_len 4096 --output_len 8192 --test_num 2

done



#for bsz in 1 2 4 8 16 4 8 16; do
#
#  CUDA_VISIBLE_DEVICES=4,5 python perf_analysis_tk.py --compression_method MyAlg --redo_pe \
#    --sink_size 0 --former_size $former_size --recent_size 32 --sim_thrd 0.6 --max_seq_len $max_seq_len --recent_win 32 \
#    --bsz ${bsz} --input_len 4096 --output_len 128 --test_num 2
#
#  CUDA_VISIBLE_DEVICES=4,5 python perf_analysis_tk.py --compression_method MyAlg --redo_pe \
#    --sink_size 0 --former_size $former_size --recent_size 32 --sim_thrd 0.6 --max_seq_len $max_seq_len --recent_win 32 \
#    --bsz ${bsz} --input_len 4096 --output_len 1024 --test_num 2
#
#  CUDA_VISIBLE_DEVICES=4,5 python perf_analysis_tk.py --compression_method MyAlg --redo_pe \
#    --sink_size 0 --former_size $former_size --recent_size 32 --sim_thrd 0.6 --max_seq_len $max_seq_len --recent_win 32 \
#    --bsz ${bsz} --input_len 4096 --output_len 4096 --test_num 2
#
#  ############
#
#  CUDA_VISIBLE_DEVICES=4,5 python perf_analysis_tk.py --compression_method MyAlg --redo_pe \
#    --sink_size 0 --former_size $former_size --recent_size 32 --sim_thrd 0.6 --max_seq_len $max_seq_len --recent_win 32 \
#    --bsz ${bsz} --input_len 1024 --output_len 128 --test_num 2
#
#  CUDA_VISIBLE_DEVICES=4,5 python perf_analysis_tk.py --compression_method MyAlg --redo_pe \
#    --sink_size 0 --former_size $former_size --recent_size 32 --sim_thrd 0.6 --max_seq_len $max_seq_len --recent_win 32 \
#    --bsz ${bsz} --input_len 1024 --output_len 1024 --test_num 2
#
#  CUDA_VISIBLE_DEVICES=4,5 python perf_analysis_tk.py --compression_method MyAlg --redo_pe \
#    --sink_size 0 --former_size $former_size --recent_size 32 --sim_thrd 0.6 --max_seq_len $max_seq_len --recent_win 32 \
#    --bsz ${bsz} --input_len 1024 --output_len 4096 --test_num 2
#
#  ############
#
#  CUDA_VISIBLE_DEVICES=4,5 python perf_analysis_tk.py --compression_method MyAlg --redo_pe \
#    --sink_size 0 --former_size $former_size --recent_size 32 --sim_thrd 0.6 --max_seq_len $max_seq_len --recent_win 32 \
#    --bsz ${bsz} --input_len 128 --output_len 128 --test_num 2
#
#  CUDA_VISIBLE_DEVICES=4,5 python perf_analysis_tk.py --compression_method MyAlg --redo_pe \
#    --sink_size 0 --former_size $former_size --recent_size 32 --sim_thrd 0.6 --max_seq_len $max_seq_len --recent_win 32 \
#    --bsz ${bsz} --input_len 128 --output_len 1024 --test_num 2
#
#  CUDA_VISIBLE_DEVICES=4,5 python perf_analysis_tk.py --compression_method MyAlg --redo_pe \
#    --sink_size 0 --former_size $former_size --recent_size 32 --sim_thrd 0.6 --max_seq_len $max_seq_len --recent_win 32 \
#    --bsz ${bsz} --input_len 128 --output_len 4096 --test_num 2
#
#done