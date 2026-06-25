for bsz in 1 2 4 8 16; do

  CUDA_VISIBLE_DEVICES=4,5 python perf_analysis_tk.py --compression_method FULL \
    --bsz ${bsz} --input_len 4096 --output_len 8192 --test_num 3

  CUDA_VISIBLE_DEVICES=4,5 python perf_analysis_tk.py --compression_method FULL \
    --bsz ${bsz} --input_len 128 --output_len 6144 --test_num 3


done

#for bsz in 1 4 8 16 2; do
#
#  CUDA_VISIBLE_DEVICES=4,5 python perf_analysis_tk.py --compression_method FULL \
#    --bsz ${bsz} --input_len 4096 --output_len 128 --test_num 2
#
#  CUDA_VISIBLE_DEVICES=4,5 python perf_analysis_tk.py --compression_method FULL \
#    --bsz ${bsz} --input_len 4096 --output_len 1024 --test_num 2
#
#  CUDA_VISIBLE_DEVICES=4,5 python perf_analysis_tk.py --compression_method FULL \
#    --bsz ${bsz} --input_len 4096 --output_len 4096 --test_num 2
#
#  ############
#
#  CUDA_VISIBLE_DEVICES=4,5 python perf_analysis_tk.py --compression_method FULL \
#    --bsz ${bsz} --input_len 1024 --output_len 128 --test_num 2
#
#  CUDA_VISIBLE_DEVICES=4,5 python perf_analysis_tk.py --compression_method FULL \
#    --bsz ${bsz} --input_len 1024 --output_len 1024 --test_num 2
#
#  CUDA_VISIBLE_DEVICES=4,5 python perf_analysis_tk.py --compression_method FULL \
#    --bsz ${bsz} --input_len 1024 --output_len 4096 --test_num 2
#
#  ############
#
#  CUDA_VISIBLE_DEVICES=4,5 python perf_analysis_tk.py --compression_method FULL \
#    --bsz ${bsz} --input_len 128 --output_len 128 --test_num 2
#
#  CUDA_VISIBLE_DEVICES=4,5 python perf_analysis_tk.py --compression_method FULL \
#    --bsz ${bsz} --input_len 128 --output_len 1024 --test_num 2
#
#  CUDA_VISIBLE_DEVICES=4,5 python perf_analysis_tk.py --compression_method FULL \
#    --bsz ${bsz} --input_len 128 --output_len 4096 --test_num 2
#
#done