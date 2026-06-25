
input_len=4096
output_len=128

########### methods' parameter
for round in 1 2 3 4 5; do
  for total_size in 256 128 512; do

    recent_size=32
    former_size=$(( total_size - recent_size ))
    max_seq_len=$(( total_size * 4 ))

    # efficiency parameter
    #bsz=16
    for bsz in 1 2 4 8 16; do
      printf "\n\n"
#      echo "--- [${round}] total_size: ${total_size}, bsz: ${bsz}, ${input_len} + ${output_len} -----------------------"
#      CUDA_VISIBLE_DEVICES=4,7 python perf_analysis.py --compression_method MyAlg --redo_pe \
#        --sink_size 0 --former_size ${former_size} --recent_size ${recent_size} --recent_win ${recent_size} --max_seq_len ${max_seq_len} \
#        --input_len ${input_len} --output_len ${output_len} --bsz ${bsz}

      printf "\n\n"
      echo "--- [${round}] FULL, bsz: ${bsz}, ${input_len} + ${output_len} ======================="
      CUDA_VISIBLE_DEVICES=4,7 python perf_analysis.py --compression_method FULL \
        --input_len ${input_len} --output_len ${output_len} --bsz ${bsz}
    done
  done
done
