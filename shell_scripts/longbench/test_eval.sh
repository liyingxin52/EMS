#!/bin/bash

module purge
module load anaconda/2021.11 compilers/gcc/11.3.0 compilers/cuda/11.8 nccl/2.11.4-1_cuda11.8 cudnn/8.8.1.3_cuda12.x

source activate llama 

export PYTHONUNBUFFERED=1
export HF_ENDPOINT=https://hf-mirror.com

CUDA_VISIBLE_DEVICES=0

thrd=0
k_merge_sel=5
v_merge_sel=5
class_sel=6
protect_size=64
recent_win=16
echo "MyAlg5, ${k_merge_sel}${v_merge_sel}${class_sel}, thrd${thrd}, protect_size${protect_size}, rw${recent_win}" \
    >>  ./scripts/longbench/lb_eval_log.txt
python run_longbench_eval.py --compression_method MyAlg \
    --sink_size 0 --former_size 128 --recent_size 128 --max_seq_len 896 \
    --sim_thrd $thrd --k_merge_sel $k_merge_sel --v_merge_sel $v_merge_sel --class_sel $class_sel \
    --recent_win $recent_win --protect_size $protect_size \
    >>  ./scripts/longbench/lb_eval_log.txt

##thrd=0.9
#for thrd in 2.0 0.9 0.8 0.7;do
#  k_merge_sel=5
#  v_merge_sel=3
#  class_sel=7
#  protect_size=100
#  recent_win=16
#  echo "MyAlg5, ${k_merge_sel}${v_merge_sel}${class_sel}, thrd${thrd}, protect_size${protect_size}, rw${recent_win}" \
#      >>  ./scripts/longbench/lb_eval_log.txt
#  python run_longbench_eval.py --compression_method MyAlg \
#      --sink_size 0 --former_size 128 --recent_size 128 --max_seq_len 896 \
#      --sim_thrd $thrd --k_merge_sel $k_merge_sel --v_merge_sel $v_merge_sel --class_sel $class_sel \
#      --recent_win $recent_win --protect_size $protect_size \
#      >>  ./scripts/longbench/lb_eval_log.txt
#done

#thrd=2
#k_merge_sel=5
#v_merge_sel=5
#class_sel=6
#protect_size=0
#recent_win=16
#echo "MyAlg5, ${k_merge_sel}${v_merge_sel}${class_sel}, thrd${thrd}, protect_size${protect_size}, rw${recent_win}" \
#    >>  ./scripts/longbench/lb_eval_log.txt
#python run_longbench_eval.py --compression_method MyAlg \
#    --sink_size 0 --former_size 128 --recent_size 128 --max_seq_len 896 \
#    --sim_thrd $thrd --k_merge_sel $k_merge_sel --v_merge_sel $v_merge_sel --class_sel $class_sel \
#    --recent_win $recent_win --protect_size $protect_size \
#    >>  ./scripts/longbench/lb_eval_log.txt
#protect_size=8
#echo "MyAlg5, ${k_merge_sel}${v_merge_sel}${class_sel}, thrd${thrd}, protect_size${protect_size}, rw${recent_win}" \
#    >>  ./scripts/longbench/lb_eval_log.txt
#python run_longbench_eval.py --compression_method MyAlg \
#    --sink_size 0 --former_size 128 --recent_size 128 --max_seq_len 896 \
#    --sim_thrd $thrd --k_merge_sel $k_merge_sel --v_merge_sel $v_merge_sel --class_sel $class_sel \
#    --recent_win $recent_win --protect_size $protect_size \
#    >>  ./scripts/longbench/lb_eval_log.txt
#protect_size=16
#echo "MyAlg5, ${k_merge_sel}${v_merge_sel}${class_sel}, thrd${thrd}, protect_size${protect_size}, rw${recent_win}" \
#    >>  ./scripts/longbench/lb_eval_log.txt
#python run_longbench_eval.py --compression_method MyAlg \
#    --sink_size 0 --former_size 128 --recent_size 128 --max_seq_len 896 \
#    --sim_thrd $thrd --k_merge_sel $k_merge_sel --v_merge_sel $v_merge_sel --class_sel $class_sel \
#    --recent_win $recent_win --protect_size $protect_size \
#    >>  ./scripts/longbench/lb_eval_log.txt

#thrd=0.9
#k_merge_sel=5
#v_merge_sel=5
#class_sel=6
#protect_size=0
#recent_win=16
#echo "MyAlg5, ${k_merge_sel}${v_merge_sel}${class_sel}, thrd${thrd}, protect_size${protect_size}, rw${recent_win}" \
#    >>  ./scripts/longbench/lb_eval_log.txt
#python run_longbench_eval.py --compression_method MyAlg \
#    --sink_size 0 --former_size 128 --recent_size 128 --max_seq_len 896 \
#    --sim_thrd $thrd --k_merge_sel $k_merge_sel --v_merge_sel $v_merge_sel --class_sel $class_sel \
#    --recent_win $recent_win --protect_size $protect_size \
#    >>  ./scripts/longbench/lb_eval_log.txt
#protect_size=16
#echo "MyAlg5, ${k_merge_sel}${v_merge_sel}${class_sel}, thrd${thrd}, protect_size${protect_size}, rw${recent_win}" \
#    >>  ./scripts/longbench/lb_eval_log.txt
#python run_longbench_eval.py --compression_method MyAlg \
#    --sink_size 0 --former_size 128 --recent_size 128 --max_seq_len 896 \
#    --sim_thrd $thrd --k_merge_sel $k_merge_sel --v_merge_sel $v_merge_sel --class_sel $class_sel \
#    --recent_win $recent_win --protect_size $protect_size \
#    >>  ./scripts/longbench/lb_eval_log.txt
#protect_size=100
#echo "MyAlg5, ${k_merge_sel}${v_merge_sel}${class_sel}, thrd${thrd}, protect_size${protect_size}, rw${recent_win}" \
#    >>  ./scripts/longbench/lb_eval_log.txt
#python run_longbench_eval.py --compression_method MyAlg \
#    --sink_size 0 --former_size 128 --recent_size 128 --max_seq_len 896 \
#    --sim_thrd $thrd --k_merge_sel $k_merge_sel --v_merge_sel $v_merge_sel --class_sel $class_sel \
#    --recent_win $recent_win --protect_size $protect_size \
#    >>  ./scripts/longbench/lb_eval_log.txt

#thrd=2
#k_merge_sel=5
#v_merge_sel=5
#class_sel=6
#protect_size=100
#recent_win=16
#
## upper bound
#for max_seq_len in 0 640 1152 1536 10000;do
#  echo "MyAlg5, ${k_merge_sel}${v_merge_sel}${class_sel}, thrd${thrd}, protect_size${protect_size}, rw${recent_win}" \
#      >>  ./scripts/longbench/lb_eval_log.txt
#  python run_longbench_eval.py --compression_method MyAlg \
#      --sink_size 0 --former_size 128 --recent_size 128 --max_seq_len ${max_seq_len} \
#      --sim_thrd $thrd --k_merge_sel $k_merge_sel --v_merge_sel $v_merge_sel --class_sel $class_sel \
#      --recent_win $recent_win --protect_size $protect_size \
#      >>  ./scripts/longbench/lb_eval_log.txt
#done

## eval SnapKV
#total_size=512
#recent_size=32
#for total_size in 256 512 1024;do
#  for recent_size in 16 32;do
#    former_size=$((total_size - recent_size))
#    echo "SnapKV, rw${recent_size}, total${total_size}">>  ./scripts/longbench/lb_eval_log.txt
#    python run_longbench_eval.py --compression_method SnapKV  --former_size ${former_size} --recent_size ${recent_size} \
#      >>  ./scripts/longbench/lb_eval_log.txt
#  done
#done

## eval SnapKV
#for recent_size in 128;do
#  former_size=${recent_size}
#  echo "H2O, ${former_size}+${recent_size}" >>  ./scripts/longbench/lb_eval_log.txt
#  python run_longbench_eval.py --compression_method H2O  --former_size ${former_size} --recent_size ${recent_size} \
#    >>  ./scripts/longbench/lb_eval_log.txt
#done

#thrd=0.7
#k_merge_sel=5
#v_merge_sel=3
#class_sel=7
#protect_size=0
#recent_win=16
#echo "MyAlg5, ${k_merge_sel}${v_merge_sel}${class_sel}, thrd${thrd}, protect_size${protect_size}, rw${recent_win}" \
#    >>  ./scripts/longbench/lb_eval_log.txt
#python run_longbench_eval.py --compression_method MyAlg \
#    --sink_size 0 --former_size 128 --recent_size 128 --max_seq_len 896 \
#    --sim_thrd $thrd --k_merge_sel $k_merge_sel --v_merge_sel $v_merge_sel --class_sel $class_sel \
#    --recent_win $recent_win --protect_size $protect_size \
#    >>  ./scripts/longbench/lb_eval_log.txt
#
#k_merge_sel=5
#v_merge_sel=3
#class_sel=7
#protect_size=8
#recent_win=16
#echo "MyAlg5, ${k_merge_sel}${v_merge_sel}${class_sel}, thrd${thrd}, protect_size${protect_size}, rw${recent_win}" \
#    >>  ./scripts/longbench/lb_eval_log.txt
#python run_longbench_eval.py --compression_method MyAlg \
#    --sink_size 0 --former_size 128 --recent_size 128 --max_seq_len 896 \
#    --sim_thrd $thrd --k_merge_sel $k_merge_sel --v_merge_sel $v_merge_sel --class_sel $class_sel \
#    --recent_win $recent_win --protect_size $protect_size \
#    >>  ./scripts/longbench/lb_eval_log.txt
#
#k_merge_sel=5
#v_merge_sel=3
#class_sel=7
#protect_size=16
#recent_win=16
#echo "MyAlg5, ${k_merge_sel}${v_merge_sel}${class_sel}, thrd${thrd}, protect_size${protect_size}, rw${recent_win}" \
#    >>  ./scripts/longbench/lb_eval_log.txt
#python run_longbench_eval.py --compression_method MyAlg \
#    --sink_size 0 --former_size 128 --recent_size 128 --max_seq_len 896 \
#    --sim_thrd $thrd --k_merge_sel $k_merge_sel --v_merge_sel $v_merge_sel --class_sel $class_sel \
#    --recent_win $recent_win --protect_size $protect_size \
#    >>  ./scripts/longbench/lb_eval_log.txt
#
#k_merge_sel=5
#v_merge_sel=3
#class_sel=7
#protect_size=32
#recent_win=16
#echo "MyAlg5, ${k_merge_sel}${v_merge_sel}${class_sel}, thrd${thrd}, protect_size${protect_size}, rw${recent_win}" \
#    >>  ./scripts/longbench/lb_eval_log.txt
#python run_longbench_eval.py --compression_method MyAlg \
#    --sink_size 0 --former_size 128 --recent_size 128 --max_seq_len 896 \
#    --sim_thrd $thrd --k_merge_sel $k_merge_sel --v_merge_sel $v_merge_sel --class_sel $class_sel \
#    --recent_win $recent_win --protect_size $protect_size \
#    >>  ./scripts/longbench/lb_eval_log.txt
#
#k_merge_sel=5
#v_merge_sel=3
#class_sel=7
#protect_size=64
#recent_win=16
#echo "MyAlg5, ${k_merge_sel}${v_merge_sel}${class_sel}, thrd${thrd}, protect_size${protect_size}, rw${recent_win}" \
#    >>  ./scripts/longbench/lb_eval_log.txt
#python run_longbench_eval.py --compression_method MyAlg \
#    --sink_size 0 --former_size 128 --recent_size 128 --max_seq_len 896 \
#    --sim_thrd $thrd --k_merge_sel $k_merge_sel --v_merge_sel $v_merge_sel --class_sel $class_sel \
#    --recent_win $recent_win --protect_size $protect_size \
#    >>  ./scripts/longbench/lb_eval_log.txt






#python run_longbench_eval.py --compression_method MyAlg \
#  --sink_size 0 --former_size 128 --recent_size 128 --max_seq_len 640 --sim_thrd 0.9 \
#  --k_merge_sel 1 --v_merge_sel 3 --class_sel 4 \
#  --recent_win 16 --protect_size 64 \
#  >> lb_log.txt
#python run_longbench_eval.py --compression_method MyAlg \
#  --sink_size 0 --former_size 128 --recent_size 128 --max_seq_len 640 --sim_thrd 0.9 \
#  --k_merge_sel 1 --v_merge_sel 3 --class_sel 4 \
#  --recent_win 16 --protect_size 64 --layer_alloc \
#  >> lb_log.txt
#
#python run_longbench_eval.py --compression_method MyAlg \
#  --sink_size 0 --former_size 128 --recent_size 128 --max_seq_len 896 --sim_thrd 0.9 \
#  --k_merge_sel 1 --v_merge_sel 3 --class_sel 3 \
#  --recent_win 16 --protect_size 64 \
#  >> lb_log.txt
#python run_longbench_eval.py --compression_method MyAlg \
#  --sink_size 0 --former_size 128 --recent_size 128 --max_seq_len 896 --sim_thrd 0.9 \
#  --k_merge_sel 1 --v_merge_sel 3 --class_sel 4 \
#  --recent_win 16 --protect_size 64 \
#  >> lb_log.txt
#
#python run_longbench_eval.py --compression_method MyAlg \
#  --sink_size 0 --former_size 128 --recent_size 128 --max_seq_len 640 --sim_thrd 0.9 \
#  --k_merge_sel 1 --v_merge_sel 3 --class_sel 1 \
#  --recent_win 16 --protect_size 64 \
#  >> lb_log.txt
#python run_longbench_eval.py --compression_method MyAlg \
#  --sink_size 0 --former_size 128 --recent_size 128 --max_seq_len 896 --sim_thrd 0.9 \
#  --k_merge_sel 1 --v_merge_sel 3 --class_sel 1 \
#  --recent_win 16 --protect_size 64 \
#  >> lb_log.txt

#python run_longbench_eval.py --compression_method H2O \
#  --sink_size 0 --former_size 128 --recent_size 128 \
#  >> lb_log.txt

#python run_longbench_eval.py --compression_method Sink \
#  --sink_size 4 --former_size 0 --recent_size 252 \
#  >> lb_log.txt




# sbatch -N 1 --gres=gpu:1 -p vip_gpu_ailab -A ai4multi ./test_eval.sh
