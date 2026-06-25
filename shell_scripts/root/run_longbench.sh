# CUDA_VISIBLE_DEVICES=4,5 python run_longbench_pred.py --compression_method FULL --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
# python run_longbench_eval.py --compression_method FULL --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'

## 1024
#CUDA_VISIBLE_DEVICES=4,5 python run_longbench_pred.py --compression_method Sink --sink_size 4 --recent_size 1020 --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#python run_longbench_eval.py --compression_method Sink  --sink_size 4 --recent_size 1020 --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#
#CUDA_VISIBLE_DEVICES=4,5 python run_longbench_pred.py --compression_method H2O --redo_pe  --sink_size 0 --former_size 512 --recent_size 512 --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#python run_longbench_eval.py --compression_method H2O   --sink_size 0 --former_size 512 --recent_size 512 --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#
##CUDA_VISIBLE_DEVICES=4,5 python run_longbench_pred.py --compression_method MyAlg --redo_pe --sink_size 0 --former_size 512 --recent_size 512 --max_seq_len 2560 --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
##python run_longbench_eval.py --compression_method MyAlg --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'

## 512
#CUDA_VISIBLE_DEVICES=4,5 python run_longbench_pred.py --compression_method Sink --sink_size 4 --recent_size 508 --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#python run_longbench_eval.py --compression_method Sink --sink_size 4 --recent_size 508 --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#
#CUDA_VISIBLE_DEVICES=4,5 python run_longbench_pred.py --compression_method H2O --redo_pe  --sink_size 0 --former_size 256 --recent_size 256 --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#python run_longbench_eval.py --compression_method H2O  --sink_size 0 --former_size 256 --recent_size 256 --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'

# 256
# Sink
#CUDA_VISIBLE_DEVICES=0,1,2 python run_longbench_pred.py --compression_method Sink --sink_size 4 --former_size 1 --recent_size 252 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#python run_longbench_eval.py --compression_method Sink --sink_size 4 --recent_size 252 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
## H2O
#CUDA_VISIBLE_DEVICES=0,1,2 python run_longbench_pred.py --compression_method H2O --redo_pe  --sink_size 0 --former_size 128 --recent_size 128 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#python run_longbench_eval.py --compression_method H2O  --sink_size 0 --former_size 128 --recent_size 128 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
## H2O with Sink
#CUDA_VISIBLE_DEVICES=0,1,2 python run_longbench_pred.py --compression_method H2O --redo_pe  --sink_size 0 --former_size 128 --recent_size 128 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#python run_longbench_eval.py --compression_method H2O  --sink_size 4 --former_size 126 --recent_size 126 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
## H2O with ori pe
#CUDA_VISIBLE_DEVICES=0,1,2 python run_longbench_pred.py --compression_method H2O --sink_size 0 --former_size 128 --recent_size 128 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#python run_longbench_eval.py --compression_method H2O  --sink_size 0 --former_size 128 --recent_size 128 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
## H2O with ori pe, with Sink
#CUDA_VISIBLE_DEVICES=0,1,2 python run_longbench_pred.py --compression_method H2O --sink_size 0 --former_size 128 --recent_size 128 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#python run_longbench_eval.py --compression_method H2O  --sink_size 4 --former_size 126 --recent_size 126 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'

#
#CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=4,2,3,4 python run_longbench_pred.py --compression_method MyAlg --redo_pe --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 1.0 --max_seq_len 640 --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=4,2,3,4 python run_longbench_pred.py --compression_method MyAlg --redo_pe --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.95 --max_seq_len 640 --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=4,2,3,4 python run_longbench_pred.py --compression_method MyAlg --redo_pe --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.9 --max_seq_len 640 --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=4,2,3,4 python run_longbench_pred.py --compression_method MyAlg --redo_pe --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.8 --max_seq_len 640 --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 1.0 --max_seq_len 640 --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.95 --max_seq_len 640 --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.9 --max_seq_len 640 --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.8 --max_seq_len 640 --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#
#CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=4,2,3,4 python run_longbench_pred.py --compression_method MyAlg --redo_pe --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 1.0 --max_seq_len 896 --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=4,2,3,4 python run_longbench_pred.py --compression_method MyAlg --redo_pe --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.95 --max_seq_len 896 --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=4,2,3,4 python run_longbench_pred.py --compression_method MyAlg --redo_pe --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.9 --max_seq_len 896 --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=4,2,3,4 python run_longbench_pred.py --compression_method MyAlg --redo_pe --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.8 --max_seq_len 896 --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 1.0 --max_seq_len 896 --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.95 --max_seq_len 896 --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.9 --max_seq_len 896 --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.8 --max_seq_len 896 --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#
#CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=2,3,4 python run_longbench_pred.py --compression_method MyAlg --redo_pe --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 1.0 --max_seq_len 256 --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
##CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=4,2,3,4 python run_longbench_pred.py --compression_method MyAlg --redo_pe --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.95 --max_seq_len 256 --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=2,3,4 python run_longbench_pred.py --compression_method MyAlg --redo_pe --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.9 --max_seq_len 256 --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=2,3,4 python run_longbench_pred.py --compression_method MyAlg --redo_pe --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.8 --max_seq_len 256 --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 1.0 --max_seq_len 256 --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
##python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.95 --max_seq_len 256 --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.9 --max_seq_len 256 --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.8 --max_seq_len 256 --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'

#CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=4,2,3,4 python run_longbench_pred.py --compression_method MyAlg --redo_pe --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 1.0 --max_seq_len 1536 --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=4,2,3,4 python run_longbench_pred.py --compression_method MyAlg --redo_pe --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.95 --max_seq_len 1536 --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=4,2,3,4 python run_longbench_pred.py --compression_method MyAlg --redo_pe --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.9 --max_seq_len 1536 --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=4,2,3,4 python run_longbench_pred.py --compression_method MyAlg --redo_pe --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.8 --max_seq_len 1536 --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 1.0 --max_seq_len 1536 --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.95 --max_seq_len 1536 --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.9 --max_seq_len 1536 --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.8 --max_seq_len 1536 --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'



#CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=4,2,3,4 python run_longbench_pred.py --compression_method MyAlg --redo_pe --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 1.0 --max_seq_len 4096 --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=4,2,3,4 python run_longbench_pred.py --compression_method MyAlg --redo_pe  --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.9 --max_seq_len 4096 --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=4,2,3,4 python run_longbench_pred.py --compression_method MyAlg --redo_pe  --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.8 --max_seq_len 4096 --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=4,2,3,4 python run_longbench_pred.py --compression_method MyAlg --redo_pe  --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.7 --max_seq_len 4096 --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=4,2,3,4 python run_longbench_pred.py --compression_method MyAlg --redo_pe  --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.6 --max_seq_len 4096 --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=4,2,3,4 python run_longbench_pred.py --compression_method MyAlg --redo_pe  --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.0 --max_seq_len 4096 --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#
#CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=4,2,3,4 python run_longbench_pred.py --compression_method H2O --redo_pe --sink_size 4 --former_size 126 --recent_size 126 --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=4,2,3,4 python run_longbench_pred.py --compression_method H2O --sink_size 4 --former_size 126 --recent_size 126 --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'


## MyAlg ratio test
#CUDA_VISIBLE_DEVICES=4,2,3,4 python run_longbench_pred.py --compression_method MyAlg --redo_pe --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 1.0 --max_seq_len 640 --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 1.0 --max_seq_len 640 --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#CUDA_VISIBLE_DEVICES=4,2,3,4 python run_longbench_pred.py --compression_method MyAlg --redo_pe  --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 1.0 --max_seq_len 896 --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 1.0 --max_seq_len 896 --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#CUDA_VISIBLE_DEVICES=4,2,3,4 python run_longbench_pred.py --compression_method MyAlg --redo_pe  --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 1.0 --max_seq_len 1536 --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 1.0 --max_seq_len 1536 --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#
#CUDA_VISIBLE_DEVICES=4,2,3,4 python run_longbench_pred.py --compression_method MyAlg --redo_pe --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.9 --max_seq_len 640 --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.9 --max_seq_len 640 --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#CUDA_VISIBLE_DEVICES=4,2,3,4 python run_longbench_pred.py --compression_method MyAlg --redo_pe  --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.9 --max_seq_len 896 --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.9 --max_seq_len 896 --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#CUDA_VISIBLE_DEVICES=4,2,3,4 python run_longbench_pred.py --compression_method MyAlg --redo_pe  --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.9 --max_seq_len 1536 --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.9 --max_seq_len 1536 --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'

## MyAlg
#CUDA_VISIBLE_DEVICES=4,2,3,4 python run_longbench_pred.py --compression_method MyAlg --redo_pe --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 1.0 --max_seq_len 4096 --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 1.0 --max_seq_len 4096 --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#CUDA_VISIBLE_DEVICES=4,2,3,4 python run_longbench_pred.py --compression_method MyAlg --redo_pe  --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.9 --max_seq_len 4096 --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.9 --max_seq_len 4096 --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#CUDA_VISIBLE_DEVICES=4,2,3,4 python run_longbench_pred.py --compression_method MyAlg --redo_pe  --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.8 --max_seq_len 4096 --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.8 --max_seq_len 4096 --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#CUDA_VISIBLE_DEVICES=4,2,3,4 python run_longbench_pred.py --compression_method MyAlg --redo_pe  --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.7 --max_seq_len 4096 --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.7 --max_seq_len 4096 --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#CUDA_VISIBLE_DEVICES=4,2,3,4 python run_longbench_pred.py --compression_method MyAl --redo_pe  --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.6 --max_seq_len 4096 --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.6 --max_seq_len 4096 --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#
## MyAlg with Sink
#CUDA_VISIBLE_DEVICES=4,2,3,4 python run_longbench_pred.py --compression_method MyAlg --redo_pe  --sink_size 4 --former_size 126 --recent_size 126 --sim_thrd 1.0 --max_seq_len 4096 --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#python run_longbench_eval.py --compression_method MyAlg  --sink_size 4 --former_size 126 --recent_size 126 --sim_thrd 1.0 --max_seq_len 4096 --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#CUDA_VISIBLE_DEVICES=4,2,3,4 python run_longbench_pred.py --compression_method MyAlg --redo_pe  --sink_size 4 --former_size 126 --recent_size 126 --sim_thrd 0.9 --max_seq_len 4096 --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#python run_longbench_eval.py --compression_method MyAlg  --sink_size 4 --former_size 126 --recent_size 126 --sim_thrd 0.9 --max_seq_len 4096 --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#CUDA_VISIBLE_DEVICES=4,2,3,4 python run_longbench_pred.py --compression_method MyAlg --redo_pe  --sink_size 4 --former_size 126 --recent_size 126 --sim_thrd 0.8 --max_seq_len 4096 --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#python run_longbench_eval.py --compression_method MyAlg  --sink_size 4 --former_size 126 --recent_size 126 --sim_thrd 0.8 --max_seq_len 4096 --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#CUDA_VISIBLE_DEVICES=4,2,3,4 python run_longbench_pred.py --compression_method MyAlg --redo_pe  --sink_size 4 --former_size 126 --recent_size 126 --sim_thrd 0.7 --max_seq_len 4096 --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#python run_longbench_eval.py --compression_method MyAlg  --sink_size 4 --former_size 126 --recent_size 126 --sim_thrd 0.7 --max_seq_len 4096 --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#CUDA_VISIBLE_DEVICES=4,2,3,4 python run_longbench_pred.py --compression_method MyAlg --redo_pe  --sink_size 4 --former_size 126 --recent_size 126 --sim_thrd 0.6 --max_seq_len 4096 --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#python run_longbench_eval.py --compression_method MyAlg  --sink_size 4 --former_size 126 --recent_size 126 --sim_thrd 0.6 --max_seq_len 4096 --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#

#echo '' > lb_log.txt
#for i in {1..5}
#do
#  for j in {1..5}
#  do
#    echo "pred $i - $j" >> lb_log.txt
#    CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=2,3,4 python run_longbench_pred.py --compression_method MyAlg \
#    --redo_pe --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.9 --max_seq_len 640 \
#    --k_merge_sel ${i} --v_merge_sel ${j} \
#    --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#
#    echo "eval $i - $j" >> lb_log.txt
#    python run_longbench_eval.py --compression_method MyAlg  \
#    --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.9 --max_seq_len 640 \
#    --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf' >> lb_log.txt
#
#  done
#done

#i=5
#j=5
#CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=2,3,4 python run_longbench_pred.py --compression_method MyAlg \
#--redo_pe --sink_size 0 --former_size 512 --recent_size 128 --sim_thrd 1 --max_seq_len 640 \
#--k_merge_sel ${i} --v_merge_sel ${j}  --class_sel 1 \
#--model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#echo "upper bound 0+512+128 thrd1, class_sel 1" >> lb_log.txt
#python run_longbench_eval.py --compression_method MyAlg  \
#--sink_size 0 --former_size 512 --recent_size 128 --sim_thrd 1 --max_seq_len 640 \
#--model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf' >> lb_log.txt
#
#CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=2,3,4 python run_longbench_pred.py --compression_method MyAlg \
#--redo_pe --sink_size 0 --former_size 512 --recent_size 128 --sim_thrd 1 --max_seq_len 640 \
#--k_merge_sel ${i} --v_merge_sel ${j} --class_sel 3 \
#--model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#echo "upper bound 0+512+128 thrd1, class_sel 3" >> lb_log.txt
#python run_longbench_eval.py --compression_method MyAlg  \
#--sink_size 0 --former_size 512 --recent_size 128 --sim_thrd 1 --max_seq_len 640 \
#--model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf' >> lb_log.txt
#
#CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=2,3,4 python run_longbench_pred.py --compression_method MyAlg \
#--redo_pe --sink_size 0 --former_size 512 --recent_size 128 --sim_thrd 1 --max_seq_len 640 \
#--k_merge_sel ${i} --v_merge_sel ${j} --class_sel 4 \
#--model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#echo "upper bound 0+512+128 thrd1, class_sel 4" >> lb_log.txt
#python run_longbench_eval.py --compression_method MyAlg  \
#--sink_size 0 --former_size 512 --recent_size 128 --sim_thrd 1 --max_seq_len 640 \
#--model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf' >> lb_log.txt



#CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=2,3,4 python run_longbench_pred.py --compression_method MyAlg \
#--redo_pe --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 1 --max_seq_len 640 \
#--k_merge_sel ${i} --v_merge_sel ${j} --class_sel 1 \
#--model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#echo "MyAlg3 0+128+128, thrd1, class_sel 1" >> lb_log.txt
#python run_longbench_eval.py --compression_method MyAlg  \
#--sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 1 --max_seq_len 640 \
#--model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf' >> lb_log.txt
#
#CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=2,3,4 python run_longbench_pred.py --compression_method MyAlg \
#--redo_pe --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 1 --max_seq_len 640 \
#--k_merge_sel ${i} --v_merge_sel ${j} --class_sel 3 \
#--model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#echo "MyAlg3 0+128+128, thrd1, class_sel 3" >> lb_log.txt
#python run_longbench_eval.py --compression_method MyAlg  \
#--sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 1 --max_seq_len 640 \
#--model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf' >> lb_log.txt
#
#CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=2,3,4 python run_longbench_pred.py --compression_method MyAlg \
#--redo_pe --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 1 --max_seq_len 640 \
#--k_merge_sel ${i} --v_merge_sel ${j} --class_sel 3 \
#--model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#echo "MyAlg3 0+128+128, thrd1, class_sel 3" >> lb_log.txt
#python run_longbench_eval.py --compression_method MyAlg  \
#--sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 1 --max_seq_len 640 \
#--model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf' >> lb_log.txt




#CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=0,1,2 python run_longbench_pred.py --compression_method MyAlg \
#--redo_pe --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.9 --max_seq_len 640 \
#--k_merge_sel ${i} --v_merge_sel ${j} --class_sel 1 \
#--model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#echo "MyAlg3 0+128+128, thrd0.9, class_sel 1" >> lb_log.txt
#python run_longbench_eval.py --compression_method MyAlg  \
#--sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.9 --max_seq_len 640 \
#--model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf' >> lb_log.txt
#
#CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=0,1,2 python run_longbench_pred.py --compression_method MyAlg \
#--redo_pe --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.9 --max_seq_len 640 \
#--k_merge_sel ${i} --v_merge_sel ${j} --class_sel 3 \
#--model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#echo "MyAlg3 0+128+128, thrd0.9, class_sel 3" >> lb_log.txt
#python run_longbench_eval.py --compression_method MyAlg  \
#--sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.9 --max_seq_len 640 \
#--model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf' >> lb_log.txt
#
#CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=0,1,2 python run_longbench_pred.py --compression_method MyAlg \
#--redo_pe --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.9 --max_seq_len 640 \
#--k_merge_sel ${i} --v_merge_sel ${j} --class_sel 4 \
#--model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#echo "MyAlg3 0+128+128, thrd0.9, class_sel 4" >> lb_log.txt
#python run_longbench_eval.py --compression_method MyAlg  \
#--sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.9 --max_seq_len 640 \
#--model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf' >> lb_log.txt


#CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=2,3,4 python run_longbench_pred.py --compression_method MyAlg \
#  --redo_pe --sink_size 0 --former_size 128 --recent_size 128 \
#  --sim_thrd 0.9 --max_seq_len 640 --k_merge_sel 5 --v_merge_sel 5 --class_sel 3 --protect_size 64 \
#  --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#echo "0+128+128, thrd 0.9, class_sel 3, protect 64" >> lb_log.txt
#python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 128 --recent_size 128 \
#  --sim_thrd 0.9 --max_seq_len 640 --k_merge_sel 5 --v_merge_sel 5 --class_sel 3 \
#  --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf' >> lb_log.txt
#
#CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=2,3,4 python run_longbench_pred.py --compression_method MyAlg \
#  --redo_pe --sink_size 0 --former_size 128 --recent_size 128 \
#  --sim_thrd 0.9 --max_seq_len 640 --k_merge_sel 5 --v_merge_sel 5 --class_sel 3 --protect_size 96 \
#  --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#echo "0+128+128, thrd 0.9, class_sel 3, protect 96" >> lb_log.txt
#python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 128 --recent_size 128 \
#  --sim_thrd 0.9 --max_seq_len 640 --k_merge_sel 5 --v_merge_sel 5 --class_sel 3 \
#  --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf' >> lb_log.txt
#
#CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=2,3,4 python run_longbench_pred.py --compression_method MyAlg \
#  --redo_pe --sink_size 0 --former_size 128 --recent_size 128 \
#  --sim_thrd 0.9 --max_seq_len 640 --k_merge_sel 5 --v_merge_sel 5 --class_sel 3 --protect_size 16 \
#  --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#echo "0+128+128, thrd 0.9, class_sel 3, protect 16" >> lb_log.txt
#python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 128 --recent_size 128 \
#  --sim_thrd 0.9 --max_seq_len 640 --k_merge_sel 5 --v_merge_sel 5 --class_sel 3 \
#  --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf' >> lb_log.txt


################################### TEST 1: only merge k, v only prune ###########################################
# 测试的时候，只不测gov_report, 其他也都测一下

## 5x3
#for thrd in 0.95 0.9 0.85 0.8 0.75 0.7 0.65 0.6 0.0; do
#  CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=5,6,7 python run_longbench_pred.py --compression_method MyAlg \
#    --redo_pe --sink_size 0 --former_size 128 --recent_size 128 \
#    --sim_thrd ${thrd} --max_seq_len 640 --k_merge_sel 5 --v_merge_sel 5 --class_sel 3 \
#    --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf' --v_only_prune
#  echo "0+128+128, thrd $thrd, class_sel 3, k_merge_sel 5" >> lb_log.txt
#  python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 128 --recent_size 128 \
#    --sim_thrd ${thrd} --max_seq_len 640 --k_merge_sel 5 --v_merge_sel 5 --class_sel 3 \
#    --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf' >> lb_log.txt
#done
#
## 1x3
#for thrd in 0.95 0.9 0.85 0.8 0.75 0.7 0.65 0.6 0.0; do
#  CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=5,6,7 python run_longbench_pred.py --compression_method MyAlg \
#    --redo_pe --sink_size 0 --former_size 128 --recent_size 128 \
#    --sim_thrd ${thrd} --max_seq_len 640 --k_merge_sel 1 --v_merge_sel 5 --class_sel 3 \
#    --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf' --v_only_prune
#  echo "0+128+128, thrd $thrd, class_sel 3, k_merge_sel 1" >> lb_log.txt
#  python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 128 --recent_size 128 \
#    --sim_thrd ${thrd} --max_seq_len 640 --k_merge_sel 1 --v_merge_sel 5 --class_sel 3 \
#    --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf' >> lb_log.txt
#done

################################### TEST 2: recent_win, protect_size ###########################################
# recent_win: 64, 32, 24, 16, 8
# protect_size: 64, 32, 16, 8
#thrd=0.9

# 改了160行来测的这里，指定了recent win大小

# 533
#for recent_win in 8 16 32 64; do # multifield_en还剩16和8，先停下来，重新跑trviaqa
#  for protect_size in 64 32 16 8; do
#    CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=5,6,7 python run_longbench_pred.py --compression_method MyAlg \
#      --redo_pe --sink_size 0 --former_size 128 --recent_size 128 \
#      --sim_thrd ${thrd} --max_seq_len 640 --k_merge_sel 5 --v_merge_sel 3 --class_sel 3 \
#      --recent_win ${recent_win} --protect_size ${protect_size} \
#      --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#    echo "0+128+128, thrd $thrd, 533, recent_win $recent_win, protect $protect_size" >> lb_log.txt
#    python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 128 --recent_size 128 \
#      --sim_thrd ${thrd} --max_seq_len 640 --k_merge_sel 5 --v_merge_sel 3 --class_sel 3 \
#      --recent_win ${recent_win} --protect_size ${protect_size} \
#      --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf' >> lb_log.txt
#  done
#done

## 133
## upper bound
#CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=5,6,7 python run_longbench_pred.py --compression_method MyAlg \
#      --redo_pe --sink_size 0 --former_size 768 --recent_size 128 \
#      --sim_thrd 2 --max_seq_len 896 --k_merge_sel 1 --v_merge_sel 3 --class_sel 3 \
#      --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 768 --recent_size 128 \
#      --sim_thrd 2 --max_seq_len 896 --k_merge_sel 1 --v_merge_sel 3 --class_sel 3 \
#      --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf' >> lb_log.txt
## only prune
#CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=5,6,7 python run_longbench_pred.py --compression_method MyAlg \
#      --redo_pe --sink_size 0 --former_size 128 --recent_size 128 \
#      --sim_thrd 2 --max_seq_len 896 --k_merge_sel 1 --v_merge_sel 3 --class_sel 3 \
#      --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 128 --recent_size 128 \
#      --sim_thrd 2 --max_seq_len 896 --k_merge_sel 1 --v_merge_sel 3 --class_sel 3 \
#      --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf' >> lb_log.txt
## v only prune, recent_win 16
#CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=5,6,7 python run_longbench_pred.py --compression_method MyAlg \
#      --redo_pe --sink_size 0 --former_size 128 --recent_size 128 \
#      --sim_thrd 0.9 --max_seq_len 896 --k_merge_sel 1 --v_merge_sel 3 --class_sel 3 \
#      --recent_win 16 --v_only_prune \
#      --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 128 --recent_size 128 \
#      --sim_thrd 0.9 --max_seq_len 896 --k_merge_sel 1 --v_merge_sel 3 --class_sel 3 \
#      --recent_win 16 \
#      --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf' >> lb_log.txt
## v only prune, recent_win 16
#CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=5,6,7 python run_longbench_pred.py --compression_method MyAlg \
#      --redo_pe --sink_size 0 --former_size 128 --recent_size 128 \
#      --sim_thrd 0.7 --max_seq_len 896 --k_merge_sel 1 --v_merge_sel 3 --class_sel 3 \
#      --recent_win 16 --v_only_prune \
#      --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 128 --recent_size 128 \
#      --sim_thrd 0.7 --max_seq_len 896 --k_merge_sel 1 --v_merge_sel 3 --class_sel 3 \
#      --recent_win 16 \
#      --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf' >> lb_log.txt
## v only prune, recent_win 128
#CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=5,6,7 python run_longbench_pred.py --compression_method MyAlg \
#      --redo_pe --sink_size 0 --former_size 128 --recent_size 128 \
#      --sim_thrd 0.7 --max_seq_len 896 --k_merge_sel 1 --v_merge_sel 3 --class_sel 3 \
#      --recent_win 128 --v_only_prune \
#      --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 128 --recent_size 128 \
#      --sim_thrd 0.7 --max_seq_len 896 --k_merge_sel 1 --v_merge_sel 3 --class_sel 3 \
#      --recent_win 128 \
#      --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf' >> lb_log.txt

thrd=2
for recent_win in 16; do
  for protect_size in 0; do
    CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=5,6,7 python run_longbench_pred.py --compression_method MyAlg \
      --redo_pe --sink_size 0 --former_size 128 --recent_size 128 \
      --sim_thrd ${thrd} --max_seq_len 896 --k_merge_sel 1 --v_merge_sel 3 --class_sel 3 \
      --recent_win ${recent_win} --protect_size ${protect_size} \
      --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
    echo "0+128+128, thrd $thrd, 133, recent_win $recent_win, protect $protect_size" >> lb_log.txt
    python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 128 --recent_size 128 \
      --sim_thrd ${thrd} --max_seq_len 896 --k_merge_sel 1 --v_merge_sel 3 --class_sel 3 \
      --recent_win ${recent_win} --protect_size ${protect_size} \
      --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf' >> lb_log.txt
  done
done

thrd=0.8
for recent_win in 16; do
  for protect_size in 64 32 16 8; do
    CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=5,6,7 python run_longbench_pred.py --compression_method MyAlg \
      --redo_pe --sink_size 0 --former_size 128 --recent_size 128 \
      --sim_thrd ${thrd} --max_seq_len 896 --k_merge_sel 1 --v_merge_sel 3 --class_sel 3 \
      --recent_win ${recent_win} --protect_size ${protect_size} \
      --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
    echo "0+128+128, thrd $thrd, 133, recent_win $recent_win, protect $protect_size" >> lb_log.txt
    python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 128 --recent_size 128 \
      --sim_thrd ${thrd} --max_seq_len 896 --k_merge_sel 1 --v_merge_sel 3 --class_sel 3 \
      --recent_win ${recent_win} --protect_size ${protect_size} \
      --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf' >> lb_log.txt
  done
done

thrd=0.85
for recent_win in 16; do
  for protect_size in 64 32 16 8; do
    CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=5,6,7 python run_longbench_pred.py --compression_method MyAlg \
      --redo_pe --sink_size 0 --former_size 128 --recent_size 128 \
      --sim_thrd ${thrd} --max_seq_len 896 --k_merge_sel 1 --v_merge_sel 3 --class_sel 3 \
      --recent_win ${recent_win} --protect_size ${protect_size} \
      --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
    echo "0+128+128, thrd $thrd, 133, recent_win $recent_win, protect $protect_size" >> lb_log.txt
    python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 128 --recent_size 128 \
      --sim_thrd ${thrd} --max_seq_len 896 --k_merge_sel 1 --v_merge_sel 3 --class_sel 3 \
      --recent_win ${recent_win} --protect_size ${protect_size} \
      --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf' >> lb_log.txt
  done
done

thrd=0.95
for recent_win in 16; do
  for protect_size in 64 32 16 8; do
    CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=5,6,7 python run_longbench_pred.py --compression_method MyAlg \
      --redo_pe --sink_size 0 --former_size 128 --recent_size 128 \
      --sim_thrd ${thrd} --max_seq_len 896 --k_merge_sel 1 --v_merge_sel 3 --class_sel 3 \
      --recent_win ${recent_win} --protect_size ${protect_size} \
      --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
    echo "0+128+128, thrd $thrd, 133, recent_win $recent_win, protect $protect_size" >> lb_log.txt
    python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 128 --recent_size 128 \
      --sim_thrd ${thrd} --max_seq_len 896 --k_merge_sel 1 --v_merge_sel 3 --class_sel 3 \
      --recent_win ${recent_win} --protect_size ${protect_size} \
      --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf' >> lb_log.txt
  done
done

thrd=0.75
for recent_win in 16; do
  for protect_size in 64 32 16 8; do
    CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=5,6,7 python run_longbench_pred.py --compression_method MyAlg \
      --redo_pe --sink_size 0 --former_size 128 --recent_size 128 \
      --sim_thrd ${thrd} --max_seq_len 896 --k_merge_sel 1 --v_merge_sel 3 --class_sel 3 \
      --recent_win ${recent_win} --protect_size ${protect_size} \
      --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf'
    echo "0+128+128, thrd $thrd, 133, recent_win $recent_win, protect $protect_size" >> lb_log.txt
    python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 128 --recent_size 128 \
      --sim_thrd ${thrd} --max_seq_len 896 --k_merge_sel 1 --v_merge_sel 3 --class_sel 3 \
      --recent_win ${recent_win} --protect_size ${protect_size} \
      --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf' >> lb_log.txt
  done
done


##############TEST1, expand3
# 5x3, recent_win 16, protect_size 64 ———— expand3
for thrd in 2.0 0.95 0.9 0.85 0.8 0.75 0.7 0.65 0.6 0.0; do
  CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=5,6,7 python run_longbench_pred.py --compression_method MyAlg \
    --redo_pe --sink_size 0 --former_size 128 --recent_size 128 \
    --sim_thrd ${thrd} --max_seq_len 640 --k_merge_sel 5 --v_merge_sel 5 --class_sel 3 \
    --recent_win 16 --protect_size 64 \
    --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf' --v_only_prune
  echo "0+128+128, thrd $thrd, class_sel 3, k_merge_sel 5, expand3" >> lb_log.txt
  python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 128 --recent_size 128 \
    --sim_thrd ${thrd} --max_seq_len 640 --k_merge_sel 5 --v_merge_sel 5 --class_sel 3 \
    --recent_win 16  --protect_size 64 \
    --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf' >> lb_log.txt
done

# 5x3, recent_win 16, protect_size 64 ———— expand5
for thrd in 2.0 0.95 0.9 0.85 0.8 0.75 0.7 0.65 0.6 0.0; do
  CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=5,6,7 python run_longbench_pred.py --compression_method MyAlg \
    --redo_pe --sink_size 0 --former_size 128 --recent_size 128 \
    --sim_thrd ${thrd} --max_seq_len 896 --k_merge_sel 5 --v_merge_sel 5 --class_sel 3 \
    --recent_win 16 --protect_size 64 \
    --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf' --v_only_prune
  echo "0+128+128, thrd $thrd, class_sel 3, k_merge_sel 5, expand5" >> lb_log.txt
  python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 128 --recent_size 128 \
    --sim_thrd ${thrd} --max_seq_len 896 --k_merge_sel 5 --v_merge_sel 5 --class_sel 3 \
    --recent_win 16  --protect_size 64 \
    --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf' >> lb_log.txt
done

# 5x3, recent_win 16 ———— expand3
for thrd in 2.0 0.95 0.9 0.85 0.8 0.75 0.7 0.65 0.6 0.0; do
  CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=5,6,7 python run_longbench_pred.py --compression_method MyAlg \
    --redo_pe --sink_size 0 --former_size 128 --recent_size 128 \
    --sim_thrd ${thrd} --max_seq_len 640 --k_merge_sel 5 --v_merge_sel 5 --class_sel 3 \
    --recent_win 16 \
    --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf' --v_only_prune
  echo "0+128+128, thrd $thrd, class_sel 3, k_merge_sel 5, expand3" >> lb_log.txt
  python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 128 --recent_size 128 \
    --sim_thrd ${thrd} --max_seq_len 640 --k_merge_sel 5 --v_merge_sel 5 --class_sel 3 \
    --recent_win 16 \
    --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf' >> lb_log.txt
done

# 5x3, recent_win 16 ———— expand5
for thrd in 2.0 0.95 0.9 0.85 0.8 0.75 0.7 0.65 0.6 0.0; do
  CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=5,6,7 python run_longbench_pred.py --compression_method MyAlg \
    --redo_pe --sink_size 0 --former_size 128 --recent_size 128 \
    --sim_thrd ${thrd} --max_seq_len 896 --k_merge_sel 5 --v_merge_sel 5 --class_sel 3 \
    --recent_win 16 \
    --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf' --v_only_prune
  echo "0+128+128, thrd $thrd, class_sel 3, k_merge_sel 5, expand5" >> lb_log.txt
  python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 128 --recent_size 128 \
    --sim_thrd ${thrd} --max_seq_len 896 --k_merge_sel 5 --v_merge_sel 5 --class_sel 3 \
    --recent_win 16 \
    --model_name_or_path '/home/mingzi/.cache/huggingface/hub/Llama-2-7b-chat-hf' >> lb_log.txt
done

# 以上测完后，修改为测k_sim的

################################### TEST 3: class_sel ###########################################


