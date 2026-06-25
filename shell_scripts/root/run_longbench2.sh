# CUDA_VISIBLE_DEVICES=4,5 python run_longbench_pred.py --compression_method FULL --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
# python run_longbench_eval.py --compression_method FULL --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'

## 1024
#CUDA_VISIBLE_DEVICES=4,5 python run_longbench_pred.py --compression_method Sink --sink_size 4 --recent_size 1020 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#python run_longbench_eval.py --compression_method Sink  --sink_size 4 --recent_size 1020 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#
#CUDA_VISIBLE_DEVICES=4,5 python run_longbench_pred.py --compression_method H2O --redo_pe  --sink_size 0 --former_size 512 --recent_size 512 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#python run_longbench_eval.py --compression_method H2O   --sink_size 0 --former_size 512 --recent_size 512 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#
##CUDA_VISIBLE_DEVICES=4,5 python run_longbench_pred.py --compression_method MyAlg --redo_pe --sink_size 0 --former_size 512 --recent_size 512 --max_seq_len 2560 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
##python run_longbench_eval.py --compression_method MyAlg --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'

## 512
#CUDA_VISIBLE_DEVICES=4,5 python run_longbench_pred.py --compression_method Sink --sink_size 4 --recent_size 508 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#python run_longbench_eval.py --compression_method Sink --sink_size 4 --recent_size 508 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#
#CUDA_VISIBLE_DEVICES=4,5 python run_longbench_pred.py --compression_method H2O --redo_pe  --sink_size 0 --former_size 256 --recent_size 256 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#python run_longbench_eval.py --compression_method H2O  --sink_size 0 --former_size 256 --recent_size 256 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'

# 256
# Sink
#CUDA_VISIBLE_DEVICES=0,2 python run_longbench_pred.py --compression_method Sink --sink_size 4 --former_size 1 --recent_size 252 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#python run_longbench_eval.py --compression_method Sink --sink_size 4 --recent_size 252 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
## H2O
#CUDA_VISIBLE_DEVICES=0,2 python run_longbench_pred.py --compression_method H2O --redo_pe  --sink_size 0 --former_size 128 --recent_size 128 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#python run_longbench_eval.py --compression_method H2O  --sink_size 0 --former_size 128 --recent_size 128 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
## H2O with Sink
#CUDA_VISIBLE_DEVICES=0,2 python run_longbench_pred.py --compression_method H2O --redo_pe  --sink_size 0 --former_size 128 --recent_size 128 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#python run_longbench_eval.py --compression_method H2O  --sink_size 4 --former_size 126 --recent_size 126 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
## H2O with ori pe
#CUDA_VISIBLE_DEVICES=0,2 python run_longbench_pred.py --compression_method H2O --sink_size 0 --former_size 128 --recent_size 128 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#python run_longbench_eval.py --compression_method H2O  --sink_size 0 --former_size 128 --recent_size 128 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
## H2O with ori pe, with Sink
#CUDA_VISIBLE_DEVICES=0,2 python run_longbench_pred.py --compression_method H2O --sink_size 0 --former_size 128 --recent_size 128 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#python run_longbench_eval.py --compression_method H2O  --sink_size 4 --former_size 126 --recent_size 126 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'

#
#CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=4,0,2 python run_longbench_pred.py --compression_method MyAlg --redo_pe --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 1.0 --max_seq_len 640 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=4,0,2 python run_longbench_pred.py --compression_method MyAlg --redo_pe --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.95 --max_seq_len 640 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=4,0,2 python run_longbench_pred.py --compression_method MyAlg --redo_pe --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.9 --max_seq_len 640 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=4,0,2 python run_longbench_pred.py --compression_method MyAlg --redo_pe --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.8 --max_seq_len 640 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 1.0 --max_seq_len 640 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.95 --max_seq_len 640 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.9 --max_seq_len 640 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.8 --max_seq_len 640 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#
#CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=4,0,2 python run_longbench_pred.py --compression_method MyAlg --redo_pe --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 1.0 --max_seq_len 896 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=4,0,2 python run_longbench_pred.py --compression_method MyAlg --redo_pe --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.95 --max_seq_len 896 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=4,0,2 python run_longbench_pred.py --compression_method MyAlg --redo_pe --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.9 --max_seq_len 896 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=4,0,2 python run_longbench_pred.py --compression_method MyAlg --redo_pe --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.8 --max_seq_len 896 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 1.0 --max_seq_len 896 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.95 --max_seq_len 896 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.9 --max_seq_len 896 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.8 --max_seq_len 896 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#
#CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=0,2 python run_longbench_pred.py --compression_method MyAlg --redo_pe --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 1.0 --max_seq_len 256 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
##CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=4,0,2 python run_longbench_pred.py --compression_method MyAlg --redo_pe --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.95 --max_seq_len 256 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=0,2 python run_longbench_pred.py --compression_method MyAlg --redo_pe --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.9 --max_seq_len 256 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=0,2 python run_longbench_pred.py --compression_method MyAlg --redo_pe --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.8 --max_seq_len 256 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 1.0 --max_seq_len 256 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
##python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.95 --max_seq_len 256 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.9 --max_seq_len 256 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.8 --max_seq_len 256 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'

#CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=4,0,2 python run_longbench_pred.py --compression_method MyAlg --redo_pe --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 1.0 --max_seq_len 1536 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=4,0,2 python run_longbench_pred.py --compression_method MyAlg --redo_pe --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.95 --max_seq_len 1536 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=4,0,2 python run_longbench_pred.py --compression_method MyAlg --redo_pe --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.9 --max_seq_len 1536 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=4,0,2 python run_longbench_pred.py --compression_method MyAlg --redo_pe --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.8 --max_seq_len 1536 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 1.0 --max_seq_len 1536 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.95 --max_seq_len 1536 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.9 --max_seq_len 1536 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.8 --max_seq_len 1536 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'



#CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=4,0,2 python run_longbench_pred.py --compression_method MyAlg --redo_pe --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 1.0 --max_seq_len 4096 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=4,0,2 python run_longbench_pred.py --compression_method MyAlg --redo_pe  --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.9 --max_seq_len 4096 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=4,0,2 python run_longbench_pred.py --compression_method MyAlg --redo_pe  --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.8 --max_seq_len 4096 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=4,0,2 python run_longbench_pred.py --compression_method MyAlg --redo_pe  --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.7 --max_seq_len 4096 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=4,0,2 python run_longbench_pred.py --compression_method MyAlg --redo_pe  --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.6 --max_seq_len 4096 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=4,0,2 python run_longbench_pred.py --compression_method MyAlg --redo_pe  --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.0 --max_seq_len 4096 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#
#CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=4,0,2 python run_longbench_pred.py --compression_method H2O --redo_pe --sink_size 4 --former_size 126 --recent_size 126 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=4,0,2 python run_longbench_pred.py --compression_method H2O --sink_size 4 --former_size 126 --recent_size 126 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'


## MyAlg ratio test
#CUDA_VISIBLE_DEVICES=4,0,2 python run_longbench_pred.py --compression_method MyAlg --redo_pe --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 1.0 --max_seq_len 640 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 1.0 --max_seq_len 640 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#CUDA_VISIBLE_DEVICES=4,0,2 python run_longbench_pred.py --compression_method MyAlg --redo_pe  --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 1.0 --max_seq_len 896 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 1.0 --max_seq_len 896 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#CUDA_VISIBLE_DEVICES=4,0,2 python run_longbench_pred.py --compression_method MyAlg --redo_pe  --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 1.0 --max_seq_len 1536 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 1.0 --max_seq_len 1536 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#
#CUDA_VISIBLE_DEVICES=4,0,2 python run_longbench_pred.py --compression_method MyAlg --redo_pe --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.9 --max_seq_len 640 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.9 --max_seq_len 640 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#CUDA_VISIBLE_DEVICES=4,0,2 python run_longbench_pred.py --compression_method MyAlg --redo_pe  --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.9 --max_seq_len 896 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.9 --max_seq_len 896 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#CUDA_VISIBLE_DEVICES=4,0,2 python run_longbench_pred.py --compression_method MyAlg --redo_pe  --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.9 --max_seq_len 1536 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.9 --max_seq_len 1536 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'

## MyAlg
#CUDA_VISIBLE_DEVICES=4,0,2 python run_longbench_pred.py --compression_method MyAlg --redo_pe --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 1.0 --max_seq_len 4096 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 1.0 --max_seq_len 4096 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#CUDA_VISIBLE_DEVICES=4,0,2 python run_longbench_pred.py --compression_method MyAlg --redo_pe  --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.9 --max_seq_len 4096 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.9 --max_seq_len 4096 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#CUDA_VISIBLE_DEVICES=4,0,2 python run_longbench_pred.py --compression_method MyAlg --redo_pe  --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.8 --max_seq_len 4096 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.8 --max_seq_len 4096 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#CUDA_VISIBLE_DEVICES=4,0,2 python run_longbench_pred.py --compression_method MyAlg --redo_pe  --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.7 --max_seq_len 4096 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.7 --max_seq_len 4096 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#CUDA_VISIBLE_DEVICES=4,0,2 python run_longbench_pred.py --compression_method MyAl --redo_pe  --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.6 --max_seq_len 4096 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.6 --max_seq_len 4096 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#
## MyAlg with Sink
#CUDA_VISIBLE_DEVICES=4,0,2 python run_longbench_pred.py --compression_method MyAlg --redo_pe  --sink_size 4 --former_size 126 --recent_size 126 --sim_thrd 1.0 --max_seq_len 4096 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#python run_longbench_eval.py --compression_method MyAlg  --sink_size 4 --former_size 126 --recent_size 126 --sim_thrd 1.0 --max_seq_len 4096 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#CUDA_VISIBLE_DEVICES=4,0,2 python run_longbench_pred.py --compression_method MyAlg --redo_pe  --sink_size 4 --former_size 126 --recent_size 126 --sim_thrd 0.9 --max_seq_len 4096 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#python run_longbench_eval.py --compression_method MyAlg  --sink_size 4 --former_size 126 --recent_size 126 --sim_thrd 0.9 --max_seq_len 4096 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#CUDA_VISIBLE_DEVICES=4,0,2 python run_longbench_pred.py --compression_method MyAlg --redo_pe  --sink_size 4 --former_size 126 --recent_size 126 --sim_thrd 0.8 --max_seq_len 4096 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#python run_longbench_eval.py --compression_method MyAlg  --sink_size 4 --former_size 126 --recent_size 126 --sim_thrd 0.8 --max_seq_len 4096 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#CUDA_VISIBLE_DEVICES=4,0,2 python run_longbench_pred.py --compression_method MyAlg --redo_pe  --sink_size 4 --former_size 126 --recent_size 126 --sim_thrd 0.7 --max_seq_len 4096 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#python run_longbench_eval.py --compression_method MyAlg  --sink_size 4 --former_size 126 --recent_size 126 --sim_thrd 0.7 --max_seq_len 4096 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#CUDA_VISIBLE_DEVICES=4,0,2 python run_longbench_pred.py --compression_method MyAlg --redo_pe  --sink_size 4 --former_size 126 --recent_size 126 --sim_thrd 0.6 --max_seq_len 4096 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#python run_longbench_eval.py --compression_method MyAlg  --sink_size 4 --former_size 126 --recent_size 126 --sim_thrd 0.6 --max_seq_len 4096 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#

#echo '' > lb_log.txt
#for i in {1..5}
#do
#  for j in {1..5}
#  do
#    echo "pred $i - $j" >> lb_log.txt
#    CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=0,2 python run_longbench_pred.py --compression_method MyAlg \
#    --redo_pe --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.9 --max_seq_len 640 \
#    --k_merge_sel ${i} --v_merge_sel ${j} \
#    --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#
#    echo "eval $i - $j" >> lb_log.txt
#    python run_longbench_eval.py --compression_method MyAlg  \
#    --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.9 --max_seq_len 640 \
#    --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf' >> lb_log.txt
#
#  done
#done

#i=5
#j=5
#CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=2,3,4 python run_longbench_pred.py --compression_method MyAlg \
#--redo_pe --sink_size 0 --former_size 512 --recent_size 128 --sim_thrd 1 --max_seq_len 640 \
#--k_merge_sel ${i} --v_merge_sel ${j}  --class_sel 1 \
#--model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#echo "upper bound 0+512+128 thrd1, class_sel 1" >> lb_log.txt
#python run_longbench_eval.py --compression_method MyAlg  \
#--sink_size 0 --former_size 512 --recent_size 128 --sim_thrd 1 --max_seq_len 640 \
#--model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf' >> lb_log.txt
#
#CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=2,3,4 python run_longbench_pred.py --compression_method MyAlg \
#--redo_pe --sink_size 0 --former_size 512 --recent_size 128 --sim_thrd 1 --max_seq_len 640 \
#--k_merge_sel ${i} --v_merge_sel ${j} --class_sel 1 \
#--model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#echo "upper bound 0+512+128 thrd1, class_sel 1" >> lb_log.txt
#python run_longbench_eval.py --compression_method MyAlg  \
#--sink_size 0 --former_size 512 --recent_size 128 --sim_thrd 1 --max_seq_len 640 \
#--model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf' >> lb_log.txt
#
#CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=2,3,4 python run_longbench_pred.py --compression_method MyAlg \
#--redo_pe --sink_size 0 --former_size 512 --recent_size 128 --sim_thrd 1 --max_seq_len 640 \
#--k_merge_sel ${i} --v_merge_sel ${j} --class_sel 1 \
#--model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#echo "upper bound 0+512+128 thrd1, class_sel 1" >> lb_log.txt
#python run_longbench_eval.py --compression_method MyAlg  \
#--sink_size 0 --former_size 512 --recent_size 128 --sim_thrd 1 --max_seq_len 640 \
#--model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf' >> lb_log.txt



#CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=0,2 python run_longbench_pred.py --compression_method MyAlg \
#--redo_pe --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 1 --max_seq_len 640 \
#--k_merge_sel ${i} --v_merge_sel ${j} --class_sel 1 \
#--model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#echo "MyAlg3 0+128+128, thrd1, class_sel 1" >> lb_log.txt
#python run_longbench_eval.py --compression_method MyAlg  \
#--sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 1 --max_seq_len 640 \
#--model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf' >> lb_log.txt
#
#CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=0,2 python run_longbench_pred.py --compression_method MyAlg \
#--redo_pe --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 1 --max_seq_len 640 \
#--k_merge_sel ${i} --v_merge_sel ${j} --class_sel 1 \
#--model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#echo "MyAlg3 0+128+128, thrd1, class_sel 1" >> lb_log.txt
#python run_longbench_eval.py --compression_method MyAlg  \
#--sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 1 --max_seq_len 640 \
#--model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf' >> lb_log.txt
#
#CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=0,2 python run_longbench_pred.py --compression_method MyAlg \
#--redo_pe --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 1 --max_seq_len 640 \
#--k_merge_sel ${i} --v_merge_sel ${j} --class_sel 1 \
#--model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#echo "MyAlg3 0+128+128, thrd1, class_sel 1" >> lb_log.txt
#python run_longbench_eval.py --compression_method MyAlg  \
#--sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 1 --max_seq_len 640 \
#--model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf' >> lb_log.txt




#CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=0,2 python run_longbench_pred.py --compression_method MyAlg \
#--redo_pe --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.9 --max_seq_len 640 \
#--k_merge_sel ${i} --v_merge_sel ${j} --class_sel 1 \
#--model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#echo "MyAlg3 0+128+128, thrd0.9, class_sel 1" >> lb_log.txt
#python run_longbench_eval.py --compression_method MyAlg  \
#--sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.9 --max_seq_len 640 \
#--model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf' >> lb_log.txt
#
#CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=0,2 python run_longbench_pred.py --compression_method MyAlg \
#--redo_pe --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.9 --max_seq_len 640 \
#--k_merge_sel ${i} --v_merge_sel ${j} --class_sel 1 \
#--model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#echo "MyAlg3 0+128+128, thrd0.9, class_sel 1" >> lb_log.txt
#python run_longbench_eval.py --compression_method MyAlg  \
#--sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.9 --max_seq_len 640 \
#--model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf' >> lb_log.txt
#
#CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=0,2 python run_longbench_pred.py --compression_method MyAlg \
#--redo_pe --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.9 --max_seq_len 640 \
#--k_merge_sel ${i} --v_merge_sel ${j} --class_sel 1 \
#--model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#echo "MyAlg3 0+128+128, thrd0.9, class_sel 1" >> lb_log.txt
#python run_longbench_eval.py --compression_method MyAlg  \
#--sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.9 --max_seq_len 640 \
#--model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf' >> lb_log.txt


#CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=0,2 python run_longbench_pred.py --compression_method MyAlg --redo_pe --sink_size 0 --former_size 512 --recent_size 128 --sim_thrd 1 --max_seq_len 640 --k_merge_sel 5 --v_merge_sel 5 --class_sel 1 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#echo "0+512+128, thrd 1, class_sel 1" >> lb_log.txt
#python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 512 --recent_size 128 --sim_thrd 1 --max_seq_len 640 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf' >> lb_log.txt

#CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=2,3,4 python run_longbench_pred.py --compression_method MyAlg --redo_pe --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.9 --max_seq_len 640 --k_merge_sel 5 --v_merge_sel 5 --class_sel 5 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#echo "0+512+128, thrd 1, class_sel 5" >> lb_log.txt
#python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 128 --recent_size 128 --sim_thrd 0.9 --max_seq_len 640 --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf' >> lb_log.txt

#CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=0,2 python run_longbench_pred.py --compression_method MyAlg \
#  --redo_pe --sink_size 0 --former_size 128 --recent_size 128 \
#  --sim_thrd 2 --max_seq_len 640 --k_merge_sel 5 --v_merge_sel 5 --class_sel 1 \
#  --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#echo "0+128+128, thrd 2, class_sel 1" >> lb_log.txt
#python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 128 --recent_size 128 \
#  --sim_thrd 2 --max_seq_len 640 --k_merge_sel 5 --v_merge_sel 5 --class_sel 1 \
#  --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf' >> lb_log.txt
#
#CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=0,2 python run_longbench_pred.py --compression_method MyAlg \
#  --redo_pe --sink_size 0 --former_size 64 --recent_size 128 \
#  --sim_thrd 2 --max_seq_len 640 --k_merge_sel 5 --v_merge_sel 5 --class_sel 1 \
#  --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#echo "0+64+128, thrd 2, class_sel 1" >> lb_log.txt
#python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 64 --recent_size 128 \
#  --sim_thrd 2 --max_seq_len 640 --k_merge_sel 5 --v_merge_sel 5 --class_sel 1 \
#  --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf' >> lb_log.txt
#
#CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=0,2 python run_longbench_pred.py --compression_method MyAlg \
#  --redo_pe --sink_size 0 --former_size 64 --recent_size 128 \
#  --sim_thrd 2 --max_seq_len 640 --k_merge_sel 5 --v_merge_sel 5 --class_sel 3 \
#  --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#echo "0+64+128, thrd 2, class_sel 3" >> lb_log.txt
#python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 64 --recent_size 128 \
#  --sim_thrd 2 --max_seq_len 640 --k_merge_sel 5 --v_merge_sel 5 --class_sel 3 \
#  --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf' >> lb_log.txt
#
#CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=0,2 python run_longbench_pred.py --compression_method MyAlg \
#  --redo_pe --sink_size 0 --former_size 64 --recent_size 128 \
#  --sim_thrd 2 --max_seq_len 640 --k_merge_sel 5 --v_merge_sel 5 --class_sel 4 \
#  --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#echo "0+64+128, thrd 2, class_sel 4" >> lb_log.txt
#python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 64 --recent_size 128 \
#  --sim_thrd 2 --max_seq_len 640 --k_merge_sel 5 --v_merge_sel 5 --class_sel 4 \
#  --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf' >> lb_log.txt
#
#
#
#CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=0,2 python run_longbench_pred.py --compression_method MyAlg \
#  --redo_pe --sink_size 0 --former_size 128 --recent_size 128 \
#  --sim_thrd 0.9 --max_seq_len 640 --k_merge_sel 5 --v_merge_sel 5 --class_sel 1 --protect_size 32 \
#  --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#echo "0+128+128, thrd 0.9, class_sel 1, protect 32" >> lb_log.txt
#python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 128 --recent_size 128 \
#  --sim_thrd 0.9 --max_seq_len 640 --k_merge_sel 5 --v_merge_sel 5 --class_sel 1 \
#  --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf' >> lb_log.txt
#
#CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=0,2 python run_longbench_pred.py --compression_method MyAlg \
#  --redo_pe --sink_size 0 --former_size 128 --recent_size 128 \
#  --sim_thrd 0.9 --max_seq_len 640 --k_merge_sel 5 --v_merge_sel 5 --class_sel 1 --protect_size 64 \
#  --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#echo "0+128+128, thrd 0.9, class_sel 1, protect 64" >> lb_log.txt
#python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 128 --recent_size 128 \
#  --sim_thrd 0.9 --max_seq_len 640 --k_merge_sel 5 --v_merge_sel 5 --class_sel 1 \
#  --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf' >> lb_log.txt
#
#CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=0,2 python run_longbench_pred.py --compression_method MyAlg \
#  --redo_pe --sink_size 0 --former_size 128 --recent_size 128 \
#  --sim_thrd 0.9 --max_seq_len 640 --k_merge_sel 5 --v_merge_sel 5 --class_sel 1 --protect_size 96 \
#  --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#echo "0+128+128, thrd 0.9, class_sel 1, protect 96" >> lb_log.txt
#python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 128 --recent_size 128 \
#  --sim_thrd 0.9 --max_seq_len 640 --k_merge_sel 5 --v_merge_sel 5 --class_sel 1 \
#  --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf' >> lb_log.txt
#
#CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=0,2 python run_longbench_pred.py --compression_method MyAlg \
#  --redo_pe --sink_size 0 --former_size 128 --recent_size 128 \
#  --sim_thrd 0.9 --max_seq_len 640 --k_merge_sel 5 --v_merge_sel 5 --class_sel 1 --protect_size 16 \
#  --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#echo "0+128+128, thrd 0.9, class_sel 1, protect 16" >> lb_log.txt
#python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 128 --recent_size 128 \
#  --sim_thrd 0.9 --max_seq_len 640 --k_merge_sel 5 --v_merge_sel 5 --class_sel 1 \
#  --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf' >> lb_log.txt


################################### TEST 1: only merge k, v only prune ###########################################
# 5x3
#for thrd in 0.95 0.85 0.8 0.75 0.7 0.65 0.6 0.0; do
#  CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=0,2 python run_longbench_pred.py --compression_method MyAlg \
#    --redo_pe --sink_size 0 --former_size 128 --recent_size 128 \
#    --sim_thrd ${thrd} --max_seq_len 640 --k_merge_sel 5 --v_merge_sel 5 --class_sel 3 \
#    --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf' --v_only_prune
#  echo "0+128+128, thrd $thrd, class_sel 3, k_merge_sel 5" >> lb_log.txt
#  python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 128 --recent_size 128 \
#    --sim_thrd ${thrd} --max_seq_len 640 --k_merge_sel 5 --v_merge_sel 5 --class_sel 3 \
#    --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf' >> lb_log.txt
#done

## 5x3, recent_win 16, protect_size 64
#for thrd in 2.0 0.95 0.9 0.85 0.8 0.75 0.7 0.65 0.6 0.0; do
#  CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=0,2 python run_longbench_pred.py --compression_method MyAlg \
#    --redo_pe --sink_size 0 --former_size 128 --recent_size 128 \
#    --sim_thrd ${thrd} --max_seq_len 640 --k_merge_sel 5 --v_merge_sel 5 --class_sel 3 \
#    --recent_win 16 --protect_size 64 \
#    --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf' --v_only_prune
#  echo "0+128+128, thrd $thrd, class_sel 3, k_merge_sel 5" >> lb_log.txt
#  python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 128 --recent_size 128 \
#    --sim_thrd ${thrd} --max_seq_len 640 --k_merge_sel 5 --v_merge_sel 5 --class_sel 3 \
#    --recent_win 16  --protect_size 64 \
#    --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf' >> lb_log.txt
#done
#
## 5x3, recent_win 16
#for thrd in 2.0 0.95 0.9 0.85 0.8 0.75 0.7 0.65 0.6 0.0; do
#  CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=0,2 python run_longbench_pred.py --compression_method MyAlg \
#    --redo_pe --sink_size 0 --former_size 128 --recent_size 128 \
#    --sim_thrd ${thrd} --max_seq_len 640 --k_merge_sel 5 --v_merge_sel 5 --class_sel 3 \
#    --recent_win 16 \
#    --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf' --v_only_prune
#  echo "0+128+128, thrd $thrd, class_sel 3, k_merge_sel 5" >> lb_log.txt
#  python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 128 --recent_size 128 \
#    --sim_thrd ${thrd} --max_seq_len 640 --k_merge_sel 5 --v_merge_sel 5 --class_sel 3 \
#    --recent_win 16 \
#    --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf' >> lb_log.txt
#done
#
## 以上测完后，修改为测k_sim的

## 2024/8/8晚, 在W3上测试
## no layer_alloc, protect 48/80, thrd 0.8/0.85/0.9
#protect_size=48
#for recent_win in 16; do
#  for thrd in 0.9 0.85 0.8; do
#    CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=0,2 python run_longbench_pred.py --compression_method MyAlg \
#      --redo_pe --sink_size 0 --former_size 128 --recent_size 128 \
#      --sim_thrd ${thrd} --max_seq_len 896 --k_merge_sel 1 --v_merge_sel 3 --class_sel 3 \
#      --recent_win ${recent_win} --protect_size ${protect_size} \
#      --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#    echo "0+128+128, thrd $thrd, 133, recent_win $recent_win, protect $protect_size" >> lb_log.txt
#    python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 128 --recent_size 128 \
#      --sim_thrd ${thrd} --max_seq_len 896 --k_merge_sel 1 --v_merge_sel 3 --class_sel 3 \
#      --recent_win ${recent_win} --protect_size ${protect_size} \
#      --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf' >> lb_log.txt
#  done
#done
#
#
#protect_size=80
#for recent_win in 16; do
#  for thrd in 0.9 0.85 0.8; do
#    CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=0,2 python run_longbench_pred.py --compression_method MyAlg \
#      --redo_pe --sink_size 0 --former_size 128 --recent_size 128 \
#      --sim_thrd ${thrd} --max_seq_len 896 --k_merge_sel 1 --v_merge_sel 3 --class_sel 3 \
#      --recent_win ${recent_win} --protect_size ${protect_size} \
#      --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
#    echo "0+128+128, thrd $thrd, 133, recent_win $recent_win, protect $protect_size" >> lb_log.txt
#    python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 128 --recent_size 128 \
#      --sim_thrd ${thrd} --max_seq_len 896 --k_merge_sel 1 --v_merge_sel 3 --class_sel 3 \
#      --recent_win ${recent_win} --protect_size ${protect_size} \
#      --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf' >> lb_log.txt
#  done
#done

# layer_alloc
# recent_win16, protect64, thrd 0.8/0.85/0.9
protect_size=64 # 50%
for recent_win in 16; do
  for thrd in 0.9 0.85 0.8; do
    CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=0,2 python run_longbench_pred.py --compression_method MyAlg \
      --redo_pe --sink_size 0 --former_size 128 --recent_size 128 \
      --sim_thrd ${thrd} --max_seq_len 896 --k_merge_sel 1 --v_merge_sel 3 --class_sel 3 \
      --recent_win ${recent_win} --protect_size ${protect_size} --layer_alloc \
      --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
    echo "0+128+128, thrd $thrd, 133, recent_win $recent_win, protect $protect_size, layer_alloc" >> lb_log.txt
    python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 128 --recent_size 128 \
      --sim_thrd ${thrd} --max_seq_len 896 --k_merge_sel 1 --v_merge_sel 3 --class_sel 3 \
      --recent_win ${recent_win} --protect_size ${protect_size} \
      --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf' >> lb_log.txt
  done
done

protect_size=32 # 25%
for recent_win in 16; do
  for thrd in 0.9 0.85 0.8; do
    CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=0,2 python run_longbench_pred.py --compression_method MyAlg \
      --redo_pe --sink_size 0 --former_size 128 --recent_size 128 \
      --sim_thrd ${thrd} --max_seq_len 896 --k_merge_sel 1 --v_merge_sel 3 --class_sel 3 \
      --recent_win ${recent_win} --protect_size ${protect_size} --layer_alloc \
      --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
    echo "0+128+128, thrd $thrd, 133, recent_win $recent_win, protect $protect_size, layer_alloc" >> lb_log.txt
    python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 128 --recent_size 128 \
      --sim_thrd ${thrd} --max_seq_len 896 --k_merge_sel 1 --v_merge_sel 3 --class_sel 3 \
      --recent_win ${recent_win} --protect_size ${protect_size} \
      --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf' >> lb_log.txt
  done
done

protect_size=48 # 37.5%
for recent_win in 16; do
  for thrd in 0.9 0.85 0.8; do
    CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=0,2 python run_longbench_pred.py --compression_method MyAlg \
      --redo_pe --sink_size 0 --former_size 128 --recent_size 128 \
      --sim_thrd ${thrd} --max_seq_len 896 --k_merge_sel 1 --v_merge_sel 3 --class_sel 3 \
      --recent_win ${recent_win} --protect_size ${protect_size} --layer_alloc \
      --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
    echo "0+128+128, thrd $thrd, 133, recent_win $recent_win, protect $protect_size" >> lb_log.txt
    python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 128 --recent_size 128 \
      --sim_thrd ${thrd} --max_seq_len 896 --k_merge_sel 1 --v_merge_sel 3 --class_sel 3 \
      --recent_win ${recent_win} --protect_size ${protect_size} \
      --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf' >> lb_log.txt
  done
done

protect_size=80 # 62.5%
for recent_win in 16; do
  for thrd in 0.9 0.85 0.8; do
    CUDA_LAUNCH_BLOCKING=1 CUDA_VISIBLE_DEVICES=0,2 python run_longbench_pred.py --compression_method MyAlg \
      --redo_pe --sink_size 0 --former_size 128 --recent_size 128 \
      --sim_thrd ${thrd} --max_seq_len 896 --k_merge_sel 1 --v_merge_sel 3 --class_sel 3 \
      --recent_win ${recent_win} --protect_size ${protect_size} --layer_alloc \
      --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf'
    echo "0+128+128, thrd $thrd, 133, recent_win $recent_win, protect $protect_size" >> lb_log.txt
    python run_longbench_eval.py --compression_method MyAlg  --sink_size 0 --former_size 128 --recent_size 128 \
      --sim_thrd ${thrd} --max_seq_len 896 --k_merge_sel 1 --v_merge_sel 3 --class_sel 3 \
      --recent_win ${recent_win} --protect_size ${protect_size} \
      --model_name_or_path '/home/yxli/.cache/huggingface/hub/Llama-2-7b-chat-hf' >> lb_log.txt
  done
done
