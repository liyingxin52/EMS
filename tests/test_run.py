import torch

# ailab_gpu_usage
# 运行命令
# sbatch -N 1 --gres=gpu:4 -p vip_gpu_ailab -A ai4bio ./train.sh
# sbatch -N 1 --gres=gpu:4 -p vip_gpu_ailab -A ai4multi ./train.sh
# sbatch -N 2 --gres=gpu:4 --qos=gpugpu -p vip_gpu_ailab -A ai4bio ./train.sh
# sbatch -N 2 --gres=gpu:4 --qos=gpugpu -p vip_gpu_ailab -A ai4multi ./train.sh
# 查看运行脚本
# tail -f slurm-
# 查看gpu情况
# watch parajobs
# squeue
# scancel 

flag = torch.cuda.is_available()

if flag:
    print("CUDA可使用")
else:
    print("CUDA不可用")

ngpu= 1
# Decide which device we want to run on
device = torch.device("cuda:0" if (torch.cuda.is_available() and ngpu > 0) else "cpu")
print("驱动为：",device)
print("GPU型号： ",torch.cuda.get_device_name(0))

# sbatch -N 1 --gres=gpu:4 -p vip_gpu_ailab -A ai4bio ./train.sh