import torch

from block_sparse_flash_attention import block_sparse_attention

BATCH = 4
N_HEADS = 32
N_CTX = 500
D_HEAD = 128

query = torch.rand((BATCH, N_HEADS, N_CTX, D_HEAD), dtype=torch.bfloat16).to('cuda')
key = torch.rand((BATCH, N_HEADS, N_CTX, D_HEAD), dtype=torch.bfloat16).to('cuda')
value = torch.rand((BATCH, N_HEADS, N_CTX, D_HEAD), dtype=torch.bfloat16).to('cuda')

output = block_sparse_attention(query, key, value, top_k=128, block_size_M=64, block_size_N=64)
# print(output.shape)

