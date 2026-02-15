Input: gene * embedding
Output: gene * gene relationship

3 types operator:
raw: emb_g(a) times emb_g(b)
maxpooling: max{emb_g(a)(i), emb_g(b)(i)} i=num_heads
minpooling: ...

2 parameters:
num_heads
sub_embs: the emb nums one head operate

"""
Input: gene embeddings (N, D)
Output: gene-gene relationship matrix (N, N)

3 types of operators:
- raw: Returns (num_heads, N, N) tensor of cosine similarities, 
       each head computed on a randomly sampled subspace
- maxpooling: max_{h=1}^{num_heads} cosine_sim(gene_a[dims_h], gene_b[dims_h])
              取多个子空间相似度的最大值
- minpooling: argmin_{h=1}^{num_heads} |cosine_sim(gene_a[dims_h], gene_b[dims_h])|
              取多个子空间中绝对值最小的相似度（最接近0，表示最不相关）

2 parameters:
- num_heads: number of subspace views to sample
- dim_per_head: number of dimensions sampled for each subspace
"""