import torch
import torch.nn.functional as F

def dropout_mask(mask, dropout_rate=0.5):
    """
    对mask进行dropout，随机保留一定比例的True值
    
    Args:
        mask: torch.BoolTensor, 输入掩码
        dropout_rate: float, 要丢弃的比例 (0-1之间)
    
    Returns:
        torch.BoolTensor, dropout后的掩码
    """
    if dropout_rate <= 0:
        return mask
    if dropout_rate >= 1:
        return torch.zeros_like(mask, dtype=torch.bool)
    
    # 生成随机掩码，保留 (1 - dropout_rate) 的True值
    keep_mask = torch.rand(mask.shape) > dropout_rate
    return mask & keep_mask


def calculate_subspace_similarity(gene_emb, num_heads=2, mode='raw', dim_per_head = 12, random_seed=None):
    """
    计算基于子空间的相似度矩阵。
    使用随机采样的维度子集，而非固定顺序切分。
    
    Args:
        gene_emb: (N, D) 基因 embedding
        num_heads: 采样几个子空间
        mode: 
            'pos'  -> 同 'eval', 返回 Max Pooling 结果
            'neg'  -> 返回 Min Pooling 结果
            'raw'  -> 返回未聚合的 (Heads, N, N) 相似度张量
        random_seed: 随机种子（可选，用于复现）
            
    Returns:
        similarity_matrix: (N, N) 或者 (Heads, N, N) 取决于 mode
    """
    N, D = gene_emb.shape
    
    # 每个 head 采样的维度数量（可以调整，这里取一半）
    dim_per_head = dim_per_head
    
    # 随机采样 num_heads 组维度索引
    if random_seed is not None:
        torch.manual_seed(random_seed)
    
    # 存储每个 head 的相似度矩阵
    sim_heads_list = []
    
    for _ in range(num_heads):
        sampled_dims = torch.randperm(D)[:dim_per_head]
        
        # 提取子空间 embedding
        gene_emb_sub = gene_emb[:, sampled_dims]  # (N, dim_per_head)
        
        # 归一化
        gene_emb_norm = F.normalize(gene_emb_sub, p=2, dim=1)
        
        # 计算相似度矩阵
        sim_matrix = gene_emb_norm @ gene_emb_norm.T  # (N, N)
        sim_heads_list.append(sim_matrix)
    
    # Stack 成 (Heads, N, N)
    sim_heads = torch.stack(sim_heads_list, dim=0)
    
    if mode == 'raw':
        return sim_heads
        
    if mode in 'pos':
        # Max Pooling: (N, N)
        sim_agg, _ = torch.max(sim_heads, dim=0)
        return sim_agg
        
    if mode == 'neg':
        # 一步找到绝对值最小的元素（沿dim=0），无需手动argmin+gather
        abs_sim = torch.abs(sim_heads)
        _, min_abs_idx = torch.min(abs_sim, dim=0)
        sim_agg = sim_heads[min_abs_idx, torch.arange(sim_heads.shape[1])]  # 直接索引取值
        return sim_agg
        
    raise ValueError(f"Unknown mode: {mode}")


def calculate_subspace_similarity_orthogonal_heads(gene_emb, mode='raw', dim_per_head=12, random_seed=None):
    """
    正交双头版本：
    - 固定使用 2 个 head
    - 两个 head 的维度集合互不重叠（在标准基下可视为正交子空间）

    Args:
        gene_emb: (N, D) 基因 embedding
        mode:
            'pos' -> 返回 Max Pooling 结果
            'neg' -> 返回按绝对值最小聚合的结果
            'raw' -> 返回 (2, N, N) 相似度张量
        dim_per_head: 每个 head 采样的维度数
        random_seed: 随机种子（可选，用于复现）
    """
    _, D = gene_emb.shape
    if 2 * dim_per_head > D:
        raise ValueError(
            f"Need D >= 2 * dim_per_head for orthogonal heads, got D={D}, dim_per_head={dim_per_head}"
        )

    device = gene_emb.device
    if random_seed is not None:
        generator = torch.Generator(device=device)
        generator.manual_seed(random_seed)
        perm = torch.randperm(D, generator=generator, device=device)
    else:
        perm = torch.randperm(D, device=device)

    head1_dims = perm[:dim_per_head]
    head2_dims = perm[dim_per_head: 2 * dim_per_head]

    sim_heads_list = []
    for sampled_dims in (head1_dims, head2_dims):
        gene_emb_sub = gene_emb[:, sampled_dims]
        gene_emb_norm = F.normalize(gene_emb_sub, p=2, dim=1)
        sim_matrix = gene_emb_norm @ gene_emb_norm.T
        sim_heads_list.append(sim_matrix)

    sim_heads = torch.stack(sim_heads_list, dim=0)  # (2, N, N)

    if mode == 'raw':
        return sim_heads

    if mode == 'pos':
        sim_agg, _ = torch.max(sim_heads, dim=0)
        return sim_agg

    if mode == 'neg':
        abs_sim = torch.abs(sim_heads)
        min_abs_idx = torch.argmin(abs_sim, dim=0, keepdim=True)  # (1, N, N)
        sim_agg = torch.gather(sim_heads, dim=0, index=min_abs_idx).squeeze(0)
        return sim_agg

    raise ValueError(f"Unknown mode: {mode}")
