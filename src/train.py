import torch
import torch.nn as nn
import torch.nn.functional as F
from src.loss import (
    cme_reconstruction_loss,
    maxpool_partition_total_loss,
    weak_pos_neg_loss,
    inconsistent_pair_partition_separation_loss,
)
from src.hypergraph_layers import HypergraphLayer
import numpy as np
from src.utils import calculate_subspace_similarity

def train_embedding_maxpool(init_partition, init_hyperedge_emb, pos_mask, neg_mask,
                            epochs=200, lr=1e-1, device='cuda', alpha=0.1, num_heads=2,
                            margin=0.2, beta=1.0):
    """
    Subspace Max/Min-Pooling 训练函数 (双向约束版)。
    
    正样本: Max -> 1, Min -> > 0 (不能完全正交)
    负样本: Min -> 0, Max -> < 1 (不能完全相关)
    Partition约束: neg_mask中的基因对必须分配到不同超边
    """
    if isinstance(init_partition, np.ndarray):
        init_partition = torch.from_numpy(init_partition).float()
    if isinstance(init_hyperedge_emb, np.ndarray):
        init_hyperedge_emb = torch.from_numpy(init_hyperedge_emb).float()
    
    # 参数定义
    partition = nn.Parameter(init_partition.clone().detach().to(device))
    hyperedge_emb = nn.Parameter(init_hyperedge_emb.clone().detach().to(device))
    
    # 优化器
    optimizer = torch.optim.Adam([partition, hyperedge_emb], lr=lr)
    
    pos_mask = pos_mask.to(device)
    neg_mask = neg_mask.to(device)
    
    losses = []

    for epoch in range(epochs):
        optimizer.zero_grad()
        
        # 1. 基础 Embedding 计算（softmax）
        partition_used = F.softmax(partition, dim=1)  # (N, K)
        gene_emb = partition_used @ hyperedge_emb  # (N, D)
        
        # 2. 获取原始相似度 (Heads, N, N)
        # sim_heads = calculate_subspace_similarity(gene_emb, num_heads=num_heads, mode='raw')
        from src.utils import calculate_subspace_similarity_orthogonal_heads

        sim_heads = calculate_subspace_similarity_orthogonal_heads(
            gene_emb,
            mode='raw',
            dim_per_head=8,
            random_seed=42
        )


        # 3. 统一损失: CME双向约束 + 熵正则 + neg同超边惩罚
        loss, loss_items = maxpool_partition_total_loss(
            sim_heads=sim_heads,
            partition_soft=partition_used,
            pos_mask=pos_mask,
            neg_mask=neg_mask,
            alpha=alpha,
            beta=beta,
            margin=margin,
        )
        
        loss.backward()
        optimizer.step()
        
        losses.append(loss.item())
        
        if (epoch + 1) % 100 == 0 or epoch == 0:
            print(f"Epoch {epoch+1}/{epochs}, Loss: {loss.item():.4f}, "
                  f"Pos(max→1): {loss_items['loss_pos_max'].item():.4f}, "
                  f"Pos(min→target): {loss_items['loss_pos_min'].item():.4f}, "
                  f"Neg(min→0): {loss_items['loss_neg_min'].item():.4f}, "
                  f"Neg(max<1-m): {loss_items['loss_neg_max'].item():.4f}, "
                  f"Neg(同超边惩罚): {loss_items['loss_partition_neg_sep'].item():.4f}")

    # 返回结果
    with torch.no_grad():
        partition_final = F.softmax(partition, dim=1)
        gene_emb_final = partition_final @ hyperedge_emb
        
    return partition_final.detach(), hyperedge_emb.detach(), gene_emb_final.detach(), losses


def train_embedding_weakpos(
    init_partition,
    init_hyperedge_emb,
    pos_mask,
    neg_mask,
    epochs=200,
    lr=1e-2,
    device="cuda",
    pos_threshold=0.5,
    alpha=0.1,   # partition 熵正则
    beta=1.0,    # 监督关系不一致对 的同超边惩罚
    include_direct_neg_in_inconsistency=True,
    normalize_sim=False,
):
    if isinstance(init_partition, np.ndarray):
        init_partition = torch.from_numpy(init_partition).float()
    if isinstance(init_hyperedge_emb, np.ndarray):
        init_hyperedge_emb = torch.from_numpy(init_hyperedge_emb).float()

    partition = nn.Parameter(init_partition.clone().detach().to(device))
    hyperedge_emb = nn.Parameter(init_hyperedge_emb.clone().detach().to(device))

    pos_mask = pos_mask.to(device)
    neg_mask = neg_mask.to(device)

    optimizer = torch.optim.Adam([partition, hyperedge_emb], lr=lr)
    losses = []

    for epoch in range(epochs):
        optimizer.zero_grad()

        partition_used = F.softmax(partition, dim=1)
        # (N, D)
        gene_emb = partition_used @ hyperedge_emb

        # 单相似度矩阵 (N, N)
        if normalize_sim:
            gene_emb_norm = F.normalize(gene_emb, p=2, dim=-1)
            sim_matrix = gene_emb_norm @ gene_emb_norm.T
        else:
            sim_matrix = gene_emb @ gene_emb.T

        # 主损失：弱正 + 负到0
        loss_main, loss_items = weak_pos_neg_loss(
            sim_matrix=sim_matrix,
            pos_mask=pos_mask,
            neg_mask=neg_mask,
            pos_threshold=pos_threshold,
        )

        # 熵正则（鼓励每个基因归属更集中）
        entropy = -torch.sum(partition_used * torch.log(partition_used + 1e-8), dim=1)
        loss_entropy = entropy.mean()

        # 监督关系不一致的基因对在 partition 上分离（unknown 自动忽略）
        loss_partition_incons_sep, incons_mask = inconsistent_pair_partition_separation_loss(
            partition_soft=partition_used,
            pos_mask=pos_mask,
            neg_mask=neg_mask,
            include_direct_neg=include_direct_neg_in_inconsistency,
        )

        loss = loss_main + alpha * loss_entropy + beta * loss_partition_incons_sep
        loss.backward()
        optimizer.step()

        losses.append(loss.item())

        if (epoch + 1) % 100 == 0 or epoch == 0:
            print(
                f"Epoch {epoch+1}/{epochs}, Loss: {loss.item():.4f}, "
                f"Pos(>= {pos_threshold}): {loss_items['loss_pos'].item():.4f}, "
                f"Neg(->0): {loss_items['loss_neg'].item():.4f}, "
                f"NormSim: {normalize_sim}, "
                f"Entropy: {loss_entropy.item():.4f}, "
                f"InconsSep: {loss_partition_incons_sep.item():.4f}, "
                f"InconsPairs: {int(incons_mask.sum().item())}"
            )

    with torch.no_grad():
        partition_final = F.softmax(partition, dim=1)
        gene_emb_final = partition_final @ hyperedge_emb

    return partition_final.detach(), hyperedge_emb.detach(), gene_emb_final.detach(), losses

# src/train.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from src.loss import weak_pos_neg_loss, neg_pair_partition_separation_loss


def train_embedding_weakpos0(
    init_partition,
    init_hyperedge_emb,
    pos_mask,
    neg_mask,
    epochs=200,
    lr=1e-2,
    device="cuda",
    pos_threshold=0.5,
    alpha=0.1,   # partition 熵正则
    beta=1.0,    # neg 同超边惩罚
    normalize_sim=False,
):
    if isinstance(init_partition, np.ndarray):
        init_partition = torch.from_numpy(init_partition).float()
    if isinstance(init_hyperedge_emb, np.ndarray):
        init_hyperedge_emb = torch.from_numpy(init_hyperedge_emb).float()

    partition = nn.Parameter(init_partition.clone().detach().to(device))
    hyperedge_emb = nn.Parameter(init_hyperedge_emb.clone().detach().to(device))

    pos_mask = pos_mask.to(device)
    neg_mask = neg_mask.to(device)

    optimizer = torch.optim.Adam([partition, hyperedge_emb], lr=lr)
    losses = []

    for epoch in range(epochs):
        optimizer.zero_grad()

        # (N, K)
        partition_used = F.softmax(partition, dim=1)
        # (N, D)
        gene_emb = partition_used @ hyperedge_emb

        # 单相似度矩阵 (N, N)
        if normalize_sim:
            gene_emb_norm = F.normalize(gene_emb, p=2, dim=1)
            sim_matrix = gene_emb_norm @ gene_emb_norm.T
        else:
            sim_matrix = gene_emb @ gene_emb.T

        # 主损失：弱正 + 负到0
        loss_main, loss_items = weak_pos_neg_loss(
            sim_matrix=sim_matrix,
            pos_mask=pos_mask,
            neg_mask=neg_mask,
            pos_threshold=pos_threshold,
        )

        # 熵正则（鼓励每个基因归属更集中）
        entropy = -torch.sum(partition_used * torch.log(partition_used + 1e-8), dim=1)
        loss_entropy = entropy.mean()

        # neg 对在 partition 上分离
        loss_partition_neg_sep = neg_pair_partition_separation_loss(
            partition_soft=partition_used, neg_mask=neg_mask
        )

        loss = loss_main + alpha * loss_entropy + beta * loss_partition_neg_sep
        loss.backward()
        optimizer.step()

        losses.append(loss.item())

        if (epoch + 1) % 100 == 0 or epoch == 0:
            print(
                f"Epoch {epoch+1}/{epochs}, Loss: {loss.item():.4f}, "
                f"Pos(>= {pos_threshold}): {loss_items['loss_pos'].item():.4f}, "
                f"Neg(->0): {loss_items['loss_neg'].item():.4f}, "
                f"NormSim: {normalize_sim}, "
                f"Entropy: {loss_entropy.item():.4f}, "
                f"NegSep: {loss_partition_neg_sep.item():.4f}"
            )

    with torch.no_grad():
        partition_final = F.softmax(partition, dim=1)
        gene_emb_final = partition_final @ hyperedge_emb

    return partition_final.detach(), hyperedge_emb.detach(), gene_emb_final.detach(), losses
