from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class HypergraphLayer(nn.Module):
    """单层超图消息传递。
    
    数据流：
        1. participation_1 = softmax(node @ hyperedge.T)
        2. hyperedge_new = 加权平均(participation_1, node) → edge_proj
        3. participation_2 = softmax(node @ hyperedge_new.T)  ← 重新计算！
        4. node_new = participation_2 @ hyperedge_new → node_proj
    """

    def __init__(self, embed_dim: int) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        
        # 消息传递的变换层
        self.edge_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.node_proj = nn.Linear(embed_dim, embed_dim, bias=False)

    def forward(
        self, 
        node_emb: torch.Tensor,      # (num_genes, embed_dim)
        hyperedge_emb: torch.Tensor  # (num_hyperedges, embed_dim)
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        输入:
            node_emb: (N, D)  
            hyperedge_emb: (K, D)
        
        输出: 
            participation: (N, K) 最终的归属矩阵
            hyperedge_new: (K, D) 更新后的超边 embedding
            node_new: (N, D) 更新后的节点 embedding
        """
        # ===== Step 1: 计算 participation（用于聚合节点到超边） =====
        logits_1 = node_emb @ hyperedge_emb.T  # (N, K)
        participation_1 = F.softmax(logits_1, dim=1)
        
        # ===== Step 2: 节点 → 超边（加权平均） =====
        weight_sum = participation_1.sum(dim=0, keepdim=True).T + 1e-8  # (K, 1)
        hyperedge_new = (participation_1.T @ node_emb) / weight_sum  # (K, D)
        hyperedge_new = self.edge_proj(hyperedge_new)
        
        # ===== Step 3: 重新计算 participation（hyperedge 已更新） =====
        logits_2 = node_emb @ hyperedge_new.T  # (N, K)
        participation_2 = F.softmax(logits_2, dim=1)  
        
        # ===== Step 4: 超边 → 节点 =====
        node_new = participation_2 @ hyperedge_new  # (N, D)
        node_new = self.node_proj(node_new)
        
        return participation_2, hyperedge_new, node_new
