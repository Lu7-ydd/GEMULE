import torch
import torch.nn.functional as F


def cme_reconstruction_loss(cme_pred, pos_mask, neg_mask):
    """MSE重建损失：正位置(pos_mask)目标=1，负位置(neg_mask)目标=0"""
    loss = pos_mask.float() * (cme_pred - 1) ** 2 + neg_mask.float() * cme_pred ** 2
    return loss.mean()


def weak_pos_neg_loss(
    sim_matrix: torch.Tensor,
    pos_mask: torch.Tensor,
    neg_mask: torch.Tensor,
    pos_threshold: float = 0.5,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """
    不使用多头机制，直接基于单个相似度矩阵计算:
    - 正监督: 弱约束，要求相似度不低于 pos_threshold
    - 负监督: 目标相似度为 0
    """
    pos_mask = pos_mask.bool()
    neg_mask = neg_mask.bool()

    pred_pos = sim_matrix[pos_mask]
    if pred_pos.numel() == 0:
        loss_pos = torch.zeros((), device=sim_matrix.device, dtype=sim_matrix.dtype)
    else:
        loss_pos = F.relu(pos_threshold - pred_pos).mean()

    pred_neg = sim_matrix[neg_mask]
    if pred_neg.numel() == 0:
        loss_neg = torch.zeros((), device=sim_matrix.device, dtype=sim_matrix.dtype)
    else:
        loss_neg = F.mse_loss(pred_neg, torch.zeros_like(pred_neg))

    loss_total = loss_pos + loss_neg
    loss_items = {
        "loss_pos": loss_pos,
        "loss_neg": loss_neg,
        "loss_total": loss_total,
    }
    return loss_total, loss_items


def maxpool_bidirectional_cme_loss(
    sim_heads: torch.Tensor,
    pos_mask: torch.Tensor,
    neg_mask: torch.Tensor,
    margin: float = 0.2,
    pos_min_target: float = 0.7,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """
    Subspace Max/Min-Pooling 双向约束损失:
    - Positive: max -> 1, min -> pos_min_target
    - Negative: min -> 0, max < (1 - margin)
    """
    pos_mask = pos_mask.bool()
    neg_mask = neg_mask.bool()

    sim_max, _ = torch.max(sim_heads, dim=0)
    sim_min, _ = torch.min(sim_heads, dim=0)

    pred_pos_max = sim_max[pos_mask]
    loss_pos_max = F.mse_loss(pred_pos_max, torch.ones_like(pred_pos_max))

    pred_pos_min = sim_min[pos_mask]
    loss_pos_min = F.mse_loss(pred_pos_min, torch.full_like(pred_pos_min, pos_min_target))

    pred_neg_min = sim_min[neg_mask]
    loss_neg_min = F.mse_loss(pred_neg_min, torch.zeros_like(pred_neg_min))

    pred_neg_max = sim_max[neg_mask]
    loss_neg_max = F.relu(pred_neg_max - (1 - margin)).mean()

    loss_cme = loss_pos_max + loss_pos_min + loss_neg_min + loss_neg_max
    # loss_cme = loss_pos_max + loss_neg_min + loss_neg_max
    loss_items = {
        "loss_pos_max": loss_pos_max,
        "loss_pos_min": loss_pos_min,
        "loss_neg_min": loss_neg_min,
        "loss_neg_max": loss_neg_max,
        "loss_cme": loss_cme,
    }
    return loss_cme, loss_items



def neg_pair_partition_separation_loss(
    partition_soft: torch.Tensor,
    neg_mask: torch.Tensor,
    power: float = 2.0,
) -> torch.Tensor:
    """
    对 neg_mask 中基因对的“同超边概率”进行惩罚。
    overlap_ij = sum_k p(i->k) * p(j->k)，值越大表示越倾向同超边。
    """
    neg_mask = neg_mask.bool()
    overlap = partition_soft @ partition_soft.T
    overlap_neg = overlap[neg_mask]
    if overlap_neg.numel() == 0:
        return torch.zeros((), device=partition_soft.device, dtype=partition_soft.dtype)
    return (overlap_neg ** power).mean()


def build_relation_inconsistency_mask(
    pos_mask: torch.Tensor,
    neg_mask: torch.Tensor,
    include_direct_neg: bool = True,
) -> torch.Tensor:
    """
    构建“监督关系不一致”掩码：
    - relation(i, k)=pos 且 relation(j, k)=neg，或反之，则 i/j 不一致
    - unknown(0) 自动忽略，不参与冲突计数
    """
    pos_mask = pos_mask.bool()
    neg_mask = neg_mask.bool()

    pos_float = pos_mask.float()
    neg_float = neg_mask.float()

    # 若 i 和 j 对某个 anchor k 的监督一正一负，则计为冲突
    conflict_count = pos_float @ neg_float.T + neg_float @ pos_float.T
    incons_mask = conflict_count > 0

    if include_direct_neg:
        incons_mask = incons_mask | neg_mask

    # 去掉对角线
    eye = torch.eye(incons_mask.shape[0], dtype=torch.bool, device=incons_mask.device)
    incons_mask = incons_mask & (~eye)
    return incons_mask


def inconsistent_pair_partition_separation_loss(
    partition_soft: torch.Tensor,
    pos_mask: torch.Tensor,
    neg_mask: torch.Tensor,
    power: float = 2.0,
    include_direct_neg: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    对“监督关系不一致”的基因对加同超边惩罚。
    返回: (loss, inconsistency_mask)
    """
    incons_mask = build_relation_inconsistency_mask(
        pos_mask=pos_mask,
        neg_mask=neg_mask,
        include_direct_neg=include_direct_neg,
    )
    overlap = partition_soft @ partition_soft.T
    overlap_incons = overlap[incons_mask]
    if overlap_incons.numel() == 0:
        loss = torch.zeros((), device=partition_soft.device, dtype=partition_soft.dtype)
    else:
        loss = (overlap_incons ** power).mean()
    return loss, incons_mask


def maxpool_partition_total_loss(
    sim_heads: torch.Tensor,
    partition_soft: torch.Tensor,
    pos_mask: torch.Tensor,
    neg_mask: torch.Tensor,
    alpha: float = 0.1,
    beta: float = 1.0,
    margin: float = 0.2,
    pos_min_target: float = 0.7,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """组合损失: CME双向约束 + partition熵正则 + neg分离惩罚。"""
    loss_cme, loss_items = maxpool_bidirectional_cme_loss(
        sim_heads=sim_heads,
        pos_mask=pos_mask,
        neg_mask=neg_mask,
        margin=margin,
        pos_min_target=pos_min_target,
    )

    entropy = -torch.sum(partition_soft * torch.log(partition_soft + 1e-8), dim=1)
    loss_entropy = entropy.mean()

    loss_partition_neg_sep = neg_pair_partition_separation_loss(
        partition_soft=partition_soft,
        neg_mask=neg_mask,
    )

    loss_total = loss_cme + alpha * loss_entropy + beta * loss_partition_neg_sep
    loss_items.update(
        {
            "loss_entropy": loss_entropy,
            "loss_partition_neg_sep": loss_partition_neg_sep,
            "loss_total": loss_total,
        }
    )
    return loss_total, loss_items
