"""Функции потерь и оценка границы для OmniDFA-подобной модели."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SupConLoss(nn.Module):
    """Supervised Contrastive Loss (Khosla et al., 2020)."""

    def __init__(self, tau: float = 0.07):
        super().__init__()
        self.tau = tau

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        # embeddings: [N, D] (будут L2-нормированы внутри)
        device = embeddings.device
        z = F.normalize(embeddings, dim=1)
        sim = torch.matmul(z, z.t()) / self.tau
        n = z.size(0)
        mask = torch.ones((n, n), dtype=torch.bool, device=device)
        mask.fill_diagonal_(False)
        labels = labels.view(-1, 1)
        pos = (labels == labels.t()) & mask
        logits_mask = mask
        sim = sim - sim.max(dim=1, keepdim=True).values.detach()
        exp_sim = torch.exp(sim) * logits_mask
        log_prob = sim - torch.log(exp_sim.sum(dim=1, keepdim=True) + 1e-12)
        pos_count = pos.sum(dim=1).clamp(min=1)
        loss = -(pos.float() * log_prob).sum(dim=1) / pos_count
        # усредняем только по строкам, где есть хотя бы один позитив
        valid = pos.any(dim=1)
        if valid.sum() == 0:
            return torch.zeros((), device=device, requires_grad=True)
        return loss[valid].mean()


class SphereCenterLoss(nn.Module):
    """Sphere center loss с обучаемым L2-нормированным центром реального класса.

    L = mean_p (1 - z_p · c_r)
    """

    def __init__(self, embed_dim: int):
        super().__init__()
        self.center = nn.Parameter(F.normalize(torch.randn(embed_dim), dim=0))

    def forward(self, embeddings: torch.Tensor, is_real: torch.Tensor) -> torch.Tensor:
        if is_real.sum() == 0:
            return torch.zeros((), device=embeddings.device, requires_grad=True)
        z = F.normalize(embeddings[is_real].float(), dim=1)
        c = F.normalize(self.center.float(), dim=0)
        return (1.0 - z @ c).mean()


class BoundaryEstimator:
    """Обучаемая граница gamma: верхняя граница углового разброса реальных данных.

    gamma <- beta * gamma + (1 - beta) * (Q3 + 1.5 * (Q3 - Q1))   (Tukey fences)
    Обновляется численно, без backprop.
    """

    def __init__(self, beta: float = 0.99, init_gamma: float = 0.5):
        self.beta = beta
        self.gamma = float(init_gamma)

    @torch.no_grad()
    def update(self, embeddings: torch.Tensor, center: torch.Tensor) -> float:
        if embeddings.numel() == 0:
            return self.gamma
        z = F.normalize(embeddings.float(), dim=1)
        c = F.normalize(center.float(), dim=0)
        angles = torch.acos((z @ c).clamp(-1 + 1e-6, 1 - 1e-6))
        if angles.numel() < 4:
            return self.gamma
        q1 = torch.quantile(angles, 0.25)
        q3 = torch.quantile(angles, 0.75)
        upper = q3 + 1.5 * (q3 - q1)
        self.gamma = self.beta * self.gamma + (1.0 - self.beta) * float(upper)
        return self.gamma


def angular_distance(embeddings: torch.Tensor, center: torch.Tensor) -> torch.Tensor:
    """Угловое расстояние до центра реальных: чем больше, тем «фейковее»."""
    z = F.normalize(embeddings.float(), dim=1)
    c = F.normalize(center.float(), dim=0)
    return torch.acos((z @ c).clamp(-1 + 1e-6, 1 - 1e-6))
