"""Baseline: OmniDFA-подобная модель (двухпутевой экстрактор + MLP-embedding).

Соответствует статье OmniDFA (arXiv:2509.25682): двухпутевое извлечение признаков
(глобальный + локальный виды), затем MLP -> embedding; детекция через расстояние до
центра реальных и обучаемую границу gamma.
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

try:
    import timm
except ImportError:  # pragma: no cover
    timm = None


class OmniDFAModel(nn.Module):
    def __init__(
        self,
        backbone: str = "convnext_small",
        pretrained: bool = True,
        hidden_dim: int = 512,
        embed_dim: int = 128,
        dropout: float = 0.0,
        dual_path: bool = True,
    ):
        super().__init__()
        if timm is None:
            raise ImportError("Установите timm: pip install timm")

        self.backbone = timm.create_model(backbone, pretrained=pretrained, num_classes=0)
        feat_dim = self.backbone.num_features
        self.dual_path = dual_path

        self.proj = nn.Linear(feat_dim, hidden_dim)
        mlp_in = hidden_dim * 2 if dual_path else hidden_dim
        self.mlp = nn.Sequential(
            nn.Linear(mlp_in, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim),
        )

    def forward(
        self,
        x_global: torch.Tensor,
        x_local: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        fg = self.proj(self.backbone(x_global))
        if self.dual_path and x_local is not None:
            fl = self.proj(self.backbone(x_local))
            f = torch.cat([fg, fl], dim=1)
        else:
            f = fg
        return self.mlp(f)

    @property
    def embed_dim(self) -> int:
        return self.mlp[-1].out_features


class BinaryClassifierHead(nn.Module):
    """Простый линейный классификатор поверх embedding (для ablation)."""

    def __init__(self, embed_dim: int = 128, num_classes: int = 2):
        super().__init__()
        self.fc = nn.Linear(embed_dim, num_classes)

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        return self.fc(embeddings)
