"""Частотная ветвь: анализ спектральных артефактов генерации.

Идея: GAN/диффузионные модели оставляют характерные следы в частотной области
(периодичность, аномалии высокочастотного спектра). Берём log-амплитудный спектр
и обучаем небольшой CNN + радиальные признаки как дополнительный сигнал к
семантическому embedding OmniDFA.
"""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def log_magnitude_spectrum(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """x: [B,3,H,W] (нормированный) -> log-спектр [B,1,H,W]."""
    gray = x.mean(dim=1, keepdim=True)
    f = torch.fft.fft2(gray)
    f = torch.fft.fftshift(f)
    mag = torch.log1p(f.abs() + eps)
    return mag


def azimuthal_average(spectrum: torch.Tensor) -> torch.Tensor:
    """Радиально усреднённый спектр: [B,1,H,W] -> [B, R]. R = H//2."""
    b, _, h, w = spectrum.shape
    cy, cx = h // 2, w // 2
    y, x = torch.meshgrid(
        torch.arange(h, device=spectrum.device),
        torch.arange(w, device=spectrum.device),
        indexing="ij",
    )
    r = torch.sqrt((y - cy) ** 2 + (x - cx) ** 2).to(torch.long)
    r_max = int(r.max().item())
    r = r.clamp(0, r_max)
    flat_spec = spectrum.reshape(b, -1)
    flat_r = r.reshape(-1)
    out = torch.zeros(b, r_max + 1, device=spectrum.device)
    cnt = torch.zeros(r_max + 1, device=spectrum.device)
    out.index_add_(1, flat_r, flat_spec)
    cnt.index_add_(0, flat_r, torch.ones_like(flat_r, dtype=spectrum.dtype))
    return out / cnt.clamp(min=1)


class FreqBranch(nn.Module):
    def __init__(self, spectrum_size: int = 224, embed_dim: int = 64, log_eps: float = 1e-6):
        super().__init__()
        self.spectrum_size = spectrum_size
        self.log_eps = log_eps
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 16, 3, stride=2, padding=1), nn.BatchNorm2d(16), nn.GELU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.BatchNorm2d(32), nn.GELU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.BatchNorm2d(64), nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Linear(64, embed_dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if x.shape[-1] != self.spectrum_size or x.shape[-2] != self.spectrum_size:
            x = F.interpolate(x, size=(self.spectrum_size, self.spectrum_size), mode="bilinear")
        spec = log_magnitude_spectrum(x, eps=self.log_eps)
        radial = azimuthal_average(spec)          # [B, R]
        feat = self.cnn(spec).flatten(1)          # [B, 64]
        emb = self.head(feat)                     # [B, embed_dim]
        return emb, radial
