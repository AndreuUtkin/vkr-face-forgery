"""Частотный дескриптор и модель (P1.8).

Работает с СЫРЫМИ байтами (без ресайза/аугментаций/пересжатия):
  дескриптор = high-pass остаток + log|DCT| + log|FFT| + радиальный профиль спектра.
"""
from __future__ import annotations

import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset


def dct_matrix(n: int, device) -> torch.Tensor:
    k = torch.arange(n, device=device).view(-1, 1).float()
    i = torch.arange(n, device=device).view(1, -1).float()
    D = torch.cos(torch.pi * (2 * i + 1) * k / (2 * n))
    D[0] *= (1.0 / n) ** 0.5
    D[1:] *= (2.0 / n) ** 0.5
    return D


class Descriptor(nn.Module):
    def __init__(self, size: int = 256, per_channel_norm: bool = True):
        super().__init__()
        self.size = size
        self.per_channel_norm = per_channel_norm
        self.register_buffer("D", dct_matrix(size, "cpu"))
        self.rad_dim = size // 2 + 1

    @staticmethod
    def _z(t):
        return (t - t.mean((-2, -1), keepdim=True)) / (t.std((-2, -1), keepdim=True) + 1e-6)

    def forward(self, x: torch.Tensor):
        D = self.D.to(x.device)
        gray = x.mean(dim=1)                                   # [B,H,W] in [0,1]
        hp = gray - F.avg_pool2d(gray.unsqueeze(1), 5, 1, 2).squeeze(1)
        dct = torch.log1p((D @ gray @ D.t()).abs())
        f = torch.fft.fftshift(torch.fft.fft2(gray), dim=(-2, -1))
        spec = torch.log1p(f.abs())
        if self.per_channel_norm:                              # поканальная нормировка дескриптора
            hp, dct, spec = self._z(hp), self._z(dct), self._z(spec)
        h, w = gray.shape[-2:]
        yy, xx = torch.meshgrid(torch.arange(h, device=x.device),
                                torch.arange(w, device=x.device), indexing="ij")
        r = torch.sqrt((yy - h // 2) ** 2 + (xx - w // 2) ** 2).long().clamp(0, h // 2)
        rad = torch.zeros(x.size(0), self.rad_dim, device=x.device)
        cnt = torch.zeros(self.rad_dim, device=x.device)
        rad.index_add_(1, r.reshape(-1), spec.reshape(x.size(0), -1))
        cnt.index_add_(0, r.reshape(-1), torch.ones_like(r.reshape(-1), dtype=spec.dtype))
        rad = rad / cnt.clamp(min=1)
        desc = torch.stack([hp, dct, spec], dim=1)             # [B,3,H,W]
        return desc, rad


class FreqNet2(nn.Module):
    def __init__(self, size: int = 256, emb: int = 128, rad_hidden: int = 64, pool: int = 4):
        super().__init__()
        self.desc = Descriptor(size)
        self.pool = pool
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 24, 3, stride=2, padding=1), nn.BatchNorm2d(24), nn.GELU(),
            nn.Conv2d(24, 48, 3, stride=2, padding=1), nn.BatchNorm2d(48), nn.GELU(),
            nn.Conv2d(48, 96, 3, stride=2, padding=1), nn.BatchNorm2d(96), nn.GELU(),
            nn.AdaptiveAvgPool2d(pool),                        # 4x4: сохраняем «где» артефакт
        )
        self.proj = nn.Sequential(nn.Linear(96 * pool * pool, emb), nn.GELU())  # 1536 -> 128
        self.rad_mlp = nn.Sequential(nn.Linear(self.desc.rad_dim, rad_hidden), nn.GELU(),
                                     nn.Linear(rad_hidden, 32))
        self.cls = nn.Linear(emb + 32, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        d, rad = self.desc(x)
        feat = self.proj(self.cnn(d).flatten(1))
        feat = torch.cat([feat, self.rad_mlp(rad)], dim=1)
        return self.cls(feat).squeeze(1)


class RawDataset(Dataset):
    """Сырые изображения в [0,1] без нормализации/аугментаций/ресайза."""

    def __init__(self, root: str, rows: list, size: int = 256):
        self.root = root
        self.rows = rows
        self.size = size

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        im = Image.open(os.path.join(self.root, r["path"])).convert("RGB")
        if im.size != (self.size, self.size):
            im = im.resize((self.size, self.size), Image.NEAREST)
        x = torch.from_numpy(np.array(im)).permute(2, 0, 1).float() / 255.0
        return {"x": x, "label": torch.tensor(int(r["label"]))}
