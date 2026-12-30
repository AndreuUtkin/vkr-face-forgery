"""Частотная ветвь: обучение классификатора по спектральным артефактам.

Берёт log-амплитудный спектр изображения (FFT) и учит небольшую CNN отличать
real/fake. Используется как отдельный сигнал для ансамбля с семантической ветвью.

    python scripts/train_freq.py --root data_faces --epochs 8 --out runs/faces_ft/freq.pt
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import train_manifest as tm  # noqa: E402


def _descriptor(x: torch.Tensor, size: int) -> torch.Tensor:
    """x:[B,3,H,W] -> [B,6,size,size]: high-pass (3 канала) + log-спектр (3 канала)."""
    if x.shape[-1] != size or x.shape[-2] != size:
        x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
    # высокочастотный остаток (SRM-подобный): изображение минус размытие
    blur = F.avg_pool2d(x, 5, stride=1, padding=2)
    hp = x - blur
    # логарифм амплитудного спектра по каналам RGB
    f = torch.fft.fftshift(torch.fft.fft2(x), dim=(-2, -1))
    spec = torch.log1p(f.abs())
    # нормировка спектра к [0,1]-подобному масштабу
    spec = (spec - spec.mean(dim=(-2, -1), keepdim=True)) / (spec.std(dim=(-2, -1), keepdim=True) + 1e-6)
    return torch.cat([hp, spec], dim=1)


class FreqNet(nn.Module):
    def __init__(self, spectrum_size=176, embed_dim=64):
        super().__init__()
        self.spectrum_size = spectrum_size
        self.cnn = nn.Sequential(
            nn.Conv2d(6, 24, 3, stride=2, padding=1), nn.BatchNorm2d(24), nn.GELU(),
            nn.Conv2d(24, 48, 3, stride=2, padding=1), nn.BatchNorm2d(48), nn.GELU(),
            nn.Conv2d(48, 96, 3, stride=2, padding=1), nn.BatchNorm2d(96), nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.cls = nn.Linear(96, 1)

    def forward(self, x):
        d = _descriptor(x, self.spectrum_size)
        feat = self.cnn(d).flatten(1)
        return self.cls(feat).squeeze(1), d


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    sc, yy = [], []
    for b in loader:
        logit, _ = model(b["global"].to(device))
        sc.append(logit.cpu().numpy()); yy.append(b["label"].numpy())
    y = np.concatenate(yy); s = np.concatenate(sc)
    return tm.metrics_report(y, s)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data_faces_big")
    ap.add_argument("--out", default="runs/faces_big2/freq.pt")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--image_size", type=int, default=224)
    ap.add_argument("--val_frac", type=float, default=0.15)
    ap.add_argument("--num_workers", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = list(__import__("csv").DictReader(open(os.path.join(args.root, "manifest.csv"), encoding="utf-8")))
    if args.limit:
        rows = rows[: args.limit]
    tr, va = tm.split_rows(rows, args.val_frac, args.seed)
    print(f"freq: train={len(tr)} val={len(va)} device={device}")

    tf_g, tf_l = tm.build_transforms(args.image_size, args.image_size, train=False)
    ds_tr = tm.ManifestDataset(args.root, tr, "none", 0.3, "cpu", args.image_size, args.image_size, train=True)
    ds_va = tm.ManifestDataset(args.root, va, "none", 0.3, "cpu", args.image_size, args.image_size, train=False)
    dl_tr = DataLoader(ds_tr, args.batch, shuffle=True, num_workers=args.num_workers, drop_last=True)
    dl_va = DataLoader(ds_va, args.batch, shuffle=False, num_workers=args.num_workers)

    model = FreqNet(args.image_size).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    lossf = nn.BCEWithLogitsLoss()
    best = -1e9
    for ep in range(1, args.epochs + 1):
        model.train(); t0 = time.time(); run = 0.0
        for b in dl_tr:
            x = b["global"].to(device)
            y = b["label"].float().to(device)
            opt.zero_grad(set_to_none=True)
            logit, _ = model(x)
            loss = lossf(logit, y)
            loss.backward(); opt.step()
            run += float(loss)
        m = evaluate(model, dl_va, device)
        print(f"[freq ep {ep}] loss={run/max(len(dl_tr),1):.4f} {tm.fmt(m)} ({time.time()-t0:.0f}s)")
        if m["roc_auc"] > best:
            best = m["roc_auc"]
            os.makedirs(os.path.dirname(args.out), exist_ok=True)
            torch.save({"model": model.state_dict(), "spectrum_size": args.image_size}, args.out)
    print(f"freq готово. best roc_auc={best:.4f} -> {args.out}")


if __name__ == "__main__":
    main()
