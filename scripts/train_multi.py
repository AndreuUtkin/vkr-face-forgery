"""Мультиклассовый детектор (CE по генераторам) + uniformity-лосс (без CLIP).

Скор «фейковости» = 1 − P(real). Leave-one-family-out: held-out генератор только в test.

    python scripts/train_multi.py --root data_xgen2 --epochs 12 --uniformity 0.1 --name multi_fs
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from PIL import Image
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_manifest as tm  # noqa: E402


class MultiDataset(Dataset):
    def __init__(self, root, rows, g2id, image_size, train):
        self.root = root; self.rows = rows; self.g2id = g2id
        self.tf, _ = tm.build_transforms(image_size, image_size, train=train)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        im = Image.open(os.path.join(self.root, r["path"])).convert("RGB")
        return {"x": self.tf(im), "cls": torch.tensor(self.g2id.get(r["generator"], -1)),
                "label": torch.tensor(int(r["label"])), "gen": r["generator"]}


class MultiNet(nn.Module):
    def __init__(self, backbone, K, dropout=0.1):
        super().__init__()
        self.backbone = timm.create_model(backbone, pretrained=True, num_classes=0)
        self.head = nn.Linear(self.backbone.num_features, K)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        f = self.backbone(x)
        return self.head(self.drop(f)), f


def uniformity(feat, t=2.0):
    z = F.normalize(feat, dim=1)
    sq = torch.pdist(z, p=2).pow(2)
    return torch.log(torch.exp(-t * sq).mean() + 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data_xgen2")
    ap.add_argument("--out", default="runs/multi_fs")
    ap.add_argument("--backbone", default="convnext_tiny")
    ap.add_argument("--image_size", type=int, default=160)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--uniformity", type=float, default=0.1)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.out, exist_ok=True)
    rows = list(csv.DictReader(open(f"{a.root}/manifest.csv", encoding="utf-8")))
    tr = [r for r in rows if r["split"] == "train"]
    va = [r for r in rows if r["split"] == "val"]
    te = [r for r in rows if r["split"] == "test"]
    gens = sorted({r["generator"] for r in tr})
    g2id = {g: i for i, g in enumerate(gens)}
    real_id = g2id["real"]
    print("классы:", g2id, "| train", len(tr), "val", len(va), "test", len(te))
    print("test generators:", Counter(r["generator"] for r in te))

    dl_tr = DataLoader(MultiDataset(a.root, tr, g2id, a.image_size, True), a.batch, shuffle=True,
                       num_workers=a.num_workers, drop_last=True)
    dl_va = DataLoader(MultiDataset(a.root, va, g2id, a.image_size, False), 32, num_workers=a.num_workers)
    dl_te = DataLoader(MultiDataset(a.root, te, g2id, a.image_size, False), 32, num_workers=a.num_workers)

    model = MultiNet(a.backbone, len(gens)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    scaler = torch.cuda.amp.GradScaler(enabled=False)
    ce = nn.CrossEntropyLoss()

    from sklearn.metrics import roc_auc_score

    @torch.no_grad()
    def infer(dl):
        model.eval(); s, y, g = [], [], []
        for b in dl:
            with torch.cuda.amp.autocast(enabled=False):
                logit, _ = model(b["x"].to(dev))
            p = torch.softmax(logit.float(), 1)[:, real_id]      # P(real)
            s.append((1 - p).cpu().numpy()); y.append(b["label"].numpy()); g += list(b["gen"])
        return np.concatenate(s), np.concatenate(y), np.array(g)

    best, noimp = -1e9, 0
    for ep in range(1, a.epochs + 1):
        model.train(); t0 = time.time(); run = 0.0
        for b in dl_tr:
            x = b["x"].to(dev); y = b["cls"].to(dev)
            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=False):
                logit, feat = model(x)
                loss = ce(logit, y) + a.uniformity * uniformity(feat.float())
            if not torch.isfinite(loss):
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            run += float(loss)
        sv, yv, _ = infer(dl_va)
        auc = roc_auc_score(yv, sv)
        print(f"[ep {ep}] loss={run/max(len(dl_tr),1):.4f} val AUC={auc:.4f} ({time.time()-t0:.0f}s)")
        if auc > best:
            best = auc; noimp = 0
            torch.save({"model": model.state_dict(), "g2id": g2id, "args": vars(a)}, f"{a.out}/best.pt")
        else:
            noimp += 1
            if noimp >= a.patience:
                print("early stop"); break

    ck = torch.load(f"{a.out}/best.pt", map_location="cpu"); model.load_state_dict(ck["model"]); model.eval()
    st, yt, gt = infer(dl_te)
    print(f"\n### TEST (real vs fake) AUC={roc_auc_score(yt, st):.4f}")
    for gname in sorted(set(gt)):
        if gname == "real":
            continue
        m = gt == "real"; f = gt == gname
        if m.any() and f.any():
            yy = np.r_[np.zeros(m.sum()), np.ones(f.sum())]
            print(f"  real vs {gname:10s}: AUC={roc_auc_score(yy, np.r_[st[m], st[f]]):.4f}")


if __name__ == "__main__":
    main()
