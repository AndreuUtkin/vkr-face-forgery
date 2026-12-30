"""Обучение частотной ветви на сырых данных (P1.8).

    python scripts/train_freq2.py --root data_full --epochs 10 --out runs/faces_v2/freq2.pt
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_manifest as tm  # noqa: E402
from freq2 import FreqNet2, RawDataset  # noqa: E402


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    s, y = [], []
    for b in loader:
        s.append(model(b["x"].to(device)).cpu().numpy())
        y.append(b["label"].numpy())
    return tm.metrics_report(np.concatenate(y), np.concatenate(s))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data_full")
    ap.add_argument("--out", default="runs/faces_v2/freq2.pt")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--limit_per_class", type=int, default=10000)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = list(csv.DictReader(open(os.path.join(args.root, "manifest.csv"), encoding="utf-8")))
    tr = [r for r in rows if r["split"] == "train"]
    va = [r for r in rows if r["split"] == "val"]
    if args.limit_per_class:
        import random as _r
        rr = _r.Random(args.seed)
        by = {0: [], 1: []}
        for r in tr:
            by[int(r["label"])].append(r)
        tr = []
        for lab in (0, 1):
            tr += rr.sample(by[lab], min(args.limit_per_class, len(by[lab])))
    print(f"freq2: train={len(tr)} val={len(va)} device={device} size={args.size}")

    dl_tr = DataLoader(RawDataset(args.root, tr, args.size), args.batch, shuffle=True,
                       num_workers=args.num_workers, drop_last=True)
    dl_va = DataLoader(RawDataset(args.root, va, args.size), args.batch, shuffle=False,
                       num_workers=args.num_workers)

    model = FreqNet2(args.size).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    lossf = nn.BCEWithLogitsLoss()
    best = -1e9
    for ep in range(1, args.epochs + 1):
        model.train(); t0 = time.time(); run = 0.0
        for b in dl_tr:
            x = b["x"].to(device); y = b["label"].float().to(device)
            opt.zero_grad(set_to_none=True)
            loss = lossf(model(x), y)
            loss.backward(); opt.step()
            run += float(loss)
        m = evaluate(model, dl_va, device)
        print(f"[freq2 ep {ep}] loss={run/max(len(dl_tr),1):.4f} {tm.fmt(m)} ({time.time()-t0:.0f}s)")
        if m["roc_auc"] > best:
            best = m["roc_auc"]
            os.makedirs(os.path.dirname(args.out), exist_ok=True)
            torch.save({"model": model.state_dict(), "size": args.size}, args.out)
    print(f"freq2 готово. best roc_auc={best:.4f} -> {args.out}")


if __name__ == "__main__":
    main()
