"""Бейзлайн в равных условиях: ConvNeXt-tiny + 2-классовый CE (P0.3).

Тот же backbone/данные/аугментации, что у нашего метода; обычный классификатор.
Порог для ACC/F1 берётся на val (best-J), применяется к test. Печатает train-acc для диагностики.

    python scripts/train_bce.py --root data_full --epochs 5 --limit_per_class 8000 --out runs/bce_tiny/best.pt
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


class CENet(nn.Module):
    def __init__(self, backbone="convnext_tiny", pretrained=True):
        super().__init__()
        import timm
        self.backbone = timm.create_model(backbone, pretrained=pretrained, num_classes=0)
        self.head = nn.Linear(self.backbone.num_features, 2)

    def forward(self, x):
        return self.head(self.backbone(x))


@torch.no_grad()
def infer(model, dl, device):
    model.eval(); logit, y = [], []
    for b in dl:
        with torch.cuda.amp.autocast(enabled=(device == "cuda")):
            logit.append(model(b["global"].to(device)).float().cpu())
        y.append(b["label"])
    logit = torch.cat(logit); y = torch.cat(y).numpy()
    p = torch.softmax(logit, 1)[:, 1].numpy()   # P(fake)
    pred = logit.argmax(1).numpy()
    return y, p, pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data_full")
    ap.add_argument("--out", default="runs/bce_tiny/best.pt")
    ap.add_argument("--backbone", default="convnext_tiny")
    ap.add_argument("--image_size", type=int, default=160)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--limit_per_class", type=int, default=8000)
    ap.add_argument("--num_workers", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    rows = list(csv.DictReader(open(os.path.join(args.root, "manifest.csv"), encoding="utf-8")))
    tr = [r for r in rows if r["split"] == "train"]
    va = [r for r in rows if r["split"] == "val"]
    te = [r for r in rows if r["split"] == "test"]
    if args.limit_per_class:
        import random as _r
        rr = _r.Random(args.seed); by = {0: [], 1: []}
        for r in tr:
            by[int(r["label"])].append(r)
        tr = []
        for lab in (0, 1):
            tr += rr.sample(by[lab], min(args.limit_per_class, len(by[lab])))
    print(f"CE: train={len(tr)} val={len(va)} test={len(te)} device={device}")

    ds_tr = tm.ManifestDataset(args.root, tr, "none", 0.3, "cpu", args.image_size, args.image_size, train=True)
    ds_va = tm.ManifestDataset(args.root, va, "none", 0.3, "cpu", args.image_size, args.image_size, train=False)
    ds_te = tm.ManifestDataset(args.root, te, "none", 0.3, "cpu", args.image_size, args.image_size, train=False)
    dl_tr = DataLoader(ds_tr, args.batch, shuffle=True, num_workers=args.num_workers, drop_last=True)
    dl_va = DataLoader(ds_va, 32, shuffle=False, num_workers=args.num_workers)
    dl_te = DataLoader(ds_te, 32, shuffle=False, num_workers=args.num_workers)

    model = CENet(args.backbone).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    steps = max(1, len(dl_tr) * args.epochs)
    def lr_lambda(step):
        w = len(dl_tr)
        return min(1.0, (step + 1) / w) * (1 - 0.9 * step / steps)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    scaler = torch.cuda.amp.GradScaler(enabled=(device == "cuda"))
    lossf = nn.CrossEntropyLoss()

    best = -1e9
    for ep in range(1, args.epochs + 1):
        model.train(); t0 = time.time(); run = 0.0; correct = 0; tot = 0
        for b in dl_tr:
            x = b["global"].to(device); y = b["label"].to(device)
            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=(device == "cuda")):
                out = model(x); loss = lossf(out, y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            run += float(loss); correct += int((out.argmax(1) == y).sum()); tot += len(y)
        yv, pv, _ = infer(model, dl_va, device)
        m = tm.metrics_report(yv, pv)
        print(f"[ce ep {ep}] loss={run/max(len(dl_tr),1):.4f} train_acc={correct/max(tot,1):.4f} "
              f"val {tm.fmt(m)} ({time.time()-t0:.0f}s)")
        if m["roc_auc"] > best:
            best = m["roc_auc"]
            torch.save({"model": model.state_dict(), "args": vars(args)}, args.out)

    ck = torch.load(args.out, map_location="cpu")
    model.load_state_dict(ck["model"]); model.eval()
    yv, pv, _ = infer(model, dl_va, device)
    yt, pt, predt = infer(model, dl_te, device)
    thr = tm.metrics_report(yv, pv)["thr"]
    mt = tm.metrics_report(yt, pt)
    pred = (pt >= thr).astype(int)
    acc = float((pred == yt).mean())
    tp = int(((pred == 1) & (yt == 1)).sum()); fp = int(((pred == 1) & (yt == 0)).sum())
    fn = int(((pred == 0) & (yt == 1)).sum()); f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    ra = float((pred[yt == 0] == 0).mean()); fa = float((pred[yt == 1] == 1).mean())
    print(f"\n### CE baseline TEST (thr_val={thr:.3f}) ###")
    print(f"  AUC={mt['roc_auc']:.4f} AP={mt['ap']:.4f} EER={mt['eer']:.4f} | ACC={acc:.4f} F1={f1:.4f} "
          f"real_acc={ra:.4f} fake_acc={fa:.4f}")


if __name__ == "__main__":
    main()
