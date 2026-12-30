"""Бейзлайн: линейный зонд на замороженных признаках ConvNeXt (P2.12).

Быстрый и устойчивый бейзлайн «в равных условиях»: замороженный convnext_tiny,
признаки (global view, без аугментаций), логистическая регрессия на train;
порог — на val, метрики — на test.

    python scripts/linear_probe.py --root data_full --out runs/probe.json
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_manifest as tm  # noqa: E402


@torch.no_grad()
def feats(backbone, rows, root, image_size, device, bs=64):
    ds = tm.ManifestDataset(root, rows, "none", 0.3, "cpu", image_size, image_size, train=False)
    dl = DataLoader(ds, bs, shuffle=False, num_workers=3)
    F, Y = [], []
    for b in dl:
        F.append(backbone(b["global"].to(device)).float().cpu().numpy())
        Y.append(b["label"].numpy())
    return np.concatenate(Y), np.concatenate(F)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data_full")
    ap.add_argument("--backbone", default="convnext_tiny")
    ap.add_argument("--image_size", type=int, default=160)
    ap.add_argument("--limit_per_class", type=int, default=8000)
    ap.add_argument("--out", default="runs/probe.json")
    args = ap.parse_args()

    import timm
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = list(csv.DictReader(open(os.path.join(args.root, "manifest.csv"), encoding="utf-8")))
    tr = [r for r in rows if r["split"] == "train"]
    va = [r for r in rows if r["split"] == "val"]
    te = [r for r in rows if r["split"] == "test"]
    if args.limit_per_class:
        import random as _r
        rr = _r.Random(42); by = {0: [], 1: []}
        for r in tr:
            by[int(r["label"])].append(r)
        tr = []
        for lab in (0, 1):
            tr += rr.sample(by[lab], min(args.limit_per_class, len(by[lab])))

    bb = timm.create_model(args.backbone, pretrained=True, num_classes=0).to(device).eval()
    print(f"probe: train={len(tr)} val={len(va)} test={len(te)} device={device}")
    ytr, Xtr = feats(bb, tr, args.root, args.image_size, device)
    yv, Xv = feats(bb, va, args.root, args.image_size, device)
    yt, Xt = feats(bb, te, args.root, args.image_size, device)

    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
    clf.fit(Xtr, ytr)
    sv = clf.predict_proba(Xv)[:, 1]
    st = clf.predict_proba(Xt)[:, 1]

    mv = tm.metrics_report(yv, sv); thr = mv["thr"]
    mt = tm.metrics_report(yt, st)
    pred = (st >= thr).astype(int)
    acc = float((pred == yt).mean())
    tp = int(((pred == 1) & (yt == 1)).sum()); fp = int(((pred == 1) & (yt == 0)).sum())
    fn = int(((pred == 0) & (yt == 1)).sum()); f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    ra = float((pred[yt == 0] == 0).mean()); fa = float((pred[yt == 1] == 1).mean())
    res = dict(backbone=args.backbone, test_auc=mt["roc_auc"], test_ap=mt["ap"], test_eer=mt["eer"],
               acc=acc, f1=f1, real_acc=ra, fake_acc=fa, thr=thr, val_auc=mv["roc_auc"])
    print("### Linear probe (frozen ConvNeXt) TEST ###")
    print(f"  AUC={mt['roc_auc']:.4f} AP={mt['ap']:.4f} EER={mt['eer']:.4f} | ACC={acc:.4f} F1={f1:.4f} "
          f"real_acc={ra:.4f} fake_acc={fa:.4f}")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(res, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(" ->", args.out)


if __name__ == "__main__":
    main()
