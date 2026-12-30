"""Кросс-генераторная/кросс-доменная оценка чекпоинта (P0.1).

Порог берётся из val на data_full (best-J), метрики считаются на data_cross отдельно
по каждому fake-генератору и по всем фейкам вместе.

    python scripts/crossgen_eval.py --sem runs/faces_v2/best.pt --cross data_cross --calib-root data_full
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from collections import defaultdict

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_manifest as tm  # noqa: E402


def scores(model, center, rows, root, device, image_size, bs=32):
    ds = tm.ManifestDataset(root, rows, "none", 0.3, "cpu", image_size, image_size, train=False)
    dl = DataLoader(ds, bs, shuffle=False, num_workers=3)
    s = []
    with torch.no_grad():
        for b in dl:
            emb = model(b["global"].to(device), b["local"].to(device))
            s.append(tm.angular_distance(emb, center).cpu().numpy())
    return np.concatenate(s)


def conf(y, s, thr):
    pred = (s >= thr).astype(int); y = np.asarray(y).astype(int)
    acc = float((pred == y).mean())
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum()); f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    ra = float((pred[y == 0] == 0).mean()); fa = float((pred[y == 1] == 1).mean())
    return acc, f1, ra, fa


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sem", default="runs/faces_v2/best.pt")
    ap.add_argument("--cross", default="data_cross")
    ap.add_argument("--calib-root", default="data_full")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    device = args.device if torch.cuda.is_available() else "cpu"
    ck = torch.load(args.sem, map_location="cpu")
    a = ck.get("args", {})
    isz = a.get("image_size", 160)
    model = tm.OmniDFAModel(a.get("backbone", "convnext_tiny"), False,
                            embed_dim=a.get("embed_dim", 128),
                            dual_path=bool(a.get("dual_path", 1))).to(device)
    model.load_state_dict(ck["model"]); model.eval()
    center = ck["center"].to(device)

    # порог из val (data_full)
    crows = list(csv.DictReader(open(os.path.join(args.calib_root, "manifest.csv"), encoding="utf-8")))
    va = [r for r in crows if r["split"] == "val"]
    sv = scores(model, center, va, args.calib_root, device, isz)
    yv = np.array([int(r["label"]) for r in va])
    thr = tm.metrics_report(yv, sv)["thr"]
    print(f"val (calib): n={len(va)} AUC={tm.metrics_report(yv,sv)['roc_auc']:.4f}  thr_bestJ={thr:.4f}")

    rows = list(csv.DictReader(open(os.path.join(args.cross, "manifest.csv"), encoding="utf-8")))
    reals = [r for r in rows if int(r["label"]) == 0]
    by_gen = defaultdict(list)
    for r in rows:
        if int(r["label"]) == 1:
            by_gen[r["generator"]].append(r)

    print(f"\n### Кросс-генераторный тест (real={len(reals)}, генераторов={len(by_gen)}) ###")
    sr = scores(model, center, reals, args.cross, device, isz)
    all_fake_s, all_fake_y = [], []
    for gen, fr in sorted(by_gen.items()):
        sf = scores(model, center, fr, args.cross, device, isz)
        y = np.concatenate([np.zeros(len(sr)), np.ones(len(sf))])
        s = np.concatenate([sr, sf])
        m = tm.metrics_report(y, s)
        acc, f1, ra, fa = conf(y, s, thr)
        print(f"  real=CelebA vs fake={gen:14s}: AUC={m['roc_auc']:.4f} EER={m['eer']:.4f} "
              f"| ACC={acc:.4f} real_acc={ra:.4f} fake_acc={fa:.4f}")
        all_fake_s.append(sf); all_fake_y.append(np.ones(len(sf)))
    if all_fake_s:
        y = np.concatenate([np.zeros(len(sr))] + all_fake_y)
        s = np.concatenate([sr] + all_fake_s)
        m = tm.metrics_report(y, s); acc, f1, ra, fa = conf(y, s, thr)
        print(f"  real=CelebA vs fake=ALL          : AUC={m['roc_auc']:.4f} EER={m['eer']:.4f} "
              f"| ACC={acc:.4f} real_acc={ra:.4f} fake_acc={fa:.4f}")


if __name__ == "__main__":
    main()
