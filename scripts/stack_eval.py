"""Стекинг семантической и частотной ветвей с калибровкой на val (P1.8).

Скоры: sem = угловое расстояние до центра; freq = логит FreqNet2 (сырые байты).
Логистическая регрессия обучается на val и применяется к test — без подбора на тесте.

    python scripts/stack_eval.py --sem runs/faces_v2/best.pt --freq runs/faces_v2/freq2.pt --root data_full
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_manifest as tm  # noqa: E402
from freq2 import FreqNet2, RawDataset  # noqa: E402


def sem_scores(model, center, rows, root, device, image_size, bs=24):
    ds = tm.ManifestDataset(root, rows, "none", 0.3, "cpu", image_size, image_size, train=False)
    dl = DataLoader(ds, bs, shuffle=False, num_workers=2)
    s, y = [], []
    with torch.no_grad():
        for b in dl:
            emb = model(b["global"].to(device), b["local"].to(device))
            s.append(tm.angular_distance(emb, center).cpu().numpy())
            y.append(b["label"].numpy())
    return np.concatenate(y), np.concatenate(s)


def freq_scores(model, rows, root, device, size, bs=64):
    dl = DataLoader(RawDataset(root, rows, size), bs, shuffle=False, num_workers=4)
    s, y = [], []
    with torch.no_grad():
        for b in dl:
            s.append(model(b["x"].to(device)).cpu().numpy())
            y.append(b["label"].numpy())
    return np.concatenate(y), np.concatenate(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sem", required=True)
    ap.add_argument("--freq", required=True)
    ap.add_argument("--root", default="data_full")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    device = args.device if torch.cuda.is_available() else "cpu"
    ck = torch.load(args.sem, map_location="cpu")
    a = ck.get("args", {})
    image_size = a.get("image_size", 160)
    sem = tm.OmniDFAModel(a.get("backbone", "convnext_tiny"), False,
                          embed_dim=a.get("embed_dim", 128),
                          dual_path=bool(a.get("dual_path", 1))).to(device)
    sem.load_state_dict(ck["model"]); sem.eval()
    center = ck["center"].to(device)

    fck = torch.load(args.freq, map_location="cpu")
    freq = FreqNet2(int(fck.get("size", 256))).to(device)
    freq.load_state_dict(fck["model"]); freq.eval()

    rows = list(csv.DictReader(open(os.path.join(args.root, "manifest.csv"), encoding="utf-8")))
    va = [r for r in rows if r["split"] == "val"]
    te = [r for r in rows if r["split"] == "test"]
    print(f"val={len(va)} test={len(te)} image_size={image_size}")

    yv, sv = sem_scores(sem, center, va, args.root, device, image_size)
    yv2, fv = freq_scores(freq, va, args.root, device, int(fck.get("size", 256)))
    yt, st = sem_scores(sem, center, te, args.root, device, image_size)
    yt2, ft = freq_scores(freq, te, args.root, device, int(fck.get("size", 256)))

    def thr_bestJ(y, s):
        return tm.metrics_report(y, s)["thr"]

    def report(tag, y, s, thr):
        m = tm.metrics_report(y, s)
        pred = (s >= thr).astype(int); y = y.astype(int)
        acc = float((pred == y).mean())
        tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
        fn = int(((pred == 0) & (y == 1)).sum()); f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        ra = float((pred[y == 0] == 0).mean()); fa = float((pred[y == 1] == 1).mean())
        print(f"  [{tag}] AUC={m['roc_auc']:.4f} EER={m['eer']:.4f} | ACC={acc:.4f} F1={f1:.4f} "
              f"real_acc={ra:.4f} fake_acc={fa:.4f} (thr={thr:.3f})")

    # пороги — на val
    thr_sem = thr_bestJ(yv, sv)
    thr_freq = thr_bestJ(yv2, fv)
    print("[val] пороги:", f"sem={thr_sem:.3f}", f"freq={thr_freq:.3f}")

    # стек: логистическая регрессия на val
    from sklearn.linear_model import LogisticRegression
    def z(x, mu, sd): return (x - mu) / (sd + 1e-9)
    mu_s, sd_s = sv.mean(), sv.std(); mu_f, sd_f = fv.mean(), fv.std()
    Xv = np.stack([z(sv, mu_s, sd_s), z(fv, mu_f, sd_f)], 1)
    lr = LogisticRegression(max_iter=1000).fit(Xv, yv)
    thr_stack = 0.5
    Xt = np.stack([z(st, mu_s, sd_s), z(ft, mu_f, sd_f)], 1)
    stk = lr.predict_proba(Xt)[:, 1]
    yv_stk = lr.predict_proba(Xv)[:, 1]

    print("\n### TEST ###")
    report("sem ", yt, st, thr_sem)
    report("freq", yt2, ft, thr_freq)
    report("stk ", yt, stk, thr_stack)
    m = tm.metrics_report(yv, yv_stk)
    print(f"  (val stack AUC={m['roc_auc']:.4f})  веса LR: {dict(zip(['sem','freq'], np.round(lr.coef_[0],3)))}")


if __name__ == "__main__":
    main()
