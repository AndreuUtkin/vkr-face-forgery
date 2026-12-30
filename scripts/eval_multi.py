"""Оценка мультиклассового чекпоинта на test (real vs каждый отложенный генератор).

    python scripts/eval_multi.py --ckpt runs/multi_fs/best.pt --root data_xgen2
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from collections import Counter

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_multi import MultiDataset, MultiNet  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/multi_fs/best.pt")
    ap.add_argument("--root", default="data_xgen2")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    dev = a.device if torch.cuda.is_available() else "cpu"
    ck = torch.load(a.ckpt, map_location="cpu"); g2id = ck["g2id"]; isz = ck["args"]["image_size"]
    real_id = g2id["real"]
    model = MultiNet(ck["args"]["backbone"], len(g2id)).to(dev)
    model.load_state_dict(ck["model"]); model.eval()

    rows = [r for r in csv.DictReader(open(f"{a.root}/manifest.csv", encoding="utf-8")) if r["split"] == "test"]
    print("test:", Counter(r["generator"] for r in rows))
    dl = DataLoader(MultiDataset(a.root, rows, g2id, isz, False), 32, num_workers=2)
    s, y, g = [], [], []
    with torch.no_grad():
        for b in dl:
            logit, _ = model(b["x"].to(dev))
            s.append((1 - torch.softmax(logit.float(), 1)[:, real_id]).cpu().numpy())
            y.append(b["label"].numpy()); g += list(b["gen"])
    s = np.concatenate(s); y = np.concatenate(y); g = np.array(g)
    print(f"\nИТОГ (real vs fake) AUC={roc_auc_score(y, s):.4f}")
    for gname in sorted(set(g)):
        if gname == "real":
            continue
        m, f = g == "real", g == gname
        if m.any() and f.any():
            yy = np.r_[np.zeros(m.sum()), np.ones(f.sum())]
            print(f"  real vs {gname:10s}: AUC={roc_auc_score(yy, np.r_[s[m], s[f]]):.4f}  "
                  f"(real={int(m.sum())}, {gname}={int(f.sum())})")


if __name__ == "__main__":
    main()
