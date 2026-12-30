"""Решающий кросс-тест: real=RajuFace-test vs каждый невиданный фейк (и real=CelebA).

    python scripts/crossreal_eval.py --sem runs/faces_v2/best.pt --freq runs/faces_v2/freq2v2.pt \
        --full-root data_full --cross-root data_cross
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
from freq2 import FreqNet2, RawDataset  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402


def sem_scores(model, center, rows, root, device, isz, bs=32):
    ds = tm.ManifestDataset(root, rows, "none", 0.3, "cpu", isz, isz, train=False)
    dl = DataLoader(ds, bs, shuffle=False, num_workers=3); s = []
    with torch.no_grad():
        for b in dl:
            emb = model(b["global"].to(device), b["local"].to(device))
            s.append(tm.angular_distance(emb, center).cpu().numpy())
    return np.concatenate(s)


def freq_scores(freq, rows, root, device, sz, bs=64):
    dl = DataLoader(RawDataset(root, rows, sz), bs, shuffle=False, num_workers=4); s = []
    with torch.no_grad():
        for b in dl:
            s.append(freq(b["x"].to(device)).cpu().numpy())
    return np.concatenate(s)


def confusion(y, s, thr):
    pred = (s >= thr).astype(int); y = np.asarray(y).astype(int)
    acc = float((pred == y).mean())
    ra = float((pred[y == 0] == 0).mean()) if (y == 0).any() else float("nan")
    fa = float((pred[y == 1] == 1).mean()) if (y == 1).any() else float("nan")
    return acc, ra, fa


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sem", default="runs/faces_v2/best.pt")
    ap.add_argument("--freq", default="runs/faces_v2/freq2v2.pt")
    ap.add_argument("--full-root", default="data_full")
    ap.add_argument("--cross-root", default="data_cross")
    ap.add_argument("--out-suffix", default="")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    device = args.device if torch.cuda.is_available() else "cpu"

    ck = torch.load(args.sem, map_location="cpu"); a = ck.get("args", {}); isz = a.get("image_size", 160)
    model = tm.OmniDFAModel(a.get("backbone", "convnext_tiny"), False,
                            embed_dim=a.get("embed_dim", 128), dual_path=bool(a.get("dual_path", 1))).to(device)
    model.load_state_dict(ck["model"]); model.eval(); center = ck["center"].to(device)
    fck = torch.load(args.freq, map_location="cpu"); sz = int(fck.get("size", 256))
    freq = FreqNet2(sz).to(device); freq.load_state_dict(fck["model"]); freq.eval()

    full = list(csv.DictReader(open(os.path.join(args.full_root, "manifest.csv"), encoding="utf-8")))
    cross = list(csv.DictReader(open(os.path.join(args.cross_root, "manifest.csv"), encoding="utf-8")))

    # пороги из val (data_full)
    valr = [r for r in full if r.get("split") == "val"]
    yv = np.array([int(r["label"]) for r in valr])
    sv = sem_scores(model, center, valr, args.full_root, device, isz)
    fv = freq_scores(freq, valr, args.full_root, device, sz)
    thr_sem = tm.metrics_report(yv, sv)["thr"]; thr_freq = tm.metrics_report(yv, fv)["thr"]
    print(f"thr_sem={thr_sem:.3f} thr_freq={thr_freq:.3f}")

    reals = {
        "RajuFace-test": (args.full_root, [r for r in full if r.get("split") == "test" and r["label"] == "0"][:1500]),
        "CelebA": (args.cross_root, [r for r in cross if r.get("generator") == "real"]),
    }
    fakes = defaultdict(list)
    for r in cross:
        if int(r["label"]) == 1:
            fakes[r["generator"]].append(r)

    print(f"{'real':16s} {'fake':12s} | {'sem AUC':>8s} {'ACC':>6s} {'RA':>6s} {'FA':>6s} "
          f"| {'freq AUC':>8s} {'ACC':>6s} {'RA':>6s} {'FA':>6s}")
    for rname, (rroot, rrows) in reals.items():
        sr = sem_scores(model, center, rrows, rroot, device, isz)
        fr = freq_scores(freq, rrows, rroot, device, sz)
        for gname, grows in sorted(fakes.items()):
            sf = sem_scores(model, center, grows, args.cross_root, device, isz)
            ff = freq_scores(freq, grows, args.cross_root, device, sz)
            y = np.r_[np.zeros(len(sr)), np.ones(len(sf))]
            ss = np.r_[sr, sf]; f_al = np.r_[fr, ff]
            cs = confusion(y, ss, thr_sem); cf = confusion(y, f_al, thr_freq)
            print(f"{rname:16s} {gname:12s} | {roc_auc_score(y, ss):8.4f} {cs[0]:6.3f} {cs[1]:6.3f} {cs[2]:6.3f} "
                  f"| {roc_auc_score(y, f_al):8.4f} {cf[0]:6.3f} {cf[1]:6.3f} {cf[2]:6.3f}")


if __name__ == "__main__":
    main()
