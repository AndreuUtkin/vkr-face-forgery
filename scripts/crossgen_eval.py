"""Кросс-генераторная оценка: семантика / частотная ветвь / ансамбль (P0.1, P1.7).

Порог из val на data_full; скоры на data_cross по каждому генератору.
    python scripts/crossgen_eval.py --sem runs/faces_v2/best.pt --freq runs/faces_v2/freq2v2.pt \
        --cross data_cross --calib-root data_full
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


def sem_scores(model, center, rows, root, device, image_size, bs=32):
    ds = tm.ManifestDataset(root, rows, "none", 0.3, "cpu", image_size, image_size, train=False)
    dl = DataLoader(ds, bs, shuffle=False, num_workers=3); s = []
    with torch.no_grad():
        for b in dl:
            emb = model(b["global"].to(device), b["local"].to(device))
            s.append(tm.angular_distance(emb, center).cpu().numpy())
    return np.concatenate(s)


def freq_scores(freq, rows, root, device, size, bs=64):
    dl = DataLoader(RawDataset(root, rows, size), bs, shuffle=False, num_workers=4); s = []
    with torch.no_grad():
        for b in dl:
            s.append(freq(b["x"].to(device)).cpu().numpy())
    return np.concatenate(s)


def z(x, mu, sd):
    return (x - mu) / (sd + 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sem", default="runs/faces_v2/best.pt")
    ap.add_argument("--freq", default=None)
    ap.add_argument("--cross", default="data_cross")
    ap.add_argument("--calib-root", default="data_full")
    ap.add_argument("--w_freq", type=float, default=0.5)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    device = args.device if torch.cuda.is_available() else "cpu"

    ck = torch.load(args.sem, map_location="cpu"); a = ck.get("args", {})
    isz = a.get("image_size", 160)
    model = tm.OmniDFAModel(a.get("backbone", "convnext_tiny"), False,
                            embed_dim=a.get("embed_dim", 128),
                            dual_path=bool(a.get("dual_path", 1))).to(device)
    model.load_state_dict(ck["model"]); model.eval()
    center = ck["center"].to(device)

    freq = None
    if args.freq:
        fck = torch.load(args.freq, map_location="cpu")
        freq = FreqNet2(int(fck.get("size", 256))).to(device)
        freq.load_state_dict(fck["model"]); freq.eval()
        fsize = int(fck.get("size", 256))

    # калибровка на val (data_full): пороги sem, freq и z-статистики
    crows = [r for r in csv.DictReader(open(os.path.join(args.calib_root, "manifest.csv"), encoding="utf-8"))
             if r["split"] == "val"]
    yv = np.array([int(r["label"]) for r in crows])
    sv = sem_scores(model, center, crows, args.calib_root, device, isz)
    thr_sem = tm.metrics_report(yv, sv)["thr"]
    mu_s, sd_s = sv.mean(), sv.std()
    if freq:
        fv = freq_scores(freq, crows, args.calib_root, device, fsize)
        thr_freq = tm.metrics_report(yv, fv)["thr"]; mu_f, sd_f = fv.mean(), fv.std()
    print(f"val: sem AUC={tm.metrics_report(yv, sv)['roc_auc']:.4f} thr_sem={thr_sem:.3f}")

    rows = list(csv.DictReader(open(os.path.join(args.cross, "manifest.csv"), encoding="utf-8")))
    reals = [r for r in rows if int(r["label"]) == 0]
    by_gen = defaultdict(list)
    for r in rows:
        if int(r["label"]) == 1:
            by_gen[r["generator"]].append(r)

    sr = sem_scores(model, center, reals, args.cross, device, isz)
    fr = freq_scores(freq, reals, args.cross, device, fsize) if freq else None
    print(f"\n### Кросс-генераторный тест (real={len(reals)}, генераторов={len(by_gen)}) ###")
    for gen, frows in sorted(by_gen.items()):
        sf = sem_scores(model, center, frows, args.cross, device, isz)
        y = np.concatenate([np.zeros(len(sr)), np.ones(len(sf))])
        s = np.concatenate([sr, sf])
        line = f"  vs {gen:14s}: sem AUC={tm.metrics_report(y, s)['roc_auc']:.4f}"
        if freq:
            ff = freq_scores(freq, frows, args.cross, device, fsize)
            f = np.concatenate([fr, ff])
            ens = z(s, mu_s, sd_s) + args.w_freq * z(f, mu_f, sd_f)
            line += (f" | freq AUC={tm.metrics_report(y, f)['roc_auc']:.4f}"
                     f" | ens AUC={tm.metrics_report(y, ens)['roc_auc']:.4f}")
        print(line)


if __name__ == "__main__":
    main()
