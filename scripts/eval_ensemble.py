"""Ablation-оценка: семантическая ветвь / частотная / ансамбль.

    python scripts/eval_ensemble.py --sem runs/faces_ft/best.pt --freq runs/faces_ft/freq.pt \
        --real data_indep/data/real --fake data_indep/data/fake
    python scripts/eval_ensemble.py --sem runs/faces_ft/best.pt --freq runs/faces_ft/freq.pt \
        --root data_faces --split val
"""
from __future__ import annotations

import argparse
import csv as _csv
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import train_manifest as tm  # noqa: E402
import eval_ckpt  # noqa: E402
from train_freq import FreqNet  # noqa: E402


def z(x):
    x = np.asarray(x, float)
    return (x - x.mean()) / (x.std() + 1e-8)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sem", required=True)
    ap.add_argument("--freq", required=True)
    ap.add_argument("--w_freq", type=float, default=0.5)
    ap.add_argument("--root", default=None)
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--split", choices=["all", "val", "train"], default="val")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--real", nargs="*", default=None)
    ap.add_argument("--fake", nargs="*", default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch", type=int, default=24)
    args = ap.parse_args()

    device = args.device
    sem_ck = torch.load(args.sem, map_location="cpu")
    a = sem_ck.get("args", {})
    image_size = a.get("image_size", 176)
    backbone = a.get("backbone", "convnext_tiny")
    embed_dim = a.get("embed_dim", 128)
    dual_path = bool(a.get("dual_path", 1))
    center = sem_ck["center"].to(device)

    sem = tm.OmniDFAModel(backbone, False, embed_dim=embed_dim, dual_path=dual_path).to(device)
    sem.load_state_dict(sem_ck["model"]); sem.eval()

    freq_ck = torch.load(args.freq, map_location="cpu")
    freq = FreqNet(int(freq_ck.get("spectrum_size", image_size))).to(device)
    freq.load_state_dict(freq_ck["model"]); freq.eval()

    items = []
    if args.data_dir:
        items += [(p, 0) for p in eval_ckpt._expand([os.path.join(args.data_dir, "real")])]
        items += [(p, 1) for p in eval_ckpt._expand([os.path.join(args.data_dir, "fake")])]
    if args.real:
        items += [(p, 0) for p in eval_ckpt._expand(args.real)]
    if args.fake:
        items += [(p, 1) for p in eval_ckpt._expand(args.fake)]
    if args.root:
        man = args.manifest or os.path.join(args.root, "manifest.csv")
        rows = list(_csv.DictReader(open(man, encoding="utf-8")))
        if args.split != "all":
            tr, va = tm.split_rows(rows, 0.15, a.get("seed", 42))
            rows = va if args.split == "val" else tr
        items += [(os.path.join(args.root, r["path"]), int(r["label"])) for r in rows]

    ds = eval_ckpt.ListDataset(items, image_size, image_size, "none", 0.3)
    dl = DataLoader(ds, batch_size=args.batch, shuffle=False, num_workers=2)

    sem_s, freq_s, y = [], [], []
    with torch.no_grad():
        for b in dl:
            g = b["global"].to(device)
            l = b["local"].to(device)
            sem_s.append(tm.angular_distance(sem(g, l), center).cpu().numpy())
            logit, _ = freq(g)
            freq_s.append(logit.cpu().numpy())
            y.append(b["label"].numpy())
    y = np.concatenate(y); sem_s = np.concatenate(sem_s); freq_s = np.concatenate(freq_s)

    print(f"примеров: {len(y)} (real={int((y==0).sum())} fake={int((y==1).sum())}) device={device}")
    ms = tm.metrics_report(y, sem_s)
    mf = tm.metrics_report(y, freq_s)
    me = tm.metrics_report(y, z(sem_s) + args.w_freq * z(freq_s))
    print(f"  [sem ] {tm.fmt(ms)}")
    print(f"  [freq] {tm.fmt(mf)}")
    print(f"  [ens ] {tm.fmt(me)}   (w_freq={args.w_freq})")


if __name__ == "__main__":
    main()
