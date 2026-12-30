"""Контроль частотной ветви: различает ли она ИСТОЧНИК/домен, а не синтетичность.

Сравниваем реальные CelebA vs реальные RajuFace (оба real, разные источники).
    python scripts/control_freq.py --freq runs/faces_v2/freq_ham.pt --full-root data_ham_full --cross-root data_ham_cross
"""
import argparse
import csv
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, "scripts")
import train_manifest as tm  # noqa: E402
from freq2 import FreqNet2, RawDataset  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--freq", default="runs/faces_v2/freq2v2.pt")
ap.add_argument("--full-root", default="data_full")
ap.add_argument("--cross-root", default="data_cross")
ap.add_argument("--device", default="cuda")
a = ap.parse_args()
dev = a.device if torch.cuda.is_available() else "cpu"
ck = torch.load(a.freq, map_location="cpu")
sz = int(ck.get("size", 256))
freq = FreqNet2(sz).to(dev); freq.load_state_dict(ck["model"]); freq.eval()


def sc(rows, root):
    dl = DataLoader(RawDataset(root, rows, sz), 64, shuffle=False, num_workers=4)
    s = []
    with torch.no_grad():
        for b in dl:
            s.append(freq(b["x"].to(dev)).cpu().numpy())
    return np.concatenate(s)


cel = [r for r in csv.DictReader(open(f"{a.cross_root}/manifest.csv")) if r["generator"] == "real"][:1500]
raj = [r for r in csv.DictReader(open(f"{a.full_root}/manifest.csv"))
       if r["split"] == "test" and r["label"] == "0"][:1500]
sc_c, sc_r = sc(cel, a.cross_root), sc(raj, a.full_root)
y = np.r_[np.zeros(len(sc_c)), np.ones(len(sc_r))]; s = np.r_[sc_c, sc_r]
print(f"КОНТРОЛЬ freq({a.freq}): CelebA-real vs RajuFace-real -> AUC={roc_auc_score(y, s):.4f}")
print("≈0.5 => ловит синтетичность; ≈1.0 или ≈0 => чувствует источник")
