"""Контроль частотной ветви: различает ли она ИСТОЧНИК/домен, а не синтетичность.

Сравниваем реальные CelebA vs реальные RajuFace (оба real, разные источники).
≈0.5 => freq ловит «синтетичность»; ≈1.0 => ловит источник/домен (shortcut).
"""
import csv
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, "scripts")
import train_manifest as tm  # noqa: E402
from freq2 import FreqNet2, RawDataset  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

dev = "cuda" if torch.cuda.is_available() else "cpu"
ck = torch.load("runs/faces_v2/freq2v2.pt", map_location="cpu")
sz = int(ck.get("size", 256))
freq = FreqNet2(sz).to(dev)
freq.load_state_dict(ck["model"]); freq.eval()


def sc(rows, root):
    dl = DataLoader(RawDataset(root, rows, sz), 64, shuffle=False, num_workers=4)
    s = []
    with torch.no_grad():
        for b in dl:
            s.append(freq(b["x"].to(dev)).cpu().numpy())
    return np.concatenate(s)


cel = [r for r in csv.DictReader(open("data_cross/manifest.csv")) if r["generator"] == "real"][:1500]
raj = [r for r in csv.DictReader(open("data_full/manifest.csv"))
       if r["split"] == "test" and r["label"] == "0"][:1500]
sc_c, sc_r = sc(cel, "data_cross"), sc(raj, "data_full")
y = np.r_[np.zeros(len(sc_c)), np.ones(len(sc_r))]; s = np.r_[sc_c, sc_r]
print(f"КОНТРОЛЬ freq: CelebA-real vs RajuFace-real -> AUC={roc_auc_score(y, s):.4f}")
print("≈0.5 => freq ловит синтетичность (хорошо); ≈1.0 => ловит источник/домен (shortcut)")
