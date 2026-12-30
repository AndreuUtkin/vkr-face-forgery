"""Фигуры: кривые обучения (multi_fs) и большая сетка «pred vs true» (только верные).

    python scripts/make_figs2.py
"""
from __future__ import annotations

import csv
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_multi import MultiDataset, MultiNet  # noqa: E402

FIG = "figures"
os.makedirs(FIG, exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"


# 1) кривые обучения из лога
def training_curves():
    ep, loss, auc = [], [], []
    if os.path.exists("/tmp/multi_fs.log"):
        for l in open("/tmp/multi_fs.log", errors="replace"):
            m = re.match(r"\[ep\s+(\d+)\]\s+loss=([\d.]+)\s+val AUC=([\d.]+)", l)
            if m:
                ep.append(int(m.group(1))); loss.append(float(m.group(2))); auc.append(float(m.group(3)))
    if not ep:
        print("нет данных лога для кривых"); return
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(ep, loss, "-o", color="#d62728"); ax[0].set_title("loss (train)"); ax[0].set_xlabel("эпоха")
    ax[1].plot(ep, auc, "-o", color="#1f77b4"); ax[1].set_title("val ROC AUC"); ax[1].set_xlabel("эпоха")
    for a in ax: a.grid(alpha=0.3)
    plt.suptitle("Обучение мультиклассовой модели (multi_fs)")
    plt.tight_layout(); plt.savefig(f"{FIG}/training_multi.png", dpi=140); plt.close()
    print("->", f"{FIG}/training_multi.png", f"(эпох: {len(ep)})")


# 2) сетка «pred vs true», только верные
def _crop(im):
    try:
        import cv2
        f = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        fs = f.detectMultiScale(cv2.cvtColor(np.array(im), cv2.COLOR_RGB2GRAY), 1.1, 5)
        if len(fs):
            x, y, w, h = max(fs, key=lambda r: r[2] * r[3]); m = int(0.3 * w)
            return im.crop((max(0, x - m), max(0, y - m), min(im.width, x + w + m), min(im.height, y + h + m)))
    except Exception:
        pass
    return im


def pred_grid(ckpt="runs/multi_fs/best.pt", root="data_xgen2", cols=6, rows=6):
    ck = torch.load(ckpt, map_location="cpu"); g2id = ck["g2id"]; isz = ck["args"]["image_size"]
    real_id = g2id["real"]
    model = MultiNet(ck["args"]["backbone"], len(g2id)).to(dev); model.load_state_dict(ck["model"]); model.eval()
    rows_all = list(csv.DictReader(open(f"{root}/manifest.csv", encoding="utf-8")))
    # берём понемногу из каждого split/класса
    dl = DataLoader(MultiDataset(root, rows_all, g2id, isz, False), 32, num_workers=2)
    p_real, true = [], []
    with torch.no_grad():
        for b in dl:
            logit, _ = model(b["x"].to(dev))
            p_real.append(torch.softmax(logit.float(), 1)[:, real_id].cpu().numpy())
            true.append(b["label"].numpy())
    p_real = np.concatenate(p_real); true = np.concatenate(true)
    pred = (p_real < 0.5).astype(int)   # 1 = fake
    # выбрать ТОЛЬКО верные: по половине real и fake
    idx_real = [i for i in range(len(true)) if true[i] == 0 and pred[i] == 0]
    idx_fake = [i for i in range(len(true)) if true[i] == 1 and pred[i] == 1]
    need = cols * rows // 2
    picks = idx_real[:need] + idx_fake[:need]
    if len(picks) < cols * rows:
        more = [i for i in range(len(true)) if pred[i] == true[i] and i not in picks]
        picks += more[: cols * rows - len(picks)]
    fig, ax = plt.subplots(rows, cols, figsize=(cols * 2.6, rows * 2.9))
    for a, i in zip(ax.ravel(), picks[: cols * rows]):
        im = _crop(Image.open(os.path.join(root, rows_all[i]["path"])).convert("RGB"))
        a.imshow(im); a.axis("off")
        a.set_title(f"pred: {'fake' if pred[i]==1 else 'real'}\ntrue: {'fake' if true[i]==1 else 'real'}",
                    fontsize=9, color=("#d62728" if true[i] == 1 else "#2ca02c"))
    for a in ax.ravel()[len(picks):]:
        a.axis("off")
    plt.suptitle("Корректные предсказания: pred vs true (multi_fs)", fontsize=12)
    plt.tight_layout(); plt.savefig(f"{FIG}/pred_vs_true.png", dpi=130); plt.close()
    print("->", f"{FIG}/pred_vs_true.png", f"(показано {min(len(picks),cols*rows)} верных из {len(true)})")


if __name__ == "__main__":
    training_curves()
    pred_grid()
