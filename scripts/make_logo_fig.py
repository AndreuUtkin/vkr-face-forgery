"""Рисунок для отчёта: сравнение ветвей sem / freq / ens на отложенных семействах (LOGO).

Числа — из runs/logo_freq/*/eval.json (Colab, seed 42, --freq 1).
    python scripts/make_logo_fig.py
"""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HOLDOUTS = ["faceswap", "stylegan2", "diffusion", "rajugan"]
DATA = {
    "sem": {"auc": [0.9674, 0.9320, 0.9098, 0.8377], "tpr": [0.4967, 0.3692, 0.4050, 0.2907]},
    "freq": {"auc": [0.7698, 0.8163, 0.9649, 0.3961], "tpr": [0.3108, 0.1350, 0.4975, 0.0003]},
    "ens": {"auc": [0.9330, 0.9505, 0.9791, 0.6781], "tpr": [0.5158, 0.4225, 0.8092, 0.1692]},
}
COLORS = {"sem": "#1f77b4", "freq": "#ff7f0e", "ens": "#2ca02c"}
LABELS = {"sem": "sem", "freq": "freq", "ens": "ens = z(sem)+w·z(freq)"}

x = np.arange(len(HOLDOUTS))
w = 0.26

fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
for ax, key, title, ylim in [
    (axes[0], "auc", "ROC AUC на отложенном семействе", (0, 1.08)),
    (axes[1], "tpr", "TPR при FPR = 1 %", (0, 1.08)),
]:
    for j, name in enumerate(["sem", "freq", "ens"]):
        vals = DATA[name][key]
        bars = ax.bar(x + (j - 1) * w, vals, w, label=LABELS[name], color=COLORS[name], alpha=0.92)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}",
                    ha="center", va="bottom", fontsize=7.2, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels(HOLDOUTS, fontsize=9)
    ax.set_ylim(*ylim)
    ax.set_ylabel(title)
    ax.grid(alpha=0.3, axis="y")
    ax.axhline(0.5, color="gray", lw=1, ls="--")
axes[0].legend(loc="upper right", fontsize=8, framealpha=0.9)
plt.suptitle("LOGO (seed 42, --freq 1): семантическая ветвь, частотная ветвь и ансамбль", fontsize=10.5)
plt.tight_layout()
out = os.path.join("figures", "logo_branches.png")
os.makedirs("figures", exist_ok=True)
plt.savefig(out, dpi=150)
plt.close()
print("->", out)
