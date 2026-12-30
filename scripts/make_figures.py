"""Генерация рисунков для отчёта. Числа берутся из results.json (единый источник).

Рисунки -> figures/*.png: roc_test, score_hist, training, robustness, ablation, pipeline.
(architecture.png и freq_arch.png строит make_arch.py.)
"""
from __future__ import annotations

import csv
import json
import os
import random
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_manifest as tm  # noqa: E402

ROOT = "data_full"
FIG = "figures"
os.makedirs(FIG, exist_ok=True)
device = "cuda" if torch.cuda.is_available() else "cpu"
RES = json.load(open("results.json", encoding="utf-8"))
ROWS = list(csv.DictReader(open(os.path.join(ROOT, "manifest.csv"), encoding="utf-8")))


def sem_scores(ckpt, rows):
    ck = torch.load(ckpt, map_location="cpu")
    a = ck.get("args", {}); isz = a.get("image_size", 160)
    model = tm.OmniDFAModel(a.get("backbone", "convnext_tiny"), False,
                            embed_dim=a.get("embed_dim", 128),
                            dual_path=bool(a.get("dual_path", 1))).to(device)
    model.load_state_dict(ck["model"]); model.eval()
    center = ck["center"].to(device)
    ds = tm.ManifestDataset(ROOT, rows, "none", 0.3, "cpu", isz, isz, train=False)
    dl = DataLoader(ds, 32, shuffle=False, num_workers=3)
    s, y = [], []
    with torch.no_grad():
        for b in dl:
            emb = model(b["global"].to(device), b["local"].to(device))
            s.append(tm.angular_distance(emb, center).cpu().numpy()); y.append(b["label"].numpy())
    return np.concatenate(y), np.concatenate(s)


def probe_scores(rows_tr, rows_te):
    import timm
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    bb = timm.create_model("convnext_tiny", pretrained=True, num_classes=0).to(device).eval()

    def feats(rs):
        ds = tm.ManifestDataset(ROOT, rs, "none", 0.3, "cpu", 160, 160, train=False)
        dl = DataLoader(ds, 64, shuffle=False, num_workers=3); F, Y = [], []
        with torch.no_grad():
            for b in dl:
                F.append(bb(b["global"].to(device)).float().cpu().numpy()); Y.append(b["label"].numpy())
        return np.concatenate(Y), np.concatenate(F)

    ytr, Xtr = feats(rows_tr); yt, Xt = feats(rows_te)
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(Xtr, ytr)
    return yt, clf.predict_proba(Xt)[:, 1]


def roc(y, s):
    from sklearn.metrics import roc_curve, roc_auc_score
    fpr, tpr, _ = roc_curve(y, s)
    return fpr, tpr, roc_auc_score(y, s)


def main():
    te = [r for r in ROWS if r["split"] == "test"]
    tr = [r for r in ROWS if r["split"] == "train"]
    print("скоры sem на test ...")
    y_h, s_h = sem_scores("runs/hemg_base/best.pt", te)
    y_v, s_v = sem_scores("runs/faces_v2/best.pt", te)
    # probe на той же выборке, что linear_probe.py (8000/класс, seed 42)
    rr = random.Random(42); by = {0: [], 1: []}
    for r in tr:
        by[int(r["label"])].append(r)
    tr_s = []
    for lab in (0, 1):
        tr_s += rr.sample(by[lab], min(8000, len(by[lab])))
    try:
        y_p, s_p = probe_scores(tr_s, te)
    except Exception as e:  # noqa: BLE001
        print("probe пропущен:", e); y_p, s_p = None, None

    # 1) ROC
    plt.figure(figsize=(6, 5.2))
    series = [("hemg_base (арт)", y_h, s_h, "#d62728"), ("faces_v2 (наш)", y_v, s_v, "#1f77b4")]
    if s_p is not None:
        series.append(("linear probe", y_p, s_p, "#2ca02c"))
    for tag, y, s, c in series:
        fpr, tpr, auc = roc(y, s)
        plt.plot(fpr, tpr, color=c, label=f"{tag}  AUC={auc:.4f}")
    plt.plot([0, 1], [0, 1], "--", color="gray", lw=1)
    plt.xlabel("FPR"); plt.ylabel("TPR"); plt.title("ROC на тесте (10 000)")
    plt.legend(loc="lower right", fontsize=9); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(f"{FIG}/roc_test.png", dpi=140); plt.close()

    # 2) распределение скоров
    plt.figure(figsize=(6, 4))
    plt.hist(s_v[y_v == 0], bins=60, alpha=0.6, label="real", color="#2ca02c")
    plt.hist(s_v[y_v == 1], bins=60, alpha=0.6, label="fake", color="#d62728")
    plt.xlabel("угловое расстояние"); plt.ylabel("частота")
    plt.title("faces_v2: распределение скоров (тест)"); plt.legend(); plt.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(f"{FIG}/score_hist.png", dpi=140); plt.close()

    # 3) кривые обучения
    mrows = list(csv.DictReader(open("runs/faces_v2/metrics.csv", encoding="utf-8")))
    ep = [int(r["epoch"]) for r in mrows]
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    ax[0].plot(ep, [float(r["loss"]) for r in mrows], "-o"); ax[0].set_title("loss (train)")
    ax[1].plot(ep, [float(r["roc_auc"]) for r in mrows], "-o", color="#1f77b4"); ax[1].set_title("ROC AUC (val)")
    ax[2].plot(ep, [float(r["acc"]) for r in mrows], "-o", color="#2ca02c"); ax[2].set_title("ACC (val)")
    for a in ax: a.set_xlabel("эпоха"); a.grid(alpha=0.3)
    plt.suptitle("faces_v2: обучение (warm-start, честные сплиты)"); plt.tight_layout()
    plt.savefig(f"{FIG}/training.png", dpi=140); plt.close()

    # 4) робастность (из results.json)
    rb = RES["robustness"]
    keys = ["none", "jpeg90", "jpeg70", "jpeg50", "resize", "blur"]
    vals = [rb[k] for k in keys]
    plt.figure(figsize=(6, 3.8)); plt.bar(keys, vals, color="#1f77b4")
    plt.ylim(0.95, 1.005); plt.ylabel("ROC AUC"); plt.title("Робастность faces_v2 (тест)")
    for i, v in enumerate(vals): plt.text(i, v + 0.002, f"{v:.3f}", ha="center", fontsize=8)
    plt.grid(alpha=0.3, axis="y"); plt.tight_layout(); plt.savefig(f"{FIG}/robustness.png", dpi=140); plt.close()

    # 5) ablation (из results.json)
    sem_auc = RES["faces_v2"]["test_auc"]; fr_auc = RES["freq2"]["test_auc"]; st_auc = RES["stack"]["test_auc"]
    plt.figure(figsize=(5, 3.8)); plt.bar(["sem", "freq", "sem+freq"], [sem_auc, fr_auc, st_auc],
                                          color=["#1f77b4", "#ff7f0e", "#2ca02c"])
    plt.ylim(0.5, 1.02); plt.ylabel("ROC AUC (тест)"); plt.title("Ablation ветвей")
    for i, v in enumerate([sem_auc, fr_auc, st_auc]): plt.text(i, v + 0.01, f"{v:.4f}", ha="center", fontsize=8)
    plt.grid(alpha=0.3, axis="y"); plt.tight_layout(); plt.savefig(f"{FIG}/ablation.png", dpi=140); plt.close()

    # 6) схема пайплайна (face-crop НЕ используется; частотная ветвь берёт СЫРОЕ изображение)
    fig, ax = plt.subplots(figsize=(10, 4.4)); ax.axis("off")
    ax.set_xlim(0, 9.2); ax.set_ylim(0, 4.1)
    def box(x, y, w, h, t, c="#eef3fb", fs=8.5):
        ax.add_patch(plt.Rectangle((x, y), w, h, fc=c, ec="k")); ax.text(x+w/2, y+h/2, t, ha="center", va="center", fontsize=fs)
    def arr(a, b): ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="->", lw=1.2))
    box(0.02, 1.7, 1.9, 0.9, "Вход\nизображение (сырое)")
    box(2.3, 2.4, 2.0, 0.9, "Семантическая ветвь\nresize 160 + ConvNeXt→128", "#dbe7fb")
    box(2.3, 0.6, 2.0, 0.9, "Частотная ветвь\nDCT/FFT (родное разрешение)", "#fff2d6")
    box(4.9, 1.5, 1.9, 1.0, "Скоры\n(расстояние / логит)", "#eef3fb")
    box(7.3, 1.5, 1.6, 1.0, "Валидация\nval-порог / γ", "#ffe3e3")
    arr((1.95, 2.15), (2.3, 2.85)); arr((1.95, 2.15), (2.3, 1.05))
    arr((4.3, 2.85), (4.9, 2.2)); arr((4.3, 1.05), (4.9, 1.8))
    arr((6.8, 2.0), (7.3, 2.0))
    ax.text(5, 3.6, "Пайплайн детектора (лица); face-aware кроп не применялся — датасет выровнен", ha="center", fontsize=9.5)
    plt.tight_layout(); plt.savefig(f"{FIG}/pipeline.png", dpi=140); plt.close()

    print("рисунки готовы ->", FIG)


if __name__ == "__main__":
    main()
