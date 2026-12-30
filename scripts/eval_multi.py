"""Оценка мультиклассового чекпоинта на test (real vs каждый отложенный генератор).

Скоры «фейковости»:
  sem     = 1 − P(real)                          (основной open-set скор)
  maxfake = max_{k≠real} P(k)                    (концентрация на одном генераторе)
  energy  = logsumexp(logits)                    (больше = дальше от обученного распределения)
  entropy = H(softmax)                           (неуверенность)
  mahal   = диагональная махаланобис-дистанция фич до реальных из train (если есть в чекпоинте)
  freq    = logit частотной ветви (если обучена с --freq 1)
  ens     = z(sem) + w·z(freq) (z-нормировка из val, хранится в чекпоинте)

    python scripts/eval_multi.py --ckpt runs/multi_fs/best.pt --root data_xgen2
    python scripts/eval_multi.py --ckpt ... --root ... --json out.json
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_multi import MultiDataset, MultiNet, _z  # noqa: E402
from freq2 import FreqNet2  # noqa: E402
from sklearn.metrics import roc_auc_score, roc_curve  # noqa: E402


def tpr_at_fpr(y, s, target=0.01):
    fpr, tpr, _ = roc_curve(np.asarray(y).astype(int), np.asarray(s, float))
    idx = np.searchsorted(fpr, target, side="right") - 1
    idx = max(0, min(idx, len(tpr) - 1))
    return float(tpr[idx])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/multi_fs/best.pt")
    ap.add_argument("--root", default="data_xgen2")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    dev = a.device if torch.cuda.is_available() else "cpu"
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    g2id = ck["g2id"]; isz = ck["args"]["image_size"]
    real_id = g2id["real"]
    model = MultiNet(ck["args"]["backbone"], len(g2id), pretrained=False).to(dev)
    model.load_state_dict(ck["model"]); model.eval()
    use_freq = "freq" in ck
    freq = None
    if use_freq:
        fsz = ck.get("freq_size", ck["args"].get("freq_size", 256))
        freq = FreqNet2(fsz).to(dev)
        freq.load_state_dict(ck["freq"]); freq.eval()
        ens = ck["ens"]
    stats = ck.get("stats")

    rows = [r for r in csv.DictReader(open(f"{a.root}/manifest.csv", encoding="utf-8")) if r["split"] == "test"]
    print("test:", Counter(r["generator"] for r in rows))
    dl = DataLoader(MultiDataset(a.root, rows, g2id, isz, False, ck.get("freq_size", 0) if use_freq else 0),
                    32, num_workers=a.num_workers)
    sem, mx, en, et, mah, fs, y, g = [], [], [], [], [], [], [], []
    with torch.no_grad():
        for b in dl:
            logit, feat = model(b["x"].to(dev))
            logit = logit.float(); feat = feat.float()
            p = torch.softmax(logit, 1)
            sem.append((1 - p[:, real_id]).cpu().numpy())
            others = [i for i in range(p.shape[1]) if i != real_id]
            mx.append(p[:, others].max(1).values.cpu().numpy() if others else np.zeros(len(p)))
            en.append(torch.logsumexp(logit, 1).cpu().numpy())
            et.append((-(p * torch.log(p + 1e-12)).sum(1)).cpu().numpy())
            if stats:
                mu = torch.tensor(stats["real_mu"], device=feat.device)
                var = torch.tensor(stats["real_var"], device=feat.device)
                mah.append((((feat - mu) ** 2) / var).sum(1).cpu().numpy())
            y.append(b["label"].numpy()); g += list(b["gen"])
            if use_freq:
                fs.append(freq(b["raw"].to(dev)).float().cpu().numpy())
    y = np.concatenate(y); g = np.array(g)
    sem = np.concatenate(sem)
    scores = {"sem": sem, "maxfake": np.concatenate(mx), "energy": np.concatenate(en),
              "entropy": np.concatenate(et)}
    if mah:
        scores["mahal"] = np.concatenate(mah)
    if use_freq:
        f = np.concatenate(fs)
        scores["freq"] = f
        scores["ens"] = _z(sem, ens["sem_mu"], ens["sem_sd"]) + ens["w"] * _z(f, ens["freq_mu"], ens["freq_sd"])

    res = {"overall": {}, "per_generator": {}}
    print("\nИТОГ (real vs fake):")
    for k, v in scores.items():
        auc = roc_auc_score(y, v); t1 = tpr_at_fpr(y, v, 0.01)
        res["overall"][k] = {"auc": float(auc), "tpr_at_fpr1": float(t1)}
        print(f"  {k:8s} AUC={auc:.4f}  TPR@FPR1%={t1:.4f}")
    print("\nПо отложенным генераторам (real vs gen):")
    for gname in sorted(set(g)):
        if gname == "real":
            continue
        m, fm = g == "real", g == gname
        if not (m.any() and fm.any()):
            continue
        yy = np.r_[np.zeros(m.sum()), np.ones(fm.sum())]
        row = {}
        parts = []
        for k, v in scores.items():
            auc = roc_auc_score(yy, np.r_[v[m], v[fm]])
            row[k] = float(auc)
            parts.append(f"{k}={auc:.4f}")
        res["per_generator"][gname] = row
        print(f"  real vs {gname:10s}: " + "  ".join(parts) +
              f"  (real={int(m.sum())}, {gname}={int(fm.sum())})")
    if a.json:
        os.makedirs(os.path.dirname(os.path.abspath(a.json)), exist_ok=True)
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump({"ckpt": a.ckpt, "root": a.root, **res}, f, ensure_ascii=False, indent=2)
        print("json:", a.json)


if __name__ == "__main__":
    main()
