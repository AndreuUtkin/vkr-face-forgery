"""CLIP/DINOv2 + линейный слой: кросс-генераторный тест (шаг 1).

backbone заморожен, обучается только логистическая регрессия на гармонизированных данных.
Печатает таблицу 2 реальных источника × 3 невиданных генератора.

    python scripts/clip_probe.py --model vit_large_patch14_clip_224.openai \
        --train-root data_ham_full --cross-root data_ham_cross
"""
from __future__ import annotations

import argparse
import csv
import os
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
import timm
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score


@torch.no_grad()
def feats(model, tf, paths, device, bs=16):
    out = []
    for i in range(0, len(paths), bs):
        ims = [tf(Image.open(f).convert("RGB")) for f in paths[i:i + bs]]
        x = torch.stack(ims).to(device)
        with torch.autocast(device_type="cuda", enabled=(device == "cuda")):
            v = model(x)
        out.append(F.normalize(v.float(), dim=1).cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="vit_large_patch14_clip_224.openai")
    ap.add_argument("--train-root", default="data_ham_full")
    ap.add_argument("--cross-root", default="data_ham_cross")
    ap.add_argument("--n-train", type=int, default=16000)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    device = args.device if torch.cuda.is_available() else "cpu"

    m = timm.create_model(args.model, pretrained=True, num_classes=0).to(device).eval()
    tf = timm.data.create_transform(**timm.data.resolve_model_data_config(m), is_training=False)
    print(f"model={args.model} device={device}")

    tr = [r for r in csv.DictReader(open(os.path.join(args.train_root, "manifest.csv"), encoding="utf-8"))
          if r["split"] == "train"]
    np.random.default_rng(42).shuffle(tr); tr = tr[:args.n_train]
    Xtr = feats(m, tf, [os.path.join(args.train_root, r["path"]) for r in tr], device)
    ytr = np.array([int(r["label"]) for r in tr])
    clf = LogisticRegression(max_iter=3000).fit(Xtr, ytr)

    def rows_of(root, pred):
        return [r for r in csv.DictReader(open(os.path.join(root, "manifest.csv"), encoding="utf-8")) if pred(r)]

    reals = {
        "RajuFace-test": (args.train_root, rows_of(args.train_root, lambda r: r.get("split") == "test" and r["label"] == "0")[:1500]),
        "CelebA": (args.cross_root, rows_of(args.cross_root, lambda r: r.get("generator") == "real")),
    }
    fakes = defaultdict(list)
    for r in rows_of(args.cross_root, lambda r: int(r["label"]) == 1):
        fakes[r["generator"]].append(r)

    print(f"{'real':16s} {'fake':14s} {'AUC':>7s}")
    for rname, (rroot, rrows) in reals.items():
        Xr = feats(m, tf, [os.path.join(rroot, r["path"]) for r in rrows], device)
        for gname, grows in sorted(fakes.items()):
            Xf = feats(m, tf, [os.path.join(args.cross_root, r["path"]) for r in grows], device)
            p = clf.predict_proba(np.concatenate([Xr, Xf]))[:, 1]
            y = np.r_[np.zeros(len(Xr)), np.ones(len(Xf))]
            print(f"{rname:16s} {gname:14s} {roc_auc_score(y, p):7.4f}")


if __name__ == "__main__":
    main()
