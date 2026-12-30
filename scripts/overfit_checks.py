"""Диагностика переобучения семантической ветви.

Проверки:
  (a) AUC на train-подвыборке vs val vs test          -> тип 1 (запоминание)
  (b) метаданные-shortcut (размер/JPEG-qtable/цвет/байты) -> тип 3
  (c) kNN + linear-probe по эмбеддингам               -> качество представления
  (d) near-dup: ближайший train-сосед по эмбеддингу   -> запоминание/дубликаты
  (e) label-shuffle контроль                          -> санитарный тест

    python scripts/overfit_checks.py --ckpt runs/faces_v2/best.pt --root data_full
"""
from __future__ import annotations

import argparse
import csv
import os
import random
import sys

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_manifest as tm  # noqa: E402


class EmbDataset(Dataset):
    def __init__(self, root, rows, image_size):
        self.root = root; self.rows = rows
        self.tf_g, self.tf_l = tm.build_transforms(image_size, image_size, train=False)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        im = Image.open(os.path.join(self.root, r["path"])).convert("RGB")
        return {"global": self.tf_g(im), "local": self.tf_l(im),
                "label": torch.tensor(int(r["label"])), "i": i}


def embeddings(model, rows, root, image_size, device, bs=16):
    ds = EmbDataset(root, rows, image_size)
    dl = DataLoader(ds, bs, shuffle=False, num_workers=2)
    E, Y = [], []
    with torch.no_grad():
        for b in dl:
            E.append(model(b["global"].to(device), b["local"].to(device)).float().cpu().numpy())
            Y.append(b["label"].numpy())
    return np.concatenate(Y), np.concatenate(E)


def meta_feats(path):
    raw = open(path, "rb").read()
    size = len(raw)
    im = Image.open(path)
    qflat = np.zeros(128, dtype=np.float32)
    q = getattr(im, "quantization", None)
    if q:
        vals = []
        for k in sorted(q):
            vals += list(q[k])
        vals = vals[:128]
        qflat[:len(vals)] = vals
    arr = np.asarray(im.convert("RGB")).reshape(-1, 3).astype(np.float32)
    mean, std = arr.mean(0), arr.std(0)
    bh = np.bincount(np.frombuffer(raw[:8192], dtype=np.uint8), minlength=256).astype(np.float32)
    bh /= bh.sum()
    hists = [np.histogram(arr[:, c], bins=16, range=(0, 255))[0] / len(arr) for c in range(3)]
    return np.concatenate([[size], mean, std, qflat, bh, *hists])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/faces_v2/best.pt")
    ap.add_argument("--root", default="data_full")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--n", type=int, default=3000)
    args = ap.parse_args()
    device = args.device if torch.cuda.is_available() else "cpu"

    ck = torch.load(args.ckpt, map_location="cpu")
    a = ck.get("args", {}); isz = a.get("image_size", 160)
    model = tm.OmniDFAModel(a.get("backbone", "convnext_tiny"), False,
                            embed_dim=a.get("embed_dim", 128),
                            dual_path=bool(a.get("dual_path", 1))).to(device)
    model.load_state_dict(ck["model"]); model.eval()

    rows = list(csv.DictReader(open(os.path.join(args.root, "manifest.csv"), encoding="utf-8")))
    rng = random.Random(0)
    tr = [r for r in rows if r["split"] == "train"]; rng.shuffle(tr); tr = tr[:args.n]
    va = [r for r in rows if r["split"] == "val"][:args.n]
    te = [r for r in rows if r["split"] == "test"][:args.n]
    print(f"n={len(tr)}/{len(va)}/{len(te)}  device={device}")

    from sklearn.metrics import roc_auc_score
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline

    # (a) train vs val vs test по скору семантики
    print("\n=== (a) скор семантики: train / val / test ===")
    for tag, rs in [("train", tr), ("val", va), ("test", te)]:
        y, E = embeddings(model, rs, args.root, isz, device)
        # скор = расстояние до центра
        c = ck["center"].to(device)
        z = torch.nn.functional.normalize(torch.tensor(E, device=device), dim=1)
        cc = torch.nn.functional.normalize(c.float(), dim=0)
        d = torch.acos((z @ cc).clamp(-1 + 1e-6, 1 - 1e-6)).cpu().numpy()
        print(f"  {tag:5s}: AUC={roc_auc_score(y, d):.4f}")

    # эмбеддинги train/test для (c),(d),(e)
    ytr, Etr = embeddings(model, tr, args.root, isz, device)
    yte, Ete = embeddings(model, te, args.root, isz, device)

    # (c) kNN и linear-probe
    print("\n=== (c) представление: kNN / linear-probe по эмбеддингам ===")
    from sklearn.neighbors import KNeighborsClassifier
    knn = KNeighborsClassifier(n_neighbors=5, metric="cosine").fit(Etr, ytr)
    print(f"  kNN(k=5) test AUC = {roc_auc_score(yte, knn.predict_proba(Ete)[:,1]):.4f}")
    lp = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(Etr, ytr)
    print(f"  linear-probe test AUC = {roc_auc_score(yte, lp.predict_proba(Ete)[:,1]):.4f}")

    # (d) near-dup: косинус до ближайшего train-соседа
    print("\n=== (d) near-dup (ближайший train-сосед по эмбеддингу) ===")
    Ztr = Etr / (np.linalg.norm(Etr, axis=1, keepdims=True) + 1e-9)
    Zte = Ete / (np.linalg.norm(Ete, axis=1, keepdims=True) + 1e-9)
    sim = Zte @ Ztr.T
    nn = sim.max(1)
    print(f"  cos(тест, ближайший train): mean={nn.mean():.3f}  доля>0.95: {(nn>0.95).mean():.3f}  доля>0.99: {(nn>0.99).mean():.3f}")

    # (e) label-shuffle контроль
    print("\n=== (e) label-shuffle контроль ===")
    ysh = np.random.RandomState(0).permutation(ytr)
    lp_sh = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(Etr, ysh)
    print(f"  shuffled-label linear-probe test AUC = {roc_auc_score(yte, lp_sh.predict_proba(Ete)[:,1]):.4f} (ожидается ~0.5)")

    # (b) метаданные-shortcut
    print("\n=== (b) метаданные-shortcut (размер/JPEG-qtable/цвет/байты) ===")
    Xm, ym = [], []
    for r in te[:1500]:
        try:
            Xm.append(meta_feats(os.path.join(args.root, r["path"]))); ym.append(int(r["label"]))
        except Exception:
            pass
    Xm = np.nan_to_num(np.array(Xm)); ym = np.array(ym)
    from sklearn.model_selection import cross_val_predict
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    p = cross_val_predict(clf, Xm, ym, cv=5, method="predict_proba")[:, 1]
    print(f"  метаданные 5-fold AUC = {roc_auc_score(ym, p):.4f}  (высокий => есть не-причинный shortcut)")


if __name__ == "__main__":
    main()
