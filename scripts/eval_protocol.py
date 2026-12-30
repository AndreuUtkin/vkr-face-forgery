"""Корректный протокол оценки чекпоинта.

Принципы:
  * порог классификации (и gamma) калибруются на split=val, затем применяются к split=test;
  * ROC AUC / AP / EER — порог-независимые, считаются отдельно;
  * ACC / F1 / real_acc / fake_acc на тесте — ТОЛЬКО с порогом, выбранным на val;
  * робастность: тест с JPEG/ресайзом/блюром — отдельные метрики.

    python scripts/eval_protocol.py --ckpt runs/faces_big2/best.pt --root data_full
"""
from __future__ import annotations

import argparse
import csv as _csv
import io
import os
import sys

import numpy as np
import torch
from PIL import Image, ImageFilter
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_manifest as tm  # noqa: E402


def jpeg_q(im, q):
    b = io.BytesIO(); im.save(b, "JPEG", quality=q); b.seek(0)
    return Image.open(b).convert("RGB")


def blur_im(im, s):
    return im.filter(ImageFilter.GaussianBlur(s))


def resize_im(im, scale):
    w, h = im.size
    im2 = im.resize((max(8, int(w * scale)), max(8, int(h * scale))), Image.BILINEAR)
    return im2.resize((w, h), Image.BICUBIC)


class ManifestSplitDataset(Dataset):
    def __init__(self, root, rows, image_size, corrupt=None):
        self.root = root
        self.rows = rows
        self.corrupt = corrupt
        self.tf_g, self.tf_l = tm.build_transforms(image_size, image_size, train=False)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        im = Image.open(os.path.join(self.root, r["path"])).convert("RGB")
        if self.corrupt == "jpeg50":
            im = jpeg_q(im, 50)
        elif self.corrupt == "jpeg70":
            im = jpeg_q(im, 70)
        elif self.corrupt == "jpeg90":
            im = jpeg_q(im, 90)
        elif self.corrupt == "blur":
            im = blur_im(im, 1.2)
        elif self.corrupt == "resize":
            im = resize_im(im, 0.5)
        return {"global": self.tf_g(im), "local": self.tf_l(im),
                "label": torch.tensor(int(r["label"]))}


def confusion(y, s, thr):
    pred = (s >= thr).astype(int)
    y = np.asarray(y).astype(int)
    acc = float((pred == y).mean())
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    real_acc = float((pred[y == 0] == 0).mean()) if (y == 0).any() else float("nan")
    fake_acc = float((pred[y == 1] == 1).mean()) if (y == 1).any() else float("nan")
    return dict(acc=acc, f1=f1, real_acc=real_acc, fake_acc=fake_acc, thr=thr)


def tpr_at_fpr(y, s, target=0.01):
    from sklearn.metrics import roc_curve
    fpr, tpr, _ = roc_curve(np.asarray(y).astype(int), np.asarray(s, float))
    idx = np.searchsorted(fpr, target, side="right") - 1
    idx = max(0, min(idx, len(tpr) - 1))
    return float(tpr[idx])


def bootstrap_auc_ci(y, s, n=1000, seed=0):
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(seed)
    y = np.asarray(y).astype(int); s = np.asarray(s, float)
    aucs = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        aucs.append(roc_auc_score(y[idx], s[idx]))
    return float(np.quantile(aucs, 0.025)), float(np.quantile(aucs, 0.975))


def score(model, rows, root, center, device, image_size, corrupt=None, bs=16):
    ds = ManifestSplitDataset(root, rows, image_size, corrupt=corrupt)
    dl = DataLoader(ds, bs, shuffle=False, num_workers=2)
    s, y = [], []
    with torch.no_grad():
        for b in dl:
            emb = model(b["global"].to(device), b["local"].to(device))
            s.append(tm.angular_distance(emb, center).cpu().numpy())
            y.append(b["label"].numpy())
    return np.concatenate(y), np.concatenate(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--root", default="data_full")
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--robustness", action="store_true")
    args = ap.parse_args()

    device = args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu"
    ck = torch.load(args.ckpt, map_location="cpu")
    a = ck.get("args", {})
    image_size = a.get("image_size", 224)
    model = tm.OmniDFAModel(a.get("backbone", "convnext_tiny"), False,
                            embed_dim=a.get("embed_dim", 128),
                            dual_path=bool(a.get("dual_path", 1))).to(device)
    model.load_state_dict(ck["model"]); model.eval()
    center = ck["center"].to(device)
    gamma_ck = float(ck.get("gamma", 0.0))

    man = args.manifest or os.path.join(args.root, "manifest.csv")
    all_rows = list(_csv.DictReader(open(man, encoding="utf-8")))
    val = [r for r in all_rows if r["split"] == "val"]
    test = [r for r in all_rows if r["split"] == "test"]
    print(f"ckpt={args.ckpt}  val={len(val)} test={len(test)}  image_size={image_size} gamma_ckpt={gamma_ck:.4f}")

    # --- калибровка порога на VAL ---
    yv, sv = score(model, val, args.root, center, device, image_size, bs=args.batch)
    mv = tm.metrics_report(yv, sv)                      # best-J на val
    # gamma по Tukey на реальных из val (q3 + 1.5*IQR)
    real = np.sort(sv[yv == 0])
    q1, q3 = np.quantile(real, 0.25), np.quantile(real, 0.75)
    gamma_val = float(q3 + 1.5 * (q3 - q1))
    print(f"[val ] roc_auc={mv['roc_auc']:.4f} eer={mv['eer']:.4f}  "
          f"thr_bestJ={mv['thr']:.4f}  gamma_val(Tukey)={gamma_val:.4f}")

    # --- применение к TEST ---
    yt, st = score(model, test, args.root, center, device, image_size, bs=args.batch)
    mt = tm.metrics_report(yt, st)
    for name, thr in [("thr_val_bestJ", mv["thr"]),
                      ("gamma_val_tukey", gamma_val),
                      ("gamma_ckpt", gamma_ck)]:
        cm = confusion(yt, st, thr)
        print(f"[test|{name}={thr:.3f}] AUC={mt['roc_auc']:.4f} AP={mt['ap']:.4f} EER={mt['eer']:.4f} "
              f"| ACC={cm['acc']:.4f} F1={cm['f1']:.4f} real_acc={cm['real_acc']:.4f} fake_acc={cm['fake_acc']:.4f}")
    tpr = tpr_at_fpr(yt, st, 0.01)
    lo, hi = bootstrap_auc_ci(yt, st, n=1000)
    print(f"[test|stats] TPR@FPR=1% = {tpr:.4f}   ROC AUC 95% CI (bootstrap) = [{lo:.4f}, {hi:.4f}]")

    if args.robustness:
        print("\n[робастность на test, порог=gamma_val_tukey]")
        for corr in ["jpeg90", "jpeg70", "jpeg50", "resize", "blur"]:
            yt, st = score(model, test, args.root, center, device, image_size, corrupt=corr, bs=args.batch)
            mt = tm.metrics_report(yt, st); cm = confusion(yt, st, gamma_val)
            print(f"  {corr:7s}: AUC={mt['roc_auc']:.4f} EER={mt['eer']:.4f} ACC={cm['acc']:.4f}")


if __name__ == "__main__":
    main()
