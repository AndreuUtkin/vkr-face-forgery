"""Независимая оценка чекпоинта на произвольных данных.

Можно подать:
  * каталог с подпапками real/ и fake/  -> --data-dir DIR
  * явные списки файлов               -> --real f1 f2 ... --fake f1 f2 ...
  * манифест как в обучении           -> --root R --manifest M --split all|val|train

Примеры:
    python scripts/eval_ckpt.py --ckpt runs/hemg_base/best.pt --root data_hemg --split val
    python scripts/eval_ckpt.py --ckpt runs/hemg_base/best.pt \
        --real faces/me.jpg --fake faces/AI.jpeg faces/AI2.jpeg
    python scripts/eval_ckpt.py --ckpt runs/hemg_base/best.pt --data-dir /path/cross
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_manifest as tm  # noqa: E402

IMG_EXT = (".jpg", ".jpeg", ".png", ".webp", ".bmp")


def _expand(paths):
    out = []
    for p in paths:
        if os.path.isdir(p):
            out += [f for f in glob.glob(os.path.join(p, "**", "*"), recursive=True)
                    if f.lower().endswith(IMG_EXT)]
        elif os.path.isfile(p):
            out.append(p)
    return sorted(out)


class ListDataset(Dataset):
    def __init__(self, items, image_size, local_crop_size, face_crop, margin):
        self.items = items
        self.face_crop = face_crop
        self.margin = margin
        self.tf_g, self.tf_l = tm.build_transforms(image_size, local_crop_size, train=False)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label = self.items[i]
        img = Image.open(path).convert("RGB")
        if self.face_crop == "mtcnn":
            img = tm.mtcnn_crop(img, self.margin, "cpu")
        return {"global": self.tf_g(img), "local": self.tf_l(img),
                "label": torch.tensor(label), "path": path}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data-dir", default=None, help="каталог с real/ и fake/")
    ap.add_argument("--real", nargs="*", default=None)
    ap.add_argument("--fake", nargs="*", default=None)
    ap.add_argument("--root", default=None)
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--split", choices=["all", "val", "train"], default="all")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda", "auto"])
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--out", default=None, help="csv с предсказаниями")
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu")
    a = ck.get("args", {})
    image_size = a.get("image_size", 224)
    local_crop_size = a.get("local_crop_size", 224)
    face_crop = a.get("face_crop", "none")
    margin = a.get("margin", 0.3)
    backbone = a.get("backbone", "convnext_tiny")
    embed_dim = a.get("embed_dim", 128)
    dual_path = bool(a.get("dual_path", 1))
    gamma = float(ck.get("gamma", 0.0))

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        print("CUDA недоступна -> CPU"); device = "cpu"

    # ---- собрать items ----
    items = []
    if args.data_dir:
        items += [(p, 0) for p in _expand([os.path.join(args.data_dir, "real")])]
        items += [(p, 1) for p in _expand([os.path.join(args.data_dir, "fake")])]
    if args.real:
        items += [(p, 0) for p in _expand(args.real)]
    if args.fake:
        items += [(p, 1) for p in _expand(args.fake)]
    if args.root:
        man = args.manifest or os.path.join(args.root, "manifest.csv")
        import csv as _csv
        rows = list(_csv.DictReader(open(man, encoding="utf-8")))
        if args.split != "all":
            frac = 0.15
            tr, va = tm.split_rows(rows, frac, a.get("seed", 42))
            rows = va if args.split == "val" else tr
        items += [(os.path.join(args.root, r["path"]), int(r["label"])) for r in rows]

    if not items:
        print("не задано ни одного источника данных"); return

    ds = ListDataset(items, image_size, local_crop_size, face_crop, margin)
    dl = DataLoader(ds, batch_size=args.batch, shuffle=False, num_workers=2)

    model = tm.OmniDFAModel(backbone, False, embed_dim=embed_dim, dual_path=dual_path).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    center = ck["center"]

    scores, y_true, paths = [], [], []
    with torch.no_grad():
        for b in dl:
            emb = model(b["global"].to(device), b["local"].to(device))
            scores.append(tm.angular_distance(emb, center.to(device)).cpu().numpy())
            y_true.append(b["label"].numpy())
            paths += list(b["path"])
    y = np.concatenate(y_true); s = np.concatenate(scores)

    print(f"чекпоинт: {args.ckpt}")
    print(f"примеров: {len(y)}  (real={int((y==0).sum())} fake={int((y==1).sum())})  device={device}")
    print(f"image_size={image_size} backbone={backbone} face_crop={face_crop} gamma={gamma:.4f}")
    m = tm.metrics_report(y, s)            # порог по J-статистике
    print("\n[порог по best-J]  " + tm.fmt(m))
    if gamma > 0:
        mg = tm.metrics_report(y, s, thr=gamma)
        print(f"[порог gamma={gamma:.3f}] " + tm.fmt(mg))
    if 0 < (y == 1).sum() < len(y):
        print(f"\nROC AUC = {m['roc_auc']:.4f}   EER = {m['eer']:.4f}   "
              f"ACC = {m['acc']:.4f}")

    if args.out:
        import csv as _csv
        with open(args.out, "w", newline="", encoding="utf-8") as f:
            w = _csv.writer(f); w.writerow(["path", "label", "score", "pred_gamma"])
            for p, t, sc in zip(paths, y, s):
                w.writerow([p, int(t), float(sc), int(sc >= gamma) if gamma > 0 else int(sc >= m["thr"])])
        print("предсказания ->", args.out)

    if len(y) <= 30:
        print("\nпо-штучно:")
        for p, t, sc in zip(paths, y, s):
            thr = gamma if gamma > 0 else m["thr"]
            print(f"  {os.path.basename(p):24} true={'fake' if t else 'real':4} "
                  f"dist={sc:.3f} -> {'FAKE' if sc>=thr else 'REAL'}")


if __name__ == "__main__":
    main()
