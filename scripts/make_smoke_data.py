"""Синтетический мини-датасет для smoke-прогона мультиклассового пайплайна (+freq).

Структура как у data_xgen2: train/val = real + {rajugan, stylegan2, diffusion},
test = real + faceswap (held-out). Картинки 256x256 с различимыми спектральными
паттернами, чтобы обе ветви (семантика и частота) имели сигнал.

    python scripts/make_smoke_data.py --out data_smoke --n_train 32 --n_val 8 --n_test 16
"""
from __future__ import annotations

import argparse
import csv
import os

import numpy as np
from PIL import Image

SIZE = 256


def _base(rng):
    y, x = np.mgrid[0:SIZE, 0:SIZE].astype(np.float32) / SIZE
    img = np.zeros((SIZE, SIZE, 3), dtype=np.float32)
    for c in range(3):
        p1, p2, p3 = rng.uniform(0, 6.28, 3)
        f1, f2 = rng.uniform(1.0, 4.0), rng.uniform(1.0, 4.0)
        img[..., c] = (0.5 + 0.25 * np.sin(2 * np.pi * f1 * x + p1) +
                       0.2 * np.sin(2 * np.pi * f2 * y + p2) + 0.1 * np.cos(2 * np.pi * (x + y) + p3))
    return img


def make_image(kind, rng):
    img = _base(rng)
    if kind == "real":
        img = img + rng.normal(0, 0.015, img.shape).astype(np.float32)
    elif kind == "rajugan":
        g = np.indices((SIZE, SIZE)).sum(0) % 16
        img = img + 0.18 * np.where(g < 8, 1.0, -1.0)[..., None]
    elif kind == "stylegan2":
        yy, xx = np.indices((SIZE, SIZE))
        cb = ((yy // 8 + xx // 8) % 2) * 2 - 1
        img = img + 0.22 * cb[..., None] + rng.normal(0, 0.05, img.shape).astype(np.float32)
    elif kind == "diffusion":
        img = img + 0.12 * np.sin(2 * np.pi * 24 * np.mgrid[0:SIZE, 0:SIZE][1] / SIZE)[..., None]
        img = img + rng.normal(0, 0.03, img.shape).astype(np.float32)
    elif kind == "faceswap":
        yy, xx = np.indices((SIZE, SIZE))
        img = img + 0.20 * (((xx // 4 + yy // 4) % 2) * 2 - 1)[..., None]
        img = img + 0.06 * np.sin(2 * np.pi * 12 * xx / SIZE)[..., None]
    img = np.clip(img, 0.0, 1.0)
    return Image.fromarray((img * 255).astype(np.uint8), "RGB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data_smoke")
    ap.add_argument("--n_train", type=int, default=32)
    ap.add_argument("--n_val", type=int, default=8)
    ap.add_argument("--n_test", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    plan = {
        "train": [("real", 0, "rajufaces", a.n_train // 2), ("real", 0, "celeba", a.n_train // 2),
                  ("rajugan", 1, "xgen2", a.n_train), ("stylegan2", 1, "xgen2", a.n_train),
                  ("diffusion", 1, "xgen2", a.n_train)],
        "val": [("real", 0, "rajufaces", a.n_val // 2), ("real", 0, "celeba", a.n_val // 2),
                ("rajugan", 1, "xgen2", a.n_val), ("stylegan2", 1, "xgen2", a.n_val),
                ("diffusion", 1, "xgen2", a.n_val)],
        "test": [("real", 0, "rajufaces", a.n_test // 2), ("real", 0, "celeba", a.n_test // 2),
                 ("faceswap", 1, "xgen2", a.n_test)],
    }
    rows = []
    for split, items in plan.items():
        for gen, label, src, n in items:
            d = os.path.join(a.out, "data", split, gen, src)
            os.makedirs(d, exist_ok=True)
            for i in range(n):
                im = make_image(gen, rng)
                rel = os.path.join("data", split, gen, src, f"{i:05d}.jpg")
                im.save(os.path.join(a.out, rel), "JPEG", quality=95)
                rows.append({"path": rel, "label": label, "source": src, "generator": gen, "split": split})

    man = os.path.join(a.out, "manifest.csv")
    with open(man, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["path", "label", "source", "generator", "split"])
        w.writeheader(); w.writerows(rows)
    from collections import Counter
    print("manifest:", man)
    print("состав:", dict(sorted(Counter((r["split"], r["generator"]) for r in rows).items())))


if __name__ == "__main__":
    main()
