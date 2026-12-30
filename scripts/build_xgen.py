"""Кросс-генераторный датасет для leave-one-generator-out (P0.1-fix).

train/val: реальные {RajuFace-real, CelebA} + фейки {RajuFace-GAN, StyleGAN2}  (виденные генераторы)
test     : реальные {CelebA(held-out), RajuFace-real} + фейки {диффузия, faceswap} (НЕвиданные генераторы)

Изображения подключаются симлинками (диск не тратится).
    python scripts/build_xgen.py --out data_xgen
"""
from __future__ import annotations

import argparse
import csv
import os
import random

IMG = (".jpg", ".jpeg", ".png")


def listdir_jpg(d):
    if not os.path.isdir(d):
        return []
    return [os.path.join(d, f) for f in sorted(os.listdir(d)) if f.lower().endswith(IMG)]


def link(root_out, split, cls, gen, src, seed_tag=""):
    ext = os.path.splitext(src)[1]
    name = f"{gen}_{seed_tag}{abs(hash(src)) % 10**10}{ext}"
    rel = os.path.join("data", split, cls, name)
    dst = os.path.join(root_out, rel)
    if not os.path.exists(dst):
        os.symlink(os.path.abspath(src), dst)
    return rel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data_xgen")
    ap.add_argument("--full", default="data_full")
    ap.add_argument("--cross", default="data_cross")
    args = ap.parse_args()
    o = args.out
    rng = random.Random(42)

    def rd(root, split):
        return [r for r in csv.DictReader(open(os.path.join(root, "manifest.csv"), encoding="utf-8"))
                if r.get("split") == split]

    def paths(root, rows, label):
        return [os.path.join(root, r["path"]) for r in rows if int(r["label"]) == label]

    full_tr, full_va, full_te = rd(args.full, "train"), rd(args.full, "val"), rd(args.full, "test")
    rf_real_tr = paths(args.full, full_tr, 0); rf_fake_tr = paths(args.full, full_tr, 1)
    rf_real_va = paths(args.full, full_va, 0); rf_fake_va = paths(args.full, full_va, 1)
    rf_real_te = paths(args.full, full_te, 0)

    cel = listdir_jpg(os.path.join(args.cross, "data", "real_celeba")); rng.shuffle(cel)
    cel_tr, cel_va, cel_te = cel[:900], cel[900:1100], cel[1100:1500]
    sg2 = listdir_jpg(os.path.join(args.cross, "data", "fake_stylegan2"))
    diff = listdir_jpg(os.path.join(args.cross, "data", "fake_text2img"))
    swap = listdir_jpg(os.path.join(args.cross, "data", "fake_insight"))

    rows = []
    for d in (o,):
        for sub in ("data/train/real", "data/train/fake_rajugan", "data/train/fake_stylegan2",
                    "data/val/real", "data/val/fake_rajugan", "data/val/fake_stylegan2",
                    "data/test/real", "data/test/fake_diffusion", "data/test/fake_faceswap"):
            os.makedirs(os.path.join(d, sub), exist_ok=True)

    def add(split, cls, gen, srcs):
        for i, s in enumerate(srcs):
            rel = link(o, split, cls, gen, s, seed_tag=f"{i}_")
            rows.append([rel, 0 if cls == "real" else 1, "xgen", gen, split])

    # train
    add("train", "real", "rajufaces", rf_real_tr[:6000]); add("train", "real", "celeba", cel_tr)
    add("train", "fake_rajugan", "rajugan", rf_fake_tr[:6000]); add("train", "fake_stylegan2", "stylegan2", sg2[:600])
    # val
    add("val", "real", "rajufaces", rf_real_va[:1000]); add("val", "real", "celeba", cel_va)
    add("val", "fake_rajugan", "rajugan", rf_fake_va[:1000]); add("val", "fake_stylegan2", "stylegan2", sg2[600:800])
    # test: НЕВИДАННЫЕ генераторы + held-out реальные
    add("test", "real", "celeba", cel_te); add("test", "real", "rajufaces", rf_real_te[:800])
    add("test", "fake_diffusion", "diffusion", diff); add("test", "fake_faceswap", "faceswap", swap)

    man = os.path.join(o, "manifest.csv")
    with open(man, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["path", "label", "source", "generator", "split"]); w.writerows(rows)
    from collections import Counter
    print("готово:", Counter((r[4], r[3]) for r in rows))
    print("манифест:", man)


if __name__ == "__main__":
    main()
