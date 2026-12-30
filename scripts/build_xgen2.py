"""Сбалансированный мульти-генераторный набор с leave-one-family-out (P0-fix, без CLIP).

Классы (generator): real, rajugan, stylegan2, diffusion, faceswap.
Один генератор откладывается ЦЕЛИКОМ (--holdout) -> он встречается только в test.
Реальные: два источника (RajuFace + CelebA).

    python scripts/build_xgen2.py --out data_xgen2 --holdout faceswap
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import os
import random
from collections import Counter, defaultdict

FAMILY = {"stylegan2": "stylegan2", "text2img": "diffusion", "insight": "faceswap"}


def rd(p):
    return list(csv.DictReader(open(p, encoding="utf-8")))


def split_by_hash(rows, seed):
    out = []
    for r in rows:
        h = int(hashlib.md5((r["path"] + str(seed)).encode()).hexdigest()[:8], 16) % 100
        s = "train" if h < 70 else "val" if h < 85 else "test"
        out.append({**r, "split": s})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data_xgen2")
    ap.add_argument("--full", default="data_ham_full")   # RajuFace (train/val/test)
    ap.add_argument("--cross", default="data_ham_cross") # CelebA + fakes
    ap.add_argument("--holdout", default="faceswap", choices=["stylegan2", "diffusion", "faceswap", "rajugan"])
    ap.add_argument("--per_family", type=int, default=2500)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    rng = random.Random(a.seed)

    full = rd(f"{a.full}/manifest.csv")
    cross = rd(f"{a.cross}/manifest.csv")

    # реальные
    rj_real = [r for r in full if r["label"] == "0"]
    cel_real = split_by_hash([r for r in cross if r.get("generator") == "real"], a.seed)
    real = []
    for r in cel_real:
        r["generator"] = "real"
        r["root"] = a.cross
        real.append(r)
    for r in rj_real:
        real.append({**r, "generator": "real", "root": a.full})

    # фейки
    def assign_tv(rows, seed):  # кросс-источники: 85/15 train/val (без test)
        for r in rows:
            h = int(hashlib.md5((r["path"] + str(seed)).encode()).hexdigest()[:8], 16) % 100
            r["split"] = "train" if h < 85 else "val"
        return rows

    fakes = [{**r, "generator": "rajugan", "root": a.full} for r in full if r["label"] == "1"]
    for src, name in FAMILY.items():
        rows = [{**r, "generator": name, "root": a.cross} for r in cross if r.get("generator") == src]
        fakes += assign_tv(rows, a.seed)

    # балансировка в train по числу на семейство
    def cap(rows, n):
        rng.shuffle(rows); return rows[:n]

    os.makedirs(a.out, exist_ok=True)
    rows_out = []
    seen = set()

    def link(r, split, cls):
        src = os.path.join(r["root"], r["path"])
        key = (split, cls, os.path.basename(r["path"]), r["root"])
        if not os.path.exists(src):
            return
        dst = os.path.join(a.out, "data", split, cls, f"{len(rows_out):07d}.jpg")
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if not os.path.exists(dst):
            try:
                os.symlink(os.path.abspath(src), dst)
            except OSError:
                import shutil
                shutil.copyfile(src, dst)
        rows_out.append([os.path.join("data", split, cls, os.path.basename(dst)),
                         int(r["label"]), "xgen2", cls, split])

    for split in ("train", "val", "test"):
        # реальные (оба источника) в train/val; в test — held-out реальные
        rr = [r for r in real if r["split"] == split]
        if split == "test":
            rr = rr[:1500]
        else:
            rr = cap(rr, a.per_family)
        for r in rr:
            link(r, split, "real")
        # фейки: held-out берём ЦЕЛИКОМ в test; остальные — в train/val
        for name in ("rajugan", "stylegan2", "diffusion", "faceswap"):
            if name == a.holdout:
                if split != "test":
                    continue
                fr = [r for r in fakes if r["generator"] == name]   # все изображения семейства
            else:
                if split == "test":
                    continue
                fr = [r for r in fakes if r["generator"] == name and r["split"] == split]
                fr = cap(fr, a.per_family)
            for r in fr:
                link(r, split, name)

    with open(os.path.join(a.out, "manifest.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["path", "label", "source", "generator", "split"]); w.writerows(rows_out)
    c = Counter((r[4], r[3]) for r in rows_out)
    print("holdout:", a.holdout, "| состав:", dict(sorted(c.items())))
    print("манифест:", os.path.join(a.out, "manifest.csv"))


if __name__ == "__main__":
    main()
