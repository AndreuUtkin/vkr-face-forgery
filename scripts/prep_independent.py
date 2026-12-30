"""Распаковка тестового сплита RajuFace-140k (parquet) в каталог real/fake.

Только для независимой проверки (эти лица не участвовали в обучении).
    python scripts/prep_independent.py --src /tmp/opencode/rajufaces/data --out data_indep
"""
from __future__ import annotations

import argparse
import csv
import glob
import io
import os
import random

import pandas as pd
from PIL import Image


def _save(b, path, max_side):
    im = Image.open(io.BytesIO(b)).convert("RGB")
    if max_side and max(im.size) > max_side:
        im.thumbnail((max_side, max_side), Image.BICUBIC)
    im.save(path, "JPEG", quality=92)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/tmp/opencode/rajufaces/data")
    ap.add_argument("--out", default="data_indep")
    ap.add_argument("--n_per_class", type=int, default=1500)
    ap.add_argument("--max_side", type=int, default=384)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.src, "*.parquet")))
    if not files:
        print("нет parquet в", args.src); return
    dfs = [pd.read_parquet(f) for f in files]
    df = pd.concat(dfs, ignore_index=True)
    print("строк:", len(df), "колонки:", list(df.columns))
    # определить колонки
    label_col = next((c for c in ("label", "labels", "target", "class") if c in df.columns), None)
    img_col = next((c for c in ("image", "img", "picture") if c in df.columns), None)
    if label_col is None or img_col is None:
        print("не нашёл колонки label/image"); return
    print("распределение label:", df[label_col].value_counts().to_dict())

    vals = sorted(df[label_col].dropna().unique().tolist())
    # real = меньший/нулевой класс; fake = другой. У RajuFace label: 0=REAL,1=FAKE (обычно)
    fake_val = max(vals)
    real_val = min(vals)
    print(f"real={real_val}  fake={fake_val}")

    rng = random.Random(args.seed)
    idx = list(range(len(df))); rng.shuffle(idx)
    real_dir = os.path.join(args.out, "data", "real")
    fake_dir = os.path.join(args.out, "data", "fake")
    os.makedirs(real_dir, exist_ok=True); os.makedirs(fake_dir, exist_ok=True)

    got = {real_val: 0, fake_val: 0}
    rows = []
    for i in idx:
        rec = df.iloc[i]
        lab = rec[label_col]
        if lab not in got or got[lab] >= args.n_per_class:
            continue
        img = rec[img_col]
        data = img["bytes"] if isinstance(img, dict) else img
        if lab == real_val:
            name = f"{got[lab]:06d}.jpg"
            _save(data, os.path.join(real_dir, name), args.max_side)
            rows.append((os.path.join("data", "real", name), 0, "rajufaces", "real"))
        else:
            name = f"{got[lab]:06d}.jpg"
            _save(data, os.path.join(fake_dir, name), args.max_side)
            rows.append((os.path.join("data", "fake", name), 1, "rajufaces", "fake"))
        got[lab] += 1
        if got[real_val] >= args.n_per_class and got[fake_val] >= args.n_per_class:
            break

    man = os.path.join(args.out, "manifest.csv")
    with open(man, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["path", "label", "source", "generator"]); w.writerows(rows)
    print(f"готово: real={got[real_val]} fake={got[fake_val]} -> {man}")


if __name__ == "__main__":
    main()
