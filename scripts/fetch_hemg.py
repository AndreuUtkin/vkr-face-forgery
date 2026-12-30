"""Скачивание подмножества Hemg AI-vs-Real (публичный HF, parquet) и сборка manifest.

Датасет: Hemg/AI-Generated-vs-Real-Images-Datasets
  label 0 = AiArtData (fake), label 1 = RealArt (real).
Изображения лежат в parquet-шардах (столбец image: {bytes, path}).

Скрипт докачивает нужное число шардов, пока не наберёт n_real/n_fake, режет
изображения до max_side и пишет data/{real,fake/hemg}/*.jpg + manifest.csv.

    python scripts/fetch_hemg.py --out data_hemg --n_real 2500 --n_fake 2500
"""
from __future__ import annotations

import argparse
import csv
import io
import os
import random

import pandas as pd
from huggingface_hub import hf_hub_download
from PIL import Image

REPO = "Hemg/AI-Generated-vs-Real-Images-Datasets"
SHARDS = [
    "data/train-00000-of-00006-336b26d54a26e17a.parquet",  # label 0 (fake)
    "data/train-00004-of-00006-1101eaf5152e1c5f.parquet",  # label 1 (real)
    "data/train-00001-of-00006-8ad2d550254dea81.parquet",
    "data/train-00002-of-00006-ac8970f21c0418c1.parquet",
    "data/train-00003-of-00006-f635132ef309a732.parquet",
    "data/train-00005-of-00006-4bd152a5ab76dba7.parquet",
]


def _save(img_bytes: bytes, path: str, max_side: int) -> None:
    im = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    if max_side and max(im.size) > max_side:
        im.thumbnail((max_side, max_side), Image.BICUBIC)
    im.save(path, "JPEG", quality=92)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data_hemg")
    ap.add_argument("--cache", default="/tmp/opencode/hemg")
    ap.add_argument("--n_real", type=int, default=2500)
    ap.add_argument("--n_fake", type=int, default=2500)
    ap.add_argument("--max_side", type=int, default=384)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    real_dir = os.path.join(args.out, "data", "real")
    fake_dir = os.path.join(args.out, "data", "fake", "hemg")
    os.makedirs(real_dir, exist_ok=True)
    os.makedirs(fake_dir, exist_ok=True)

    got_real, got_fake = 0, 0
    rows = []
    for shard in SHARDS:
        if got_real >= args.n_real and got_fake >= args.n_fake:
            break
        print(f"[shard] {shard}")
        p = hf_hub_download(REPO, shard, repo_type="dataset", local_dir=args.cache)
        df = pd.read_parquet(p, columns=["image", "label"])
        idx = list(range(len(df)))
        rng.shuffle(idx)
        for i in idx:
            if got_real >= args.n_real and got_fake >= args.n_fake:
                break
            rec = df.iloc[i]
            lab = int(rec["label"])
            img = rec["image"]
            data = img["bytes"] if isinstance(img, dict) else img
            if lab == 1 and got_real < args.n_real:
                name = f"{got_real:06d}.jpg"
                _save(data, os.path.join(real_dir, name), args.max_side)
                rows.append((os.path.join("data", "real", name), 0, "hemg", "real"))
                got_real += 1
            elif lab == 0 and got_fake < args.n_fake:
                name = f"{got_fake:06d}.jpg"
                _save(data, os.path.join(fake_dir, name), args.max_side)
                rows.append((os.path.join("data", "fake", "hemg", name), 1, "hemg", "hemg"))
                got_fake += 1
        print(f"  накоплено: real={got_real} fake={got_fake}")

    man = os.path.join(args.out, "manifest.csv")
    with open(man, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["path", "label", "source", "generator"])
        w.writerows(rows)
    print(f"готово: real={got_real} fake={got_fake} всего={len(rows)} -> {man}")


if __name__ == "__main__":
    main()
