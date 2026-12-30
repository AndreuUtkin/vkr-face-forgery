"""Сборка датасета с дедупликацией по хэшу и честными сплитами.

Правила разбиения (устраняем утечку train↔test):
  * train/val берутся ТОЛЬКО из официальных train-шардов (val — 10% по хэшу);
  * test — ТОЛЬКО из официальных test-шардов (в обучении не участвуют);
  * глобальный дедуп по md5 содержимого: если картинка встречается и в train, и в test —
    из test удаляется (иначе утечка).

Байты сохраняются как есть (без ре-энкода), чтобы не вносить JPEG-артефакты.

    python scripts/build_dataset.py --parquet_dir .hf_cache/raju/data --out data_full
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import os
import random
from collections import Counter, defaultdict

import pandas as pd
from PIL import Image

SPLIT_OF_FILE = {"train": "train", "test": "test", "validation": "val"}


def _split_of(path: str) -> str:
    name = os.path.basename(path)
    for k, v in SPLIT_OF_FILE.items():
        if name.startswith(k):
            return v
    return "train"


def _classname(label: int) -> str:
    return "fake" if int(label) == 1 else "real"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet_dir", default=".hf_cache/raju/data")
    ap.add_argument("--out", default="data_full")
    ap.add_argument("--val_frac", type=float, default=0.10)
    ap.add_argument("--max_train_per_class", type=int, default=20000)
    ap.add_argument("--max_val_per_class", type=int, default=2000)
    ap.add_argument("--max_test_per_class", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    import glob
    files = sorted(glob.glob(os.path.join(args.parquet_dir, "*.parquet")))
    # train-шарды обрабатываем ПЕРВЫМИ: при дедупе дубликаты удаляются из val/test, а не из train
    files = sorted(files, key=lambda p: 0 if os.path.basename(p).startswith("train") else 1)
    rng = random.Random(args.seed)

    seen = set()                      # md5 -> уже встречалось
    counts = defaultdict(int)         # (split, class) -> сохранено
    rows = []
    gen_counts = Counter()            # по (label,generator)
    fmt_stats = defaultdict(Counter)  # (label) -> Counter(fmt)
    size_stats = {0: [], 1: []}       # (label) -> список (w,h,bytes)

    caps = {"train": args.max_train_per_class, "val": args.max_val_per_class,
            "test": args.max_test_per_class}

    for pf in files:
        split_file = _split_of(pf)
        df = pd.read_parquet(pf)
        order = list(range(len(df)))
        rng.shuffle(order)
        print(f"[shard] {os.path.basename(pf)}  split={split_file}  rows={len(df)}")
        for i in order:
            rec = df.iloc[i]
            label = int(rec["label"])
            gen = int(rec.get("generator", -1))
            img = rec["image"]
            data = img["bytes"] if isinstance(img, dict) else img
            h = hashlib.md5(data).hexdigest()
            gen_counts[(label, gen)] += 1
            if h in seen:
                continue
            # разносим train-шарды на train/val по хэшу
            if split_file == "train":
                split = "val" if (int(h[:8], 16) % 100) < int(args.val_frac * 100) else "train"
            else:
                split = split_file
            cls = _classname(label)
            if counts[(split, cls)] >= caps[split]:
                continue
            seen.add(h)

            try:
                im = Image.open(io.BytesIO(data))
                w, hgt = im.size
                fmt = im.format.lower()
            except Exception:
                continue
            ext = os.path.splitext((img.get("path") if isinstance(img, dict) else "") or "")[1].lower()
            if ext not in (".jpg", ".jpeg", ".png", ".webp", ".bmp"):
                ext = ".jpg" if fmt in ("jpeg", "jpg") else f".{fmt}"
            rel = os.path.join("data", split, cls, f"{h[:16]}{ext}")
            dst = os.path.join(args.out, rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            with open(dst, "wb") as f:
                f.write(data)
            rows.append({"path": rel, "label": label, "source": "rajufaces",
                         "generator": f"gen{gen}", "split": split, "hash": h,
                         "w": w, "h": hgt, "fmt": fmt, "bytes": len(data)})
            counts[(split, cls)] += 1
            if split == "test":
                fmt_stats[label][fmt] += 1
                size_stats[label].append((w, hgt, len(data)))

    man = os.path.join(args.out, "manifest.csv")
    with open(man, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["path", "label", "source", "generator",
                                          "split", "hash", "w", "h", "fmt", "bytes"])
        w.writeheader()
        w.writerows(rows)

    print("\n=== сохранено ===")
    for k in sorted(counts):
        print(f"  {k}: {counts[k]}")
    print(f"всего строк в манифесте: {len(rows)}  (дедуп отбросил: {sum(gen_counts.values()) - len(rows)})")
    print(f"манифест: {man}")

    print("\n=== generator (label,gen) value_counts ===")
    for k, v in sorted(gen_counts.items()):
        print(f"  label={k[0]} gen={k[1]}: {v}")
    print("\n=== форматы (test) ===")
    for lab in (0, 1):
        print(f"  label={lab}: {dict(fmt_stats[lab])}")

    print("\n=== test: размер/байты по классам ===")
    for lab in (0, 1):
        arr = size_stats[lab]
        if not arr:
            print(f"  label={lab}: нет данных"); continue
        ws = [a[0] for a in arr]; hs = [a[1] for a in arr]; bs = [a[2] for a in arr]
        print(f"  label={lab} ({'fake' if lab else 'real'}): n={len(arr)} "
              f"W[{min(ws)}..{max(ws)}] H[{min(hs)}..{max(hs)}] "
              f"bytes/median={sorted(bs)[len(bs)//2]}")


if __name__ == "__main__":
    main()
