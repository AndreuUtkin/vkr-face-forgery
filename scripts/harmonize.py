"""Гармонизация обработки: привести все изображения к единому виду (кроп квадрат + 256 + BICUBIC + JPEG q92).

    python scripts/harmonize.py --src-root data_full --out data_ham_full
    python scripts/harmonize.py --src-root data_cross --out data_ham_cross
"""
from __future__ import annotations

import argparse
import csv
import os

from PIL import Image

SIZE = 256
QUALITY = 92


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=SIZE)
    ap.add_argument("--quality", type=int, default=QUALITY)
    args = ap.parse_args()

    rows = list(csv.DictReader(open(os.path.join(args.src_root, "manifest.csv"), encoding="utf-8")))
    out_rows = []
    for i, r in enumerate(rows):
        src = os.path.join(args.src_root, r["path"])
        if not os.path.exists(src):
            continue
        im = Image.open(src).convert("RGB")
        w, h = im.size; s = min(w, h)
        im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
        im = im.resize((args.size, args.size), Image.BICUBIC)
        rel = os.path.join("data", r.get("split", "test"), r.get("generator", "x"), r.get("label", "x"),
                           f"{i:07d}.jpg")
        dst = os.path.join(args.out, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        im.save(dst, "JPEG", quality=args.quality)
        out_rows.append({**r, "path": rel})
    os.makedirs(args.out, exist_ok=True)
    man = os.path.join(args.out, "manifest.csv")
    with open(man, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(out_rows)
    print(f"гармонизировано {len(out_rows)} -> {args.out} (size={args.size}, q={args.quality})")


if __name__ == "__main__":
    main()
