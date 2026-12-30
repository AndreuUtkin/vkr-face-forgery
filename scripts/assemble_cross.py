"""Догрузка OpenRL/DeepFakeFace (диффузия text2img, faceswap insight) и сборка манифеста data_cross.

Ожидает уже готовые data_cross/data/{real_celeba,fake_stylegan2}.
    python scripts/assemble_cross.py --out data_cross --n_fake 800
"""
from __future__ import annotations

import argparse
import csv
import glob
import io
import os
import zipfile

from PIL import Image
from huggingface_hub import hf_hub_download


def _save(b, path, max_side):
    im = Image.open(io.BytesIO(b)).convert("RGB")
    if max_side and max(im.size) > max_side:
        im.thumbnail((max_side, max_side), Image.BICUBIC)
    im.save(path, "JPEG", quality=95)


def openrl(out, n, max_side, which):
    d = os.path.join(out, "data", f"fake_{which}")
    os.makedirs(d, exist_ok=True)
    zp = hf_hub_download("OpenRL/DeepFakeFace", f"{which}.zip", repo_type="dataset",
                         local_dir="/tmp/opencode/openrl")
    names = []
    with zipfile.ZipFile(zp) as z:
        names = [x for x in z.namelist() if x.lower().endswith((".jpg", ".jpeg", ".png"))][:n]
        for i, nm in enumerate(names):
            _save(z.read(nm), os.path.join(d, f"{i:06d}.jpg"), max_side)
    print(f"openrl {which}: {len(names)}")
    return len(names)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data_cross")
    ap.add_argument("--n_fake", type=int, default=800)
    ap.add_argument("--max_side", type=int, default=384)
    args = ap.parse_args()

    for w in ("text2img", "insight"):
        try:
            openrl(args.out, args.n_fake, args.max_side, w)
        except Exception as e:
            print(f"openrl {w} ERR: {e}")

    rows = []
    for sub, label in [("real_celeba", 0), ("fake_stylegan2", 1), ("fake_text2img", 1), ("fake_insight", 1)]:
        gen = "real" if label == 0 else sub.replace("fake_", "")
        for f in sorted(glob.glob(os.path.join(args.out, "data", sub, "*.jpg"))):
            rel = os.path.relpath(f, args.out)
            rows.append([rel, label, "cross", gen, "test"])
    man = os.path.join(args.out, "manifest.csv")
    with open(man, "w", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp); w.writerow(["path", "label", "source", "generator", "split"]); w.writerows(rows)
    from collections import Counter
    print("manifest:", Counter(r[3] for r in rows))


if __name__ == "__main__":
    main()
