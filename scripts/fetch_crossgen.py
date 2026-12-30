"""Сборка кросс-генераторного/кросс-доменного теста (P0.1).

Источники (не участвовали в обучении):
  real :  nielsr/CelebA-faces            (реальные лица, другой источник)
  fake :  javi22/this-person-does-not-exist-10k   (StyleGAN2)
  fake :  OpenRL/DeepFakeFace (text2img.zip)      (диффузия)  [опционально]
  fake :  OpenRL/DeepFakeFace (insight.zip)       (faceswap)  [опционально]

    python scripts/fetch_crossgen.py --out data_cross --n_real 1500 --n_fake 800 --openrl 0
"""
from __future__ import annotations

import argparse
import csv
import io
import os
import shutil
import zipfile
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
from PIL import Image
from huggingface_hub import hf_hub_download, list_repo_files

CACHE = ".hf_cache"


def _save(b, path, max_side):
    im = Image.open(io.BytesIO(b)).convert("RGB")
    if max_side and max(im.size) > max_side:
        im.thumbnail((max_side, max_side), Image.BICUBIC)
    im.save(path, "JPEG", quality=95)


def celeba(out, n, max_side):
    d = os.path.join(out, "data", "real_celeba")
    os.makedirs(d, exist_ok=True)
    loc = os.path.join(CACHE, "celeba")
    p = hf_hub_download("nielsr/CelebA-faces", "data/train-00000-of-00003.parquet",
                        repo_type="dataset", local_dir=loc)
    df = pd.read_parquet(p)
    col = "image" if "image" in df.columns else df.columns[0]
    rows, i = [], 0
    for _, rec in df.iterrows():
        img = rec[col]
        b = img["bytes"] if isinstance(img, dict) else img
        name = f"{i:06d}.jpg"
        _save(b, os.path.join(d, name), max_side)
        rows.append((os.path.join("data", "real_celeba", name), 0, "celeba", "real"))
        i += 1
        if i >= n:
            break
    print("celeba real:", i)
    return rows


def tpdne(out, n, max_side):
    d = os.path.join(out, "data", "fake_stylegan2")
    os.makedirs(d, exist_ok=True)
    loc = os.path.join(CACHE, "tpdne")
    all_files = sorted(f for f in list_repo_files("javi22/this-person-does-not-exist-10k",
                                                  repo_type="dataset") if f.lower().endswith(".jpg"))
    files = all_files[:n]

    def _dl(f):
        return hf_hub_download("javi22/this-person-does-not-exist-10k", f,
                               repo_type="dataset", local_dir=loc)

    with ThreadPoolExecutor(max_workers=8) as ex:
        paths = list(ex.map(_dl, files))
    rows = []
    for i, f in enumerate(paths):
        im = Image.open(f).convert("RGB")
        if max_side and max(im.size) > max_side:
            im.thumbnail((max_side, max_side), Image.BICUBIC)
        name = f"{i:06d}.jpg"
        im.save(os.path.join(d, name), "JPEG", quality=95)
        rows.append((os.path.join("data", "fake_stylegan2", name), 1, "tpdne", "stylegan2"))
    print("tpdne stylegan2:", len(files))
    return rows


def openrl(out, n, max_side, which):
    """which: text2img (диффузия) | insight (faceswap) | inpainting | wiki."""
    d = os.path.join(out, "data", f"fake_{which}")
    os.makedirs(d, exist_ok=True)
    zp = hf_hub_download("OpenRL/DeepFakeFace", f"{which}.zip", repo_type="dataset",
                         local_dir=os.path.join(CACHE, "openrl"))
    rows = []
    with zipfile.ZipFile(zp) as z:
        names = [n_ for n_ in z.namelist() if n_.lower().endswith((".jpg", ".jpeg", ".png"))][:n]
        for i, nm in enumerate(names):
            b = z.read(nm)
            name = f"{i:06d}.jpg"
            _save(b, os.path.join(d, name), max_side)
            rows.append((os.path.join("data", f"fake_{which}", name), 1, "openrl", which))
    print(f"openrl {which}:", len(names))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data_cross")
    ap.add_argument("--n_real", type=int, default=1500)
    ap.add_argument("--n_fake", type=int, default=800)
    ap.add_argument("--max_side", type=int, default=384)
    ap.add_argument("--openrl", type=int, default=0, help="1 = тянуть text2img+insight (1-2 ГБ)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    rows = []
    try:
        rows += celeba(args.out, args.n_real, args.max_side)
    except Exception as e:
        print("celeba ERR", e)
    try:
        rows += tpdne(args.out, args.n_fake, args.max_side)
    except Exception as e:
        print("tpdne ERR", e)
    if args.openrl:
        for w in ("text2img", "insight"):
            try:
                rows += openrl(args.out, args.n_fake, args.max_side, w)
            except Exception as e:
                print(f"openrl {w} ERR", e)

    man = os.path.join(args.out, "manifest.csv")
    with open(man, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["path", "label", "source", "generator", "split"])
        for r in rows:
            w.writerow([*r, "test"])
    print(f"готово: {len(rows)} строк -> {man}")


if __name__ == "__main__":
    main()
