"""Демо БЕЗ gradio: детектор поддельных лиц на нашей обученной модели (CLI).

Модель: любая из runs/*/best.pt (OmniDFA-подобная; по умолчанию faces_v2).
Порог уверенности lo/hi калибруется на val нашего датасета (data_full).

    python demo_local.py img1.jpg img2.png ...          # по файлам
    python demo_local.py --dir demo_data/fake           # по папке (рекурсивно)
    python demo_local.py                                 # интерактивно (вводите пути, пусто=выход)
    python demo_local.py --ckpt runs/faces_v2/best.pt --root data_full
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import sys

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "scripts"))
import train_manifest as tm  # noqa: E402

DET = None


def face_crop(im: Image.Image) -> Image.Image:
    global DET
    try:
        import cv2
        if DET is None:
            DET = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        fs = DET.detectMultiScale(cv2.cvtColor(np.array(im), cv2.COLOR_RGB2GRAY), 1.1, 5)
        if len(fs):
            x, y, w, h = max(fs, key=lambda r: r[2] * r[3]); m = int(0.3 * w)
            return im.crop((max(0, x - m), max(0, y - m), min(im.width, x + w + m), min(im.height, y + h + m)))
    except Exception:
        pass
    return im


class Detector:
    def __init__(self, ckpt, root, device):
        ck = torch.load(ckpt, map_location="cpu")
        a = ck.get("args", {})
        self.isz = a.get("image_size", 160)
        self.model = tm.OmniDFAModel(a.get("backbone", "convnext_tiny"), False,
                                     embed_dim=a.get("embed_dim", 128),
                                     dual_path=bool(a.get("dual_path", 1))).to(device)
        self.model.load_state_dict(ck["model"]); self.model.eval()
        self.center = ck["center"].to(device)
        self.device = device
        self.tf, _ = tm.build_transforms(self.isz, self.isz, train=False)
        self.lo, self.hi = self._calibrate(root)

    def _calibrate(self, root):
        rows = [r for r in csv.DictReader(open(os.path.join(root, "manifest.csv"), encoding="utf-8"))
                if r["split"] == "val"]
        reals = [r for r in rows if int(r["label"]) == 0][:1500]
        fakes = [r for r in rows if int(r["label"]) == 1][:1500]
        sr = self._scores(root, reals); sf = self._scores(root, fakes)
        lo = float(np.quantile(sr, 0.95))   # выше порога реальных -> «подделка»
        hi = float(np.quantile(sf, 0.05))   # ниже порога фейков -> «настоящее»
        if hi < lo:
            hi = lo = (lo + hi) / 2
        return lo, hi

    @torch.no_grad()
    def _scores(self, root, rows):
        out = []
        for r in rows:
            im = Image.open(os.path.join(root, r["path"])).convert("RGB")
            x = self.tf(face_crop(im)).unsqueeze(0).to(self.device)
            emb = self.model(x, x)
            out.append(float(tm.angular_distance(emb, self.center)))
        return np.array(out)

    @torch.no_grad()
    def predict(self, path):
        im = Image.open(path).convert("RGB")
        x = self.tf(face_crop(im)).unsqueeze(0).to(self.device)
        d = float(tm.angular_distance(self.model(x, x), self.center))
        v = "ПОДДЕЛКА" if d > self.hi else ("НАСТОЯЩЕЕ" if d < self.lo else "НЕ УВЕРЕН")
        return v, d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*")
    ap.add_argument("--ckpt", default="runs/faces_v2/best.pt")
    ap.add_argument("--root", default="data_full")
    ap.add_argument("--dir", default=None)
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    det = Detector(args.ckpt, args.root, dev)
    print(f"модель {args.ckpt} | порог: <{det.lo:.3f}=настоящее, >{det.hi:.3f}=подделка, между=не уверен\n")

    exts = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
    if args.dir:
        files = [f for f in glob.glob(os.path.join(args.dir, "**", "*"), recursive=True)
                 if f.lower().endswith(exts)]
    elif args.files:
        files = args.files
    else:
        files = None

    if files is not None:
        cnt = {"ПОДДЕЛКА": 0, "НАСТОЯЩЕЕ": 0, "НЕ УВЕРЕН": 0}
        for f in files:
            v, d = det.predict(f); cnt[v] += 1
            print(f"  {os.path.basename(f):28s} dist={d:.3f} -> {v}")
        if args.dir:
            print("\nитог:", cnt)
        return

    print("введите путь к изображению (пусто = выход):")
    for line in sys.stdin:
        p = line.strip()
        if not p:
            break
        try:
            v, d = det.predict(p); print(f"  dist={d:.3f} -> {v}")
        except Exception as e:  # noqa: BLE001
            print("  ошибка:", e)


if __name__ == "__main__":
    main()
