"""Синтетический набор real/fake для «дыма» пайплайна (без сети и датасета).

Нужен, чтобы проверить весь конвейер (данные -> модель -> обучение -> метрики ->
мониторинг) прямо здесь и сейчас. Сигнал специально «читаемый»:

  real: плавные низкочастотные текстуры + лёгкий зернистый шум;
  fake: то же + периодический шахматный артефакт (след апсемплинга GAN) и ring-артефакт.

Это НЕ научный эксперимент — только проверка работоспособности кода.

    python scripts/make_synthetic.py --out data_synth --n_real 600 --n_fake 600 --size 256
"""
from __future__ import annotations

import argparse
import csv
import os
import random

import numpy as np
from PIL import Image


def _grid(size: int, y: np.ndarray, x: np.ndarray) -> np.ndarray:
    return np.stack(np.meshgrid(np.arange(size), np.arange(size), indexing="ij"), axis=-1)


def _real(size: int, rng: np.random.Generator) -> Image.Image:
    yy, xx = np.meshgrid(np.arange(size), np.arange(size), indexing="ij")
    img = np.zeros((size, size, 3), dtype=np.float32)
    for c in range(3):
        base = np.zeros((size, size), dtype=np.float32)
        for _ in range(rng.integers(3, 6)):
            fx, fy = rng.uniform(0.5, 3.0, size=2)
            ph = rng.uniform(0, 2 * np.pi)
            base += np.sin(2 * np.pi * (fx * xx / size + fy * yy / size) + ph)
        base = base / (base.max() + 1e-6)
        base = 0.5 + 0.4 * base + 0.15 * (rng.random((size, size)).astype(np.float32) - 0.5)
        img[..., c] = base
    img += rng.normal(0, 0.02, img.shape).astype(np.float32)
    return Image.fromarray(np.clip(img * 255, 0, 255).astype(np.uint8))


def _fake(size: int, rng: np.random.Generator) -> Image.Image:
    yy, xx = np.meshgrid(np.arange(size), np.arange(size), indexing="ij")
    img = np.zeros((size, size, 3), dtype=np.float32)
    for c in range(3):
        base = np.zeros((size, size), dtype=np.float32)
        for _ in range(rng.integers(3, 6)):
            fx, fy = rng.uniform(0.5, 3.0, size=2)
            ph = rng.uniform(0, 2 * np.pi)
            base += np.sin(2 * np.pi * (fx * xx / size + fy * yy / size) + ph)
        base = base / (base.max() + 1e-6)
        base = 0.5 + 0.4 * base
        # периодический артефакт апсемплинга (шахматка высокой частоты)
        base += 0.05 * ((xx + yy) % 2) + 0.03 * np.sin(2 * np.pi * xx / 8.0)
        img[..., c] = base
    img += rng.normal(0, 0.02, img.shape).astype(np.float32)
    return Image.fromarray(np.clip(img * 255, 0, 255).astype(np.uint8))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data_synth")
    ap.add_argument("--n_real", type=int, default=600)
    ap.add_argument("--n_fake", type=int, default=600)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--fake_gens", nargs="*", default=["SynthGAN", "SynthDiff"])
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    random.seed(args.seed)

    real_dir = os.path.join(args.out, "data", "real")
    os.makedirs(real_dir, exist_ok=True)
    rows = []
    for i in range(args.n_real):
        _real(args.size, rng).save(os.path.join(real_dir, f"{i:06d}.jpg"), quality=92)
        rows.append((os.path.join("data", "real", f"{i:06d}.jpg"), 0, "synth", "real"))
    for gen in args.fake_gens:
        gdir = os.path.join(args.out, "data", "fake", gen)
        os.makedirs(gdir, exist_ok=True)
        per = args.n_fake // max(1, len(args.fake_gens))
        for i in range(per):
            _fake(args.size, rng).save(os.path.join(gdir, f"{i:06d}.jpg"), quality=92)
            rows.append((os.path.join("data", "fake", gen, f"{i:06d}.jpg"), 1, "synth", gen))

    man = os.path.join(args.out, "manifest.csv")
    with open(man, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["path", "label", "source", "generator"])
        w.writerows(rows)
    print(f"готово: real={args.n_real} fake={len(rows)-args.n_real} -> {man}")


if __name__ == "__main__":
    main()
