"""Стоимость вычислений: параметры, FLOPs, VRAM, время инференса (P2.13).

    python scripts/compute_cost.py
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_manifest as tm  # noqa: E402
from freq2 import FreqNet2  # noqa: E402


def count_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image_size", type=int, default=160)
    ap.add_argument("--backbone", default="convnext_tiny")
    ap.add_argument("--embed_dim", type=int, default=128)
    ap.add_argument("--freq_size", type=int, default=256)
    ap.add_argument("--iters", type=int, default=50)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    def flops(model, inps):
        try:
            from thop import profile
            f, _ = profile(model, inputs=inps, verbose=False)
            return f / 1e9
        except Exception as e:  # noqa: BLE001
            return None

    # семантическая ветвь (двухпутевая)
    sem = tm.OmniDFAModel(args.backbone, False, embed_dim=args.embed_dim, dual_path=True).to(device).eval()
    g = torch.randn(1, 3, args.image_size, args.image_size, device=device)
    l = torch.randn(1, 3, args.image_size, args.image_size, device=device)
    fs = flops(sem, (g, l))
    with torch.no_grad():
        for _ in range(5):
            sem(g, l)
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(args.iters):
            sem(g, l)
        if device == "cuda":
            torch.cuda.synchronize()
        dt = (time.time() - t0) / args.iters * 1000
        vram = torch.cuda.max_memory_allocated() / 1e6 if device == "cuda" else 0
    print(f"[semantic dual] params={count_params(sem)/1e6:.2f}M  "
          f"FLOPs={'%.2f' % fs if fs else 'n/a'}G  VRAM={vram:.0f}MB  infer={dt:.1f}ms/img "
          f"(image_size={args.image_size})")

    # семантическая (single, без локального пути)
    sem1 = tm.OmniDFAModel(args.backbone, False, embed_dim=args.embed_dim, dual_path=False).to(device).eval()
    fs1 = flops(sem1, (g,))
    print(f"[semantic single] params={count_params(sem1)/1e6:.2f}M  FLOPs={'%.2f' % fs1 if fs1 else 'n/a'}G")

    # частотная ветвь (семантические модели выгружаем, чтобы мерить память честно)
    del sem, sem1
    if device == "cuda":
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    freq = FreqNet2(args.freq_size).to(device).eval()
    xf = torch.randn(1, 3, args.freq_size, args.freq_size, device=device)
    ff = flops(freq, (xf,))
    with torch.no_grad():
        for _ in range(5):
            freq(xf)
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(args.iters):
            freq(xf)
        if device == "cuda":
            torch.cuda.synchronize()
        dtf = (time.time() - t0) / args.iters * 1000
        vramf = torch.cuda.max_memory_allocated() / 1e6 if device == "cuda" else 0
    print(f"[frequency] params={count_params(freq)/1e6:.2f}M  "
          f"FLOPs={'%.2f' % ff if ff else 'n/a'}G  VRAM={vramf:.0f}MB  infer={dtf:.1f}ms/img "
          f"(size={args.freq_size})")


if __name__ == "__main__":
    main()
