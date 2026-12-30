"""Leave-one-generator-out (LOGO) прогон мультиклассового детектора (+ опц. частотная ветвь).

Для каждого отложенного семейства и сида:
  1) build_xgen2.py -> data_xgen2_<holdout>_s<seed> (holdout только в test);
  2) train_multi.py -> runs/logo/<holdout>_s<seed>/best.pt;
  3) eval_multi.py  -> eval.json (AUC всех open-set скоров: sem/maxfake/energy/entropy/mahal[/freq/ens]).

В конце — сводка mean±std по сидам и по всем holdout'ам -> <out_dir>/logo_summary.json.

    python scripts/run_logo.py --holdouts faceswap stylegan2 diffusion rajugan --seeds 42 \
        --per_family 800 --epochs 10 --freq 0
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PY = sys.executable


def run(cmd):
    print("\n$", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, cwd=ROOT)
    if r.returncode != 0:
        raise SystemExit(f"команда упала (rc={r.returncode}): {' '.join(cmd)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdouts", nargs="+", default=["faceswap", "stylegan2", "diffusion", "rajugan"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42])
    ap.add_argument("--out_dir", default="runs/logo")
    ap.add_argument("--full", default="data_ham_full")
    ap.add_argument("--cross", default="data_ham_cross")
    ap.add_argument("--per_family", type=int, default=800)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--uniformity", type=float, default=0.1)
    ap.add_argument("--backbone", default="convnext_tiny")
    ap.add_argument("--image_size", type=int, default=160)
    ap.add_argument("--pretrained", type=int, default=1)
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--freq", type=int, default=0)
    ap.add_argument("--freq_size", type=int, default=256)
    ap.add_argument("--freq_weight", type=float, default=1.0)
    ap.add_argument("--freq_lr", type=float, default=3e-4)
    ap.add_argument("--ensemble_w", type=float, default=1.0)
    ap.add_argument("--skip_existing", action="store_true")
    a = ap.parse_args()

    os.makedirs(a.out_dir, exist_ok=True)
    results = {}
    for seed in a.seeds:
        for h in a.holdouts:
            tag = f"{h}_s{seed}"
            ddir = os.path.join(ROOT, f"data_xgen2_{tag}")
            rdir = os.path.join(ROOT, a.out_dir, tag)
            eval_json = os.path.join(rdir, "eval.json")
            if not (a.skip_existing and os.path.exists(eval_json)):
                run([PY, os.path.join(HERE, "build_xgen2.py"), "--out", ddir, "--holdout", h,
                     "--full", a.full, "--cross", a.cross, "--per_family", str(a.per_family),
                     "--seed", str(seed)])
                cmd = [PY, os.path.join(HERE, "train_multi.py"), "--root", ddir,
                       "--out", os.path.join(a.out_dir, tag),
                       "--backbone", a.backbone, "--pretrained", str(a.pretrained),
                       "--image_size", str(a.image_size), "--epochs", str(a.epochs),
                       "--batch", str(a.batch), "--lr", str(a.lr),
                       "--uniformity", str(a.uniformity), "--patience", str(a.patience),
                       "--num_workers", str(a.num_workers), "--seed", str(seed),
                       "--freq", str(a.freq), "--freq_size", str(a.freq_size),
                       "--freq_weight", str(a.freq_weight), "--freq_lr", str(a.freq_lr),
                       "--ensemble_w", str(a.ensemble_w)]
                run(cmd)
                run([PY, os.path.join(HERE, "eval_multi.py"),
                     "--ckpt", os.path.join(a.out_dir, tag, "best.pt"), "--root", ddir,
                     "--num_workers", str(a.num_workers), "--json", eval_json])
            with open(eval_json, encoding="utf-8") as f:
                ev = json.load(f)
            results[tag] = {"holdout": h, "seed": seed,
                            "auc": ev["per_generator"].get(h, {}), "overall": ev["overall"]}

    # сводка
    scores = sorted({k for r in results.values() for k in r["auc"]})
    summary = {"runs": results, "per_holdout": {}, "global": {}}
    for h in a.holdouts:
        rows = [r["auc"] for r in results.values() if r["holdout"] == h]
        summary["per_holdout"][h] = {}
        for k in scores:
            vals = [r[k] for r in rows if k in r]
            if vals:
                summary["per_holdout"][h][k] = {
                    "mean": float(sum(vals) / len(vals)),
                    "std": float((sum((v - sum(vals) / len(vals)) ** 2 for v in vals) / max(len(vals) - 1, 1)) ** 0.5) if len(vals) > 1 else 0.0,
                    "n": len(vals),
                }
    for k in scores:
        vals = [r["auc"][k] for r in results.values() if k in r["auc"]]
        if vals:
            summary["global"][k] = {
                "mean": float(sum(vals) / len(vals)),
                "min": float(min(vals)), "max": float(max(vals)), "n": len(vals),
            }
    out = os.path.join(ROOT, a.out_dir, "logo_summary.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n=== LOGO SUMMARY (AUC на отложенном семействе) ===")
    hdr = "holdout".ljust(12) + "".join(k.rjust(10) for k in scores)
    print(hdr)
    for h in a.holdouts:
        line = h.ljust(12)
        for k in scores:
            v = summary["per_holdout"][h].get(k)
            line += (f"{v['mean']:.3f}±{v['std']:.3f}".rjust(10) if v else "—".rjust(10))
        print(line)
    print("GLOBAL mean: " + "  ".join(f"{k}={summary['global'][k]['mean']:.4f}"
                                      f" [{summary['global'][k]['min']:.3f}..{summary['global'][k]['max']:.3f}]"
                                      for k in scores))
    print("->", out)


if __name__ == "__main__":
    main()
