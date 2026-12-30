"""Локальное обучение детектора real/fake с мониторингом в реальном времени.

Отличия от train_manifest.py (Colab):
  * всё логируется в каталог запуска (<run_dir>):
      - metrics.csv   — одна строка на эпоху (для графиков и внешнего анализа);
      - status.json   — текущий статус (epoch/total/best/статус);
      - train.log      — дубль консоли;
      - tb/            — события TensorBoard (если он установлен);
      - dashboard.html — автономная веб-панель (canvas, без CDN) для metrics.csv.
  * градиентная аккумуляция (--accum) — чтобы влезало в слабую GPU (T1000, 4 ГБ);
  * модель/лоссы/метрики берутся из train_manifest.py (единый источник правды).

Примеры:
    # быстрый дымовой прогон (мало эпох)
    python scripts/train_local.py --root data_synth --epochs 8 --name smoke

    # реальный прогон
    python scripts/train_local.py --root data --epochs 60 --name base --batch_fake 12 --batch_real 4
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
import time
from datetime import datetime

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_manifest as tm  # noqa: E402

METRIC_KEYS = ["acc", "ap", "roc_auc", "eer", "f1", "real_acc", "fake_acc", "thr"]


class Tee:
    """Пишет stdout в консоль и в файл."""

    def __init__(self, path: str):
        self.f = open(path, "a", buffering=1, encoding="utf-8")
        self.stdout = sys.stdout

    def write(self, s: str):
        self.stdout.write(s)
        self.f.write(s)

    def flush(self):
        self.stdout.flush()
        self.f.flush()


def write_status(run_dir: str, **kw) -> None:
    kw["updated"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    tmp = os.path.join(run_dir, "status.json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(kw, f, ensure_ascii=False)
    os.replace(tmp, os.path.join(run_dir, "status.json"))


def append_metrics(run_dir: str, row: dict) -> None:
    path = os.path.join(run_dir, "metrics.csv")
    keys = ["epoch", "time_s", "lr", "loss", "gamma", *METRIC_KEYS, "best_roc_auc"]
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in keys})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data_synth")
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--runs_dir", default="runs")
    ap.add_argument("--name", default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val_frac", type=float, default=0.15)
    ap.add_argument("--image_size", type=int, default=224)
    ap.add_argument("--local_crop_size", type=int, default=224)
    ap.add_argument("--backbone", default="convnext_tiny")
    ap.add_argument("--no_pretrained", action="store_true")
    ap.add_argument("--init_ckpt", default=None,
                    help="дообучение (warm-start): инициализировать веса и центр из чекпоинта")
    ap.add_argument("--dual_path", type=int, default=1)
    ap.add_argument("--embed_dim", type=int, default=128)
    ap.add_argument("--face_crop", choices=["none", "mtcnn"], default="none")
    ap.add_argument("--margin", type=float, default=0.3)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch_fake", type=int, default=12)
    ap.add_argument("--batch_real", type=int, default=4)
    ap.add_argument("--accum", type=int, default=1, help="градиентная аккумуляция шагов")
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--weight_decay", type=float, default=0.05)
    ap.add_argument("--tau", type=float, default=0.07)
    ap.add_argument("--lam_center", type=float, default=0.01)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--num_workers", type=int, default=3)
    ap.add_argument("--mp", choices=["spawn", "fork"], default=None,
                    help="метод старта воркеров DataLoader (по умолчанию spawn на CUDA)")
    ap.add_argument("--log_every", type=int, default=20, help="шагов между записями прогресса")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--limit_per_class", type=int, default=0,
                    help="случайно взять не более N примеров каждого класса")
    ap.add_argument("--resume", action="store_true", help="продолжить из run_dir/last.pt")
    ap.add_argument("--center_lr_mult", type=float, default=20.0,
                    help="множитель LR для центр-параметра (лечит отставание центра)")
    args = ap.parse_args()

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    name = args.name or f"run_{ts}"
    run_dir = os.path.join(args.runs_dir, name)
    os.makedirs(run_dir, exist_ok=True)
    if args.resume:
        ck_path = os.path.join(run_dir, "last.pt")
    else:
        # новый запуск — чистим логи, чтобы не было дублей эпох
        for f in ("metrics.csv", "last.pt"):
            p = os.path.join(run_dir, f)
            if os.path.exists(p):
                os.remove(p)

    tee = Tee(os.path.join(run_dir, "train.log"))
    sys.stdout = tee

    print(f"=== запуск {name} @ {ts} ===")
    print("аргументы:", vars(args))

    random_seed = args.seed
    import random as _random
    _random.seed(random_seed)
    np.random.seed(random_seed)
    torch.manual_seed(random_seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda"
    if device == "cuda":
        torch.backends.cudnn.benchmark = True
        print("GPU:", torch.cuda.get_device_name(0),
              f"{torch.cuda.get_device_properties(0).total_memory/1e9:.1f} ГБ")

    manifest = args.manifest or os.path.join(args.root, "manifest.csv")
    rows = list(csv.DictReader(open(manifest, encoding="utf-8")))
    if args.limit:
        rows = rows[: args.limit]

    def _cap(rs):
        if not args.limit_per_class:
            return rs
        import random as _r
        by = {0: [], 1: []}
        for x in rs:
            by[int(x["label"])].append(x)
        rr = _r.Random(args.seed)
        out = []
        for lab in (0, 1):
            if len(by[lab]) > args.limit_per_class:
                by[lab] = rr.sample(by[lab], args.limit_per_class)
            out += by[lab]
        rr.shuffle(out)
        return out

    if rows and "split" in rows[0]:
        tr = _cap([r for r in rows if r["split"] == "train"])
        va = [r for r in rows if r["split"] == "val"]
        print("используются официальные сплиты из манифеста: train/val")
    else:
        tr, va = tm.split_rows(_cap(rows), args.val_frac, args.seed)
    print(f"данные: train={len(tr)} val={len(va)}  device={device}  amp={use_amp}")

    ds_tr = tm.ManifestDataset(args.root, tr, args.face_crop, args.margin, device,
                               args.image_size, args.local_crop_size, train=True)
    ds_va = tm.ManifestDataset(args.root, va, args.face_crop, args.margin, device,
                               args.image_size, args.local_crop_size, train=False)
    bs = args.batch_fake + args.batch_real
    samp = tm.make_sampler(tr, fake_ratio=args.batch_fake / max(args.batch_real, 1))
    dl_kw = dict(num_workers=args.num_workers, pin_memory=use_amp)
    if args.num_workers > 0:
        # ВАЖНО: не форкать после инициализации CUDA. Иначе воркеры наследуют
        # CUDA-контекст (/dev/nvidia*), дублируют память и уводят машину в swap.
        ctx = args.mp or ("spawn" if device == "cuda" else "fork")
        dl_kw.update(multiprocessing_context=ctx, persistent_workers=True,
                     prefetch_factor=2)
    dl_tr = DataLoader(ds_tr, bs, sampler=samp, drop_last=True, **dl_kw)
    dl_va = DataLoader(ds_va, bs, shuffle=False, **dl_kw)

    model = tm.OmniDFAModel(args.backbone, not args.no_pretrained,
                            embed_dim=args.embed_dim, dual_path=bool(args.dual_path)).to(device)
    center = tm.SphereCenterLoss(model.embed_dim).to(device)
    if args.init_ckpt:
        ck = torch.load(args.init_ckpt, map_location="cpu")
        model.load_state_dict(ck["model"])
        if "center" in ck and ck["center"].shape == center.center.shape:
            with torch.no_grad():
                center.center.copy_(ck["center"].to(device))
        print(f"warm-start: веса и центр взяты из {args.init_ckpt}")
    supcon = tm.SupConLoss(args.tau)
    boundary = tm.BoundaryEstimator()
    # центр — отдельная группа параметров с повышенным LR (лечит отставание центра при warm-start)
    opt = torch.optim.AdamW([
        {"params": model.parameters(), "lr": args.lr, "weight_decay": args.weight_decay},
        {"params": center.parameters(), "lr": args.lr * args.center_lr_mult, "weight_decay": 0.0},
    ], lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    start_epoch, best = 1, -1e9
    if args.resume and os.path.exists(os.path.join(run_dir, "last.pt")):
        st = torch.load(os.path.join(run_dir, "last.pt"), map_location="cpu")
        model.load_state_dict(st["model"])
        if "center" in st:
            with torch.no_grad():
                center.center.copy_(st["center"].to(device))
        if "opt" in st:
            opt.load_state_dict(st["opt"])
        if "sched" in st:
            sched.load_state_dict(st["sched"])
        start_epoch = int(st.get("epoch", 0)) + 1
        best = float(st.get("best", -1e9))
        print(f"resume: продолжаю с эпохи {start_epoch}, best={best:.4f}")

    try:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(os.path.join(run_dir, "tb"))
        print("TensorBoard: включён ->", os.path.join(run_dir, "tb"))
    except Exception as e:  # noqa: BLE001
        writer = None
        print("TensorBoard недоступен:", e)

    if os.path.exists(os.path.join(os.path.dirname(__file__), "live_dashboard.html")):
        shutil.copy(os.path.join(os.path.dirname(__file__), "live_dashboard.html"),
                    os.path.join(run_dir, "dashboard.html"))

    no_imp = 0
    ckpt = os.path.join(run_dir, "best.pt")
    write_status(run_dir, status="running", epoch=0, total_epochs=args.epochs,
                 best_roc_auc=None, device=device, backbone=args.backbone)

    for ep in range(start_epoch, args.epochs + 1):
        model.train()
        t0 = time.time()
        run_loss = 0.0
        opt.zero_grad(set_to_none=True)
        nsteps = len(dl_tr)
        pbar = tqdm(dl_tr, desc=f"ep {ep}/{args.epochs}", leave=False)
        for step, b in enumerate(pbar):
            g = b["global"].to(device, non_blocking=True)
            l = b["local"].to(device, non_blocking=True)
            y = b["label"].to(device, non_blocking=True)
            with torch.cuda.amp.autocast(enabled=use_amp):
                emb = model(g, l)
                loss = supcon(emb, y) + args.lam_center * center(emb, y == 0)
                loss = loss / args.accum
            scaler.scale(loss).backward()
            if (step + 1) % args.accum == 0:
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
            run_loss += float(loss.detach()) * args.accum
            with torch.no_grad():
                boundary.update(emb[y == 0].detach(), center.center.detach())
            if args.log_every and (step + 1) % args.log_every == 0:
                avg = run_loss / (step + 1)
                pbar.set_postfix(loss=f"{avg:.4f}", gamma=f"{boundary.gamma:.3f}")
                print(f"  [ep {ep}][{step+1}/{nsteps}] loss={avg:.4f} "
                      f"gamma={boundary.gamma:.3f} {time.time()-t0:.0f}s", flush=True)
                write_status(run_dir, status="running", epoch=ep - 1,
                             total_epochs=args.epochs, best_roc_auc=(best if best > -1e8 else None),
                             step=f"{step+1}/{nsteps}", epoch_loss=round(avg, 4),
                             device=device, backbone=args.backbone)
        sched.step()

        lr_now = opt.param_groups[0]["lr"]
        m = tm.evaluate(model, dl_va, center.center, device)
        dt = time.time() - t0
        loss_avg = run_loss / max(len(dl_tr), 1)
        print(f"[ep {ep:3d}/{args.epochs}] loss={loss_avg:.4f} gamma={boundary.gamma:.3f} "
              f"{tm.fmt(m)} ({dt:.0f}s)")

        improved = m["roc_auc"] > best + 1e-4
        if improved:
            best = m["roc_auc"]
            no_imp = 0
            torch.save({"model": model.state_dict(), "center": center.center.detach().cpu(),
                        "embed_dim": model.embed_dim, "gamma": boundary.gamma,
                        "args": vars(args), "epoch": ep, "metrics": m}, ckpt)
            print(f"   saved best (roc_auc={best:.4f})")
        else:
            no_imp += 1
        # last.pt — КАЖДУЮ эпоху, с состоянием оптимизатора/шедулера (для resume)
        torch.save({"model": model.state_dict(), "center": center.center.detach().cpu(),
                    "embed_dim": model.embed_dim, "gamma": boundary.gamma,
                    "args": vars(args), "epoch": ep, "metrics": m, "best": best,
                    "opt": opt.state_dict(), "sched": sched.state_dict()},
                   os.path.join(run_dir, "last.pt"))

        row = {"epoch": ep, "time_s": round(dt, 1), "lr": lr_now, "loss": loss_avg,
               "gamma": boundary.gamma, "best_roc_auc": best, **m}
        append_metrics(run_dir, row)
        write_status(run_dir, status="running", epoch=ep, total_epochs=args.epochs,
                     best_roc_auc=best, last=m, no_improve=no_imp, device=device,
                     backbone=args.backbone)
        if writer is not None:
            writer.add_scalar("loss/train", loss_avg, ep)
            writer.add_scalar("lr", lr_now, ep)
            for k in METRIC_KEYS:
                v = m.get(k)
                if v is not None and not (isinstance(v, float) and np.isnan(v)):
                    writer.add_scalar(f"val/{k}", float(v), ep)
            writer.flush()

        if not improved and no_imp >= args.patience:
            print(f"early stopping на эпохе {ep} (patience={args.patience})")
            break

    if writer is not None:
        writer.close()
    write_status(run_dir, status="done", epoch=ep, total_epochs=args.epochs,
                 best_roc_auc=best, device=device, backbone=args.backbone)
    print(f"=== ГОТОВО. best roc_auc={best:.4f}. run_dir={run_dir} ===")
    sys.stdout = tee.stdout


if __name__ == "__main__":
    main()
