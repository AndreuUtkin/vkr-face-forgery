"""Обучение детектора поддельных изображений лица (baseline OmniDFA + частотная ветвь).

Запуск:
    python src/train.py --config configs/config.yaml
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm

from src.data.omnifake_dataset import OmniFakeDataset, build_transforms
from src.losses import BoundaryEstimator, SphereCenterLoss, SupConLoss, angular_distance
from src.models.omnidfa import OmniDFAModel
from src.utils.metrics import detection_metrics, format_metrics


def set_seed(seed: int) -> None:
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_ratio_sampler(labels, fake_ratio: float = 8.0) -> WeightedRandomSampler:
    labels = np.asarray(labels)
    n_real = int((labels == 0).sum()) or 1
    n_fake = int((labels == 1).sum()) or 1
    w = np.where(labels == 1, fake_ratio / n_fake, 1.0 / n_real)
    return WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), num_samples=len(labels), replacement=True)


@torch.no_grad()
def evaluate(model, loader, center, device, use_freq=False, freq_model=None):
    model.eval()
    scores, y_true = [], []
    for batch in loader:
        g = batch["global"].to(device)
        l = batch["local"].to(device)
        emb = model(g, l)
        dist = angular_distance(emb, center.to(device)).cpu().numpy()
        if use_freq and freq_model is not None:
            _, radial = freq_model(batch["global"].to(device))
            dist = dist + radial.mean(dim=1).cpu().numpy()
        scores.append(dist)
        y_true.append(batch["label"].numpy())
    scores = np.concatenate(scores)
    y_true = np.concatenate(y_true)
    return detection_metrics(y_true, scores)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    set_seed(cfg.get("seed", 42))
    device = cfg.get("device", "cuda") if torch.cuda.is_available() else "cpu"
    os.makedirs(cfg.get("output_dir", "outputs"), exist_ok=True)

    dcfg = cfg["data"]
    tf_global_tr, tf_local_tr = build_transforms(
        dcfg["image_size"], dcfg["local_crop_size"], train=True, cfg=cfg.get("augment"))
    tf_global_va, tf_local_va = build_transforms(
        dcfg["image_size"], dcfg["local_crop_size"], train=False, cfg=cfg.get("augment"))

    common = dict(
        root=dcfg["root"], generators=dcfg.get("generators") or None,
        face_crop=dcfg.get("face_crop", True), face_margin=dcfg.get("face_margin", 0.3),
        face_fallback_full=dcfg.get("face_fallback_full", True), seed=cfg.get("seed", 42),
    )
    train_ds = OmniFakeDataset(
        split=dcfg.get("train_subdir", "train"),
        num_real=dcfg.get("num_real"), num_fake_per_gen=dcfg.get("num_fake_per_gen"),
        transform_global=tf_global_tr, transform_local=tf_local_tr, **common)
    val_ds = OmniFakeDataset(
        split=dcfg.get("val_subdir", "val"),
        num_real=dcfg.get("num_real"), num_fake_per_gen=dcfg.get("num_fake_per_gen"),
        transform_global=tf_global_va, transform_local=tf_local_va, **common)

    labels = [s[1] for s in train_ds.samples]
    sampler = make_ratio_sampler(labels, fake_ratio=float(cfg["train"]["batch_fake"]) / cfg["train"]["batch_real"])
    train_loader = DataLoader(
        train_ds, batch_size=cfg["train"]["batch_fake"] + cfg["train"]["batch_real"],
        sampler=sampler, num_workers=dcfg.get("num_workers", 2), drop_last=True, pin_memory=True)
    val_loader = DataLoader(
        val_ds, batch_size=cfg["train"]["batch_fake"] + cfg["train"]["batch_real"],
        shuffle=False, num_workers=dcfg.get("num_workers", 2), pin_memory=True)

    mcfg = cfg["model"]
    model = OmniDFAModel(**mcfg).to(device)
    center_loss = SphereCenterLoss(model.embed_dim).to(device)
    supcon = SupConLoss(tau=cfg["loss"]["supcon"]["tau"])
    boundary = BoundaryEstimator(beta=cfg["loss"]["boundary"]["beta"],
                                 init_gamma=cfg["loss"]["boundary"]["init_gamma"])

    params = list(model.parameters()) + list(center_loss.parameters())
    opt = torch.optim.AdamW(params, lr=cfg["train"]["lr"], weight_decay=cfg["train"]["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["train"]["epochs"])
    scaler = torch.cuda.amp.GradScaler(enabled=cfg["train"].get("amp", True) and device == "cuda")

    lam = cfg["loss"]["center"]["lambda"]

    es = cfg.get("early_stopping", {}) or {}
    es_enabled = bool(es.get("enabled", True))
    es_monitor = es.get("monitor", "roc_auc")
    es_mode = es.get("mode", "max")
    es_patience = int(es.get("patience", 10))
    es_min_delta = float(es.get("min_delta", 0.0))
    sign = 1.0 if es_mode == "max" else -1.0

    best_signed = -float("inf")
    epochs_no_improve = 0
    ckpt_path = os.path.join(cfg["output_dir"], "best.pt")
    max_epochs = int(cfg["train"]["epochs"])

    for epoch in range(1, max_epochs + 1):
        model.train()
        t0 = time.time()
        running = 0.0
        for batch in tqdm(train_loader, desc=f"epoch {epoch}"):
            g = batch["global"].to(device, non_blocking=True)
            l = batch["local"].to(device, non_blocking=True)
            y = batch["label"].to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=scaler.is_enabled()):
                emb = model(g, l)
                loss = torch.zeros((), device=device)
                if cfg["loss"]["supcon"]["enabled"]:
                    loss = loss + supcon(emb, y)
                if cfg["loss"]["center"]["enabled"]:
                    loss = loss + lam * center_loss(emb, y == 0)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            running += float(loss.detach())

            with torch.no_grad():
                real_emb = emb[y == 0]
                boundary.update(real_emb.detach(), center_loss.center.detach())

        sched.step()
        metrics = evaluate(model, val_loader, center_loss.center, device)
        print(f"[ep {epoch}] loss={running/len(train_loader):.4f} "
              f"gamma={boundary.gamma:.4f} {format_metrics(metrics)} ({time.time()-t0:.0f}s)")

        current = metrics.get(es_monitor, metrics.get("roc_auc", float("nan")))
        signed = sign * float(current)
        improved = signed > best_signed + es_min_delta

        if improved or not np.isfinite(best_signed):
            best_signed = signed
            epochs_no_improve = 0
            torch.save({
                "model": model.state_dict(),
                "center": center_loss.center.detach().cpu(),
                "embed_dim": model.embed_dim,
                "gamma": boundary.gamma,
                "config": cfg,
                "metrics": metrics,
                "epoch": epoch,
            }, ckpt_path)
            print(f"  saved: {ckpt_path} ({es_monitor}={current:.4f})")
        else:
            epochs_no_improve += 1
            print(f"  без улучшения {es_monitor}: {epochs_no_improve}/{es_patience}")
            if es_enabled and epochs_no_improve >= es_patience:
                print(f"Early stopping на эпохе {epoch}: нет роста {es_monitor} "
                      f"{es_patience} эпох.")
                break

    best_metric = sign * best_signed
    print(f"Готово. best {es_monitor}={best_metric:.4f} (эпох пройдено: {epoch})")


if __name__ == "__main__":
    main()
