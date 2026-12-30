"""Оценка детектора: метрики по валидационной/тестовой выборке.

Запуск:
    python src/eval_detection.py --config configs/config.yaml --ckpt outputs/best.pt
"""
from __future__ import annotations

import argparse

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from src.data.omnifake_dataset import OmniFakeDataset, build_transforms
from src.losses import angular_distance
from src.models.omnidfa import OmniDFAModel
from src.utils.metrics import detection_metrics, format_metrics


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", default=None, help="переопределить split (например val)")
    args = ap.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = cfg.get("device", "cuda") if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(args.ckpt, map_location="cpu")
    model = OmniDFAModel(**cfg["model"]).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    center = ckpt["center"].to(device)
    gamma = float(ckpt.get("gamma", 0.0))

    dcfg = cfg["data"]
    split = args.split or dcfg.get("val_subdir", "val")
    tf_g, tf_l = build_transforms(dcfg["image_size"], dcfg["local_crop_size"], train=False, cfg=None)
    ds = OmniFakeDataset(
        root=dcfg["root"], split=split, generators=dcfg.get("generators") or None,
        num_real=dcfg.get("num_real"), num_fake_per_gen=dcfg.get("num_fake_per_gen"),
        face_crop=dcfg.get("face_crop", True), face_margin=dcfg.get("face_margin", 0.3),
        face_fallback_full=dcfg.get("face_fallback_full", True),
        transform_global=tf_g, transform_local=tf_l,
    )
    loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=dcfg.get("num_workers", 2))

    scores, y_true = [], []
    with torch.no_grad():
        for batch in loader:
            emb = model(batch["global"].to(device), batch["local"].to(device))
            scores.append(angular_distance(emb, center).cpu().numpy())
            y_true.append(batch["label"].numpy())
    scores = np.concatenate(scores)
    y_true = np.concatenate(y_true)

    m = detection_metrics(y_true, scores)
    print("Метрики (порог подобран по J-статистике):")
    print("  " + format_metrics(m))
    if gamma > 0:
        mg = detection_metrics(y_true, scores, threshold=gamma)
        print(f"Метрики (порог gamma={gamma:.4f}):")
        print("  " + format_metrics(mg))


if __name__ == "__main__":
    main()
