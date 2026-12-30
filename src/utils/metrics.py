"""Метрики детекции: ACC, AP, ROC AUC, EER, F1 + отдельно real/fake accuracy."""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    roc_auc_score,
    roc_curve,
)


def compute_eer(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Equal Error Rate: где FPR ~= FNR. scores: больше => фейк."""
    fpr, tpr, _ = roc_curve(y_true, scores)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fnr - fpr)))
    return float((fpr[idx] + fnr[idx]) / 2.0)


def best_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    fpr, tpr, thr = roc_curve(y_true, scores)
    j = tpr - fpr
    return float(thr[int(np.nanargmax(j))])


def detection_metrics(
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: Optional[float] = None,
) -> Dict[str, float]:
    """y_true: 0=real, 1=fake. scores: больше => фейк."""
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores, dtype=float)
    thr = best_threshold(y_true, scores) if threshold is None else float(threshold)
    pred = (scores >= thr).astype(int)

    out: Dict[str, float] = {
        "acc": float(accuracy_score(y_true, pred)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "threshold": thr,
    }
    try:
        out["ap"] = float(average_precision_score(y_true, scores))
        out["roc_auc"] = float(roc_auc_score(y_true, scores))
        out["eer"] = compute_eer(y_true, scores)
    except ValueError:
        out["ap"] = out["roc_auc"] = out["eer"] = float("nan")

    real_mask = y_true == 0
    fake_mask = y_true == 1
    out["real_acc"] = float((pred[real_mask] == 0).mean()) if real_mask.any() else float("nan")
    out["fake_acc"] = float((pred[fake_mask] == 1).mean()) if fake_mask.any() else float("nan")
    return out


def format_metrics(m: Dict[str, float]) -> str:
    keys = ["acc", "ap", "roc_auc", "eer", "f1", "real_acc", "fake_acc", "threshold"]
    return " | ".join(f"{k}={m[k]:.4f}" for k in keys if k in m and not np.isnan(m[k]))
