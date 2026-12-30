"""Ансамблирование семантического (OmniDFA) и частотного скоров детекции."""
from __future__ import annotations

from typing import Optional

import numpy as np


def _zscore(x: np.ndarray, mu: float = None, sigma: float = None):
    mu = float(np.mean(x)) if mu is None else mu
    sigma = float(np.std(x) + 1e-8) if sigma is None else sigma
    return (x - mu) / sigma, mu, sigma


class ScoreEnsemble:
    """Комбинирует скоры (больше => фейк).

    По умолчанию — взвешенная сумма стандартизованных скоров. При fit(use_lr=True)
    обучается логистическая регрессия (нужна размеченная выборка).
    """

    def __init__(self, w_sem: float = 1.0, w_freq: float = 0.5):
        self.w_sem = w_sem
        self.w_freq = w_freq
        self._stat = {}
        self._lr = None

    def fit(self, sem: np.ndarray, freq: np.ndarray, y: np.ndarray, use_lr: bool = False) -> "ScoreEnsemble":
        sem_z, m1, s1 = _zscore(sem)
        freq_z, m2, s2 = _zscore(freq)
        self._stat = {"sem": (m1, s1), "freq": (m2, s2)}
        if use_lr:
            from sklearn.linear_model import LogisticRegression

            X = np.stack([sem_z, freq_z], axis=1)
            self._lr = LogisticRegression(max_iter=1000).fit(X, y)
        return self

    def predict(self, sem: np.ndarray, freq: np.ndarray) -> np.ndarray:
        if "sem" in self._stat:
            m1, s1 = self._stat["sem"]
            m2, s2 = self._stat["freq"]
            sem_z, freq_z = _zscore(sem, m1, s1)[0], _zscore(freq, m2, s2)[0]
        else:
            sem_z, freq_z = _zscore(sem)[0], _zscore(freq)[0]
        if self._lr is not None:
            X = np.stack([sem_z, freq_z], axis=1)
            return self._lr.predict_proba(X)[:, 1]
        return self.w_sem * sem_z + self.w_freq * freq_z
