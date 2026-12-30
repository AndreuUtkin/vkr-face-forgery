"""Рисунки архитектуры: семантическая (OmniDFA-подобная) и частотная ветви."""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.makedirs("figures", exist_ok=True)


def box(ax, x, y, w, h, t, c="#eef3fb", fs=8.5):
    ax.add_patch(plt.Rectangle((x, y), w, h, fc=c, ec="k", lw=1))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs)


def arrow(ax, a, b):
    ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="->", lw=1.2))


# --- семантическая ветвь ---
fig, ax = plt.subplots(figsize=(12, 4)); ax.axis("off"); ax.set_xlim(0, 12); ax.set_ylim(0, 4)
box(ax, 0.1, 1.6, 1.5, 0.9, "Вход\n(global, local)\n3×160×160", "#fff")
box(ax, 1.9, 1.6, 1.7, 0.9, "ConvNeXt-tiny\n(backbone)\n768 признаков")
box(ax, 3.9, 1.6, 1.4, 0.9, "proj\nLinear 768→512")
box(ax, 5.6, 1.6, 1.7, 0.9, "concat[global‖local]\n1024")
box(ax, 7.6, 1.6, 1.6, 0.9, "MLP\n1024→512→128\nGELU·Dropout")
box(ax, 9.5, 1.6, 1.4, 0.9, "embedding\n128 (L2-norm)", "#e6f5e6")
box(ax, 9.5, 0.2, 1.4, 0.9, "центр реальных\nc  +  граница γ", "#ffe9e9")
for a, b in [((1.6, 2.05), (1.9, 2.05)), ((3.6, 2.05), (3.9, 2.05)), ((5.3, 2.05), (5.6, 2.05)),
             ((7.3, 2.05), (7.6, 2.05)), ((9.2, 2.05), (9.5, 2.05)), ((10.2, 1.6), (10.2, 1.1))]:
    arrow(ax, a, b)
ax.text(6, 3.4, "Семантическая ветвь: детекция = угловое расстояние cos⁻¹(ẑ·ĉ) до центра реальных",
        ha="center", fontsize=10)
plt.tight_layout(); plt.savefig("figures/architecture.png", dpi=140); plt.close()

# --- частотная ветвь ---
fig, ax = plt.subplots(figsize=(12, 3.6)); ax.axis("off"); ax.set_xlim(0, 12); ax.set_ylim(0, 3.6)
box(ax, 0.1, 1.3, 1.6, 0.9, "Сырое\nизображение\n3×256×256", "#fff")
box(ax, 2.0, 2.0, 2.0, 0.9, "дескриптор:\nhigh-pass + log|DCT| + log|FFT|\n(3ch)", "#fff7e6")
box(ax, 2.0, 0.4, 2.0, 0.9, "радиальный\nпрофиль спектра\n(R=129)", "#fff7e6")
box(ax, 4.6, 1.3, 1.8, 0.9, "CNN\n3→24→48→96\n(stride 2, BN, GELU)")
box(ax, 6.9, 0.4, 1.6, 0.9, "MLP\n129→64→32")
box(ax, 6.9, 2.0, 1.6, 0.9, "GAP→96")
box(ax, 8.9, 1.3, 1.7, 0.9, "concat→128\nLinear→1\n(logit)", "#e6f5e6")
for a, b in [((1.7, 1.75), (2.0, 2.3)), ((1.7, 1.75), (2.0, 0.85)), ((4.0, 2.45), (4.6, 1.9)),
             ((4.0, 0.85), (6.9, 0.85)), ((6.4, 1.75), (6.9, 2.3)), ((8.5, 2.45), (8.9, 1.9)),
             ((8.5, 0.85), (8.9, 1.6))]:
    arrow(ax, a, b)
ax.text(6, 3.2, "Частотная ветвь: спектральные артефакты генерации (P1.8)", ha="center", fontsize=10)
plt.tight_layout(); plt.savefig("figures/freq_arch.png", dpi=140); plt.close()

print("OK: figures/architecture.png, figures/freq_arch.png")
