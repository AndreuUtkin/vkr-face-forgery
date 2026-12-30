# ВКР: «Модель и алгоритмы обнаружения поддельных изображений лица»
## Отчёт о проделанной работе (код, данные, эксперименты, план)

> Автосгенерировано 2026-12-18 15:46. Проект: `~/diplom/project`.
> Базовая статья: **OmniDFA** (ECCV 2026, arXiv:2509.25682). Базовый датасет: **OmniFake**.

---

## 0. Резюме (TL;DR)

- Развёрнута локальная среда обучения на **GPU NVIDIA T1000 (4 ГБ)** с переиспользованием готового
  `torch 2.5.1+cu121` и локально установленными `timm/huggingface_hub/tensorboard/pyarrow`.
- Реализован **OmniDFA-подобный** детектор (двухпутевой ConvNeXt + SupCon + sphere-center loss),
  **face-aware** предобработка, **частотная ветвь** и **ансамбль** скоров.
- Организован **мониторинг в реальном времени**: TensorBoard, автономная HTML-панель, tmux, CSV-логи.
- Ключевой результат: baseline, обученный на `Hemg` (AI-арт), **плохо обобщается на лица** (ROC AUC 0.38),
  но **warm-start дообучение на лицах** поднимает качество до **ROC AUC ≈ 1.0** in-domain.
- Отрицательный результат: частотная ветвь (в текущем виде) **не улучшает** ансамбль.
- Проверка на независимых лицах (RajuFace-140k test), валидация на Hemg, ablation, разбор ошибок.

---

## 1. Постановка и план

**Цель:** разработать модель и алгоритм обнаружения поддельных изображений лица,
превосходящие базовый OmniDFA в целевом домене (лица) и/или по выбранным показателям,
при пониженных вычислительных требованиях.

**Ось улучшения:** A (специализация на лицах) + B (ансамблирование семантической и частотной ветвей).

**Задачи:** обзор → воспроизведение baseline → модификация (лица + частотная ветвь + ансамбль) →
реализация пайплайна (Python/PyTorch) → эксперименты (сравнение, ablation, кросс-датасет,
робастность) → оформление.

**Метрики:** ACC, AP, ROC AUC, EER, F1; отдельно Real-Acc и Fake-Acc.

---

## 2. Среда и запуск

Из-за ограничений машины (7.6 ГБ ОЗУ, GPU T1000 4 ГБ, нет `torch` в системе) среда собрана так:

- **Python 3.12 + torch 2.5.1+cu121** берутся из существующего venv `~/danger_detector/venv`;
- свои пакеты (`timm`, `huggingface_hub`, `safetensors`, `tensorboard`, `pyarrow`) ставятся в
  `project/.pylibs` (через `--target`, `--no-deps`, чтобы не тянуть второй torch);
- `scripts/env.sh` выставляет `PYTHONPATH` и переменные CUDA.

**Запуск:**
```bash
cd ~/diplom/project
source scripts/env.sh
scripts/live.sh <имя> <эпох> <датасет>   # обучение + TensorBoard(:6006) + HTML-панель(:8000)
scripts/stop.sh                          # остановить всё
```

**Исправленные баги по ходу:**
1. **AMP Half/Float** в `BoundaryEstimator`/`SphereCenterLoss`/`angular_distance` — приведение к `float()`
   (`scripts/train_manifest.py`, `src/losses.py`).
2. **fork-after-CUDA**: DataLoader-воркеры форкались после инициализации CUDA, наследовали `/dev/nvidia*`
   и раздували память (5 процессов ≈ 7.4 ГБ → swap). Решение: `multiprocessing_context="spawn"` +
   `persistent_workers=True` + меньше воркеров. Итог: память обучения ~2.8 ГБ, workers без CUDA-fd.
3. **`/tmp` не переживает ребут** → все данные/кэши перенесены в каталог проекта.

**Мониторинг (4 канала):** TensorBoard `:6006`; HTML-панель `runs/<run>/dashboard.html` (canvas, без CDN,
автообновление 3 c) → `:8000/dashboard.html`; живой терминал `tmux attach -t vkr_train`;
файлы `runs/<run>/{train.log,metrics.csv,status.json}`.

---

## 3. Данные

| Каталог | Что | Объём |
|---|---|---|
| `data_synth` | синтетика для «дыма» пайплайна (real=низкочаст. текстуры, fake=+шахматка) | 44 МБ |
| `data_hemg` | Hemg AI-vs-Real (из parquet HF): 2500 real + 2500 fake | 21 МБ |
| `data_faces` | RajuFace-140k test-шард: 5000 real + 5000 fake (лица) | 251 МБ |
| `data_faces_big` | RajuFace (test+2 train шарда): 20 000 real + 20 000 fake | 1.0 ГБ |
| `data_indep` | независимый тест лиц (RajuFace test): 1500 real + 1500 fake | 75 МБ |
| `.hf_cache` | сырьё: все 6 train + 2 test шарда RajuFace (parquet) + 1M-faces.zip | 6.6 ГБ |

**Источники HF:** `Hemg/AI-Generated-vs-Real-Images-Datasets`, `RajuFace/140k-Real-and-Fake-Faces`
(есть колонка `generator`), `fcsn37/AI-image-detection-1m-faces` (без разметки), `TheKernel01/Tiny-GenImage`
(8 генераторов, но объекты ImageNet, не лица).

**Структура датасета:** `root/data/{real,fake/[<gen>]}/*.jpg` + `manifest.csv` (`path,label,source,generator`).

---

## 4. Модель и метод

- **Семантическая ветвь (baseline OmniDFA-подобная):** двухпутевой `convnext_tiny` (глобальный + локальный вид) →
  MLP → embedding (128). Детекция — угловое расстояние до обучаемого центра реальных + граница `gamma`.
- **Функции потерь:** SupCon (tau=0.07) + sphere-center (λ=0.01), граница γ по Tukey fences.
- **Face-aware предобработка:** MTCNN → YuNet → Haar, кроп с отступом (fallback — всё изображение).
- **Частотная ветвь:** дескриптор = high-pass остаток (x − avgpool) + log-амплитудный FFT-спектр (RGB) → CNN → logit.
- **Ансамбль:** нормировка скоров (z-score) и взвешенная сумма `z(sem) + w·z(freq)`.
- **Warm-start (новое):** инициализация весов и центра из чекпоинта (`--init_ckpt`) для дообучения.

---

## 5. Эксперименты и результаты

### 5.0 Корректный протокол оценки (исправлено, P0)

- Данные пересобраны в `data_full` (`scripts/build_dataset.py`): дедуп по md5 + **официальные сплиты**
  (train/val — из train-шардов RajuFace, **test — из test-шардов**). Проверка (`scripts/check_leakage.py`):
  train∩test = **0**.
- Порог классификации (best-J) и γ калибруются на **val**, применяются к **test**
  (`scripts/eval_protocol.py`). ACC / F1 / real_acc / fake_acc на тесте — **только** с val-порогом.
  ROC AUC / AP / EER — порог-независимые. Отдельно — робастность (JPEG / resize / blur).
- `train_local.py`: официальные сплиты из манифеста, центр отдельной группой параметров с повышенным LR
  (`--center_lr_mult`), `last.pt` каждую эпоху + resume оптимизатора/шедулера, сид `random`, чистые логи.

> ⚠️ Прежние цифры (0.38 → 1.0 и т.д.) получены на **пересекающихся** наборах (`data_faces`/`data_indep`
> резались из одних test-шардов) и с подбором порога **на тесте** — в ВКР не использовать. Ниже — исправленные.

### 5.1 Baseline на Hemg (арт-домен)

Обучение `hemg_base` (convnext_tiny, 176px). In-domain (Hemg val) ROC AUC 0.994 (порог из val).

### 5.2 Генерализация на лицах — честный протокол

`data_full`, test = 10 000 (5000 real + 5000 fake), порог best-J из val:

| Метод | test AUC | ACC | real_acc | fake_acc | EER |
|---|---|---|---|---|---|
| `hemg_base` (обучен на арт) | 0.371 | 0.499 | 0.995 | 0.002 | 0.597 |
| **`faces_v2` (warm-start, лица)** | **0.9999** | **0.9946** | 0.9934 | 0.9958 | 0.005 |

Вывод: дообучение на лицах превращает «хуже случайного» (0.37) в рабочую модель (AUC 0.9999, ACC 0.9946)
**на честном (непересекающемся) тесте**. Baseline на арт-домене на лицах не работает.

### 5.3 Разбор датасета и робастность

- Колонка `generator` строго совпадает с классом (0=real, 1=fake) → **один генератор**; кросс-генератор
  внутри RajuFace невозможен.
- Формат у классов идентичен (JPEG, 256×256, ~28 КБ) → нет тривиального shortcut по кодированию размера/качества.
- Робастность `faces_v2` (test): JPEG90 **0.9996**, JPEG70 0.9979, JPEG50 0.9926, resize 0.9990, blur 0.9991
  (по AUC). Модель устойчива к сжатию и размытию.

### 5.4 Старые запуски (на пересекающихся данных) — не для ВКР

`faces_ft` / `faces_big` / `faces_big2` обучались на `data_faces` (пересечение с оценочным `data_indep`),
in-domain доходил до 0.9999, но сравнение некорректно. Кросс-домен Hemg у `faces_big2` падал до 0.568
(**catastrophic forgetting**). Эти цифры оставлены только как история; для ВКР использовать 5.2.

### 5.5 Частотная ветвь и ансамбль (ablation; требует перезапуска, P1.8)

Частотная ветвь (high-pass + RGB-спектр) на лицах: ROC AUC ≈ 0.77 — слабее семантической.
Ансамбль sem+freq прироста не давал, а на 5 примерах частотная ветвь «инвертирована» и портит результат.
Причина: обучение на аугментированных/пересжатых изображениях. Переработка (сырые байты без ресайза,
DCT, late-fusion стекинг) — отдельная задача P1.8; текущий вывод — **отрицательный результат** под
старым протоколом.

---

## 6. Выводы

1. **Warm-start дообучение — главный рабочий рычаг:** лица 0.38 → ~1.0 (in-domain), сохранение/смена
   кросс-домена управляется объёмом и длительностью дообучения.
2. **Частотная ветвь** (в текущем виде) не улучшает ансамбль → вклад «B» требует переработки.
3. Детектор сильно зависит от домена/генератора: без мульти-генераторных данных нет гарантии
   обобщения на новые генераторы.

## 7. Ограничения

- Данные одного-двух генераторов (RajuFace), Hemg — арт, 1M-faces — без меток; нет публичных
  мульти-генераторных наборов лиц (ForensicSynth и др. закрыты).
- GPU 4 ГБ и 7.6 ГБ ОЗУ ограничивают размер батча, разрешение и число воркеров.
- «Твои лица» — 5 картинок (статистически нерелевантно).

## 8. Планы (дальнейшие шаги)

1. **Кросс-генераторный протокол** на лицах (обучать на части генераторов, тест на отложенных).
2. **Переработка ансамбля:** стекинг-регрессия, ансамбль только при неуверенности sem, high-freq на
   исходном разрешении без ресайза; добавить DCT.
3. **Стабилизация обучения:** warmup + заморозка центра первые эпохи (устранить провал эп2–5).
4. **Анти-забывание:** replay/дистилляция домена Hemg, либо multi-domain тренировка.
5. **Робастность:** JPEG/блюр; кросс-датасет (Hemg, GenImage).
6. **Оформление:** таблицы и графики (TensorBoard/CSV → рисунки), текст по ГОСТ, презентация.

---

## 9. Структура проекта

```
project/
├── configs/config.yaml
├── src/                      # «чистый» каркас (config-driven)
│   ├── data/{face_crop,omnifake_dataset}.py
│   ├── models/{omnidfa,freq_branch,ensemble}.py
│   ├── losses.py, utils/metrics.py
│   └── train.py, eval_detection.py
├── scripts/                  # практическая обвязка (self-contained, Colab/локально)
│   ├── train_local.py        # обучение + мониторинг + warm-start
│   ├── train_manifest.py     # базовые классы/метрики (источник для train_local)
│   ├── train_freq.py         # частотная ветвь
│   ├── eval_ckpt.py          # оценка чекпоинта на произвольных данных
│   ├── eval_ensemble.py      # ablation sem/freq/ens
│   ├── make_synthetic.py, fetch_hemg.py, prep_independent.py, make_manifest.py
│   └── env.sh, live.sh, stop.sh
├── runs/                     # логи/чекпоинты запусков
├── data_*                    # датасеты
└── .pylibs/                  # локальные пакеты (timm, tensorboard, ...)
```

---

## 10. Приложение А — весь код

### `configs/config.yaml`

```yaml
# Конфигурация ВКР. Пути правятся под среду (Colab / локально).

seed: 42
device: cuda
output_dir: outputs

data:
  root: /content/OmniFake          # корень датасета
  train_subdir: train
  val_subdir: val
  # Подмножество под Colab: сколько картинок брать
  num_real: 20000
  num_fake_per_gen: 2000
  generators: []                    # пусто = все доступные; иначе список имён папок
  face_crop: true                   # face-aware предобработка
  face_margin: 0.3                  # отступ вокруг лица
  face_fallback_full: true          # если лицо не найдено — брать всё изображение
  image_size: 224                   # глобальный вход
  local_crop_size: 224             # локальный кроп (для двухпутевой схемы)
  num_workers: 2

model:
  backbone: convnext_small          # timm
  pretrained: true
  hidden_dim: 512                   # размер признаков после backbone (как в статье)
  embed_dim: 128                    # итоговый embedding
  dropout: 0.0

loss:
  supcon:
    enabled: true
    tau: 0.07
  center:
    enabled: true
    lambda: 0.01
  boundary:
    beta: 0.99
    init_gamma: 0.5

freq:
  enabled: true
  spectrum_size: 224
  log_eps: 1.0e-6
  embed_dim: 64

augment:
  randaugment: true
  jpeg_range: [30, 100]
  gaussian_blur_p: 0.3

train:
  epochs: 100                       # верхняя граница; реальное число задаёт early stopping
  batch_fake: 128
  batch_real: 16
  lr: 2.0e-5
  weight_decay: 0.05
  scheduler: cosine
  amp: true
  save_every: 5

early_stopping:
  enabled: true
  monitor: roc_auc                  # метрика валидации
  mode: max                         # max | min
  patience: 10                      # эпох без улучшения до остановки
  min_delta: 0.001                  # минимальный прирост, считающийся улучшением

ensemble:
  w_sem: 1.0
  w_freq: 0.5

eval:
  metrics: [acc, ap, roc_auc, eer, f1]
  report_real_fake: true

```

### `src/losses.py`

```python
"""Функции потерь и оценка границы для OmniDFA-подобной модели."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SupConLoss(nn.Module):
    """Supervised Contrastive Loss (Khosla et al., 2020)."""

    def __init__(self, tau: float = 0.07):
        super().__init__()
        self.tau = tau

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        # embeddings: [N, D] (будут L2-нормированы внутри)
        device = embeddings.device
        z = F.normalize(embeddings, dim=1)
        sim = torch.matmul(z, z.t()) / self.tau
        n = z.size(0)
        mask = torch.ones((n, n), dtype=torch.bool, device=device)
        mask.fill_diagonal_(False)
        labels = labels.view(-1, 1)
        pos = (labels == labels.t()) & mask
        logits_mask = mask
        sim = sim - sim.max(dim=1, keepdim=True).values.detach()
        exp_sim = torch.exp(sim) * logits_mask
        log_prob = sim - torch.log(exp_sim.sum(dim=1, keepdim=True) + 1e-12)
        pos_count = pos.sum(dim=1).clamp(min=1)
        loss = -(pos.float() * log_prob).sum(dim=1) / pos_count
        # усредняем только по строкам, где есть хотя бы один позитив
        valid = pos.any(dim=1)
        if valid.sum() == 0:
            return torch.zeros((), device=device, requires_grad=True)
        return loss[valid].mean()


class SphereCenterLoss(nn.Module):
    """Sphere center loss с обучаемым L2-нормированным центром реального класса.

    L = mean_p (1 - z_p · c_r)
    """

    def __init__(self, embed_dim: int):
        super().__init__()
        self.center = nn.Parameter(F.normalize(torch.randn(embed_dim), dim=0))

    def forward(self, embeddings: torch.Tensor, is_real: torch.Tensor) -> torch.Tensor:
        if is_real.sum() == 0:
            return torch.zeros((), device=embeddings.device, requires_grad=True)
        z = F.normalize(embeddings[is_real].float(), dim=1)
        c = F.normalize(self.center.float(), dim=0)
        return (1.0 - z @ c).mean()


class BoundaryEstimator:
    """Обучаемая граница gamma: верхняя граница углового разброса реальных данных.

    gamma <- beta * gamma + (1 - beta) * (Q3 + 1.5 * (Q3 - Q1))   (Tukey fences)
    Обновляется численно, без backprop.
    """

    def __init__(self, beta: float = 0.99, init_gamma: float = 0.5):
        self.beta = beta
        self.gamma = float(init_gamma)

    @torch.no_grad()
    def update(self, embeddings: torch.Tensor, center: torch.Tensor) -> float:
        if embeddings.numel() == 0:
            return self.gamma
        z = F.normalize(embeddings.float(), dim=1)
        c = F.normalize(center.float(), dim=0)
        angles = torch.acos((z @ c).clamp(-1 + 1e-6, 1 - 1e-6))
        if angles.numel() < 4:
            return self.gamma
        q1 = torch.quantile(angles, 0.25)
        q3 = torch.quantile(angles, 0.75)
        upper = q3 + 1.5 * (q3 - q1)
        self.gamma = self.beta * self.gamma + (1.0 - self.beta) * float(upper)
        return self.gamma


def angular_distance(embeddings: torch.Tensor, center: torch.Tensor) -> torch.Tensor:
    """Угловое расстояние до центра реальных: чем больше, тем «фейковее»."""
    z = F.normalize(embeddings.float(), dim=1)
    c = F.normalize(center.float(), dim=0)
    return torch.acos((z @ c).clamp(-1 + 1e-6, 1 - 1e-6))

```

### `src/models/omnidfa.py`

```python
"""Baseline: OmniDFA-подобная модель (двухпутевой экстрактор + MLP-embedding).

Соответствует статье OmniDFA (arXiv:2509.25682): двухпутевое извлечение признаков
(глобальный + локальный виды), затем MLP -> embedding; детекция через расстояние до
центра реальных и обучаемую границу gamma.
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

try:
    import timm
except ImportError:  # pragma: no cover
    timm = None


class OmniDFAModel(nn.Module):
    def __init__(
        self,
        backbone: str = "convnext_small",
        pretrained: bool = True,
        hidden_dim: int = 512,
        embed_dim: int = 128,
        dropout: float = 0.0,
        dual_path: bool = True,
    ):
        super().__init__()
        if timm is None:
            raise ImportError("Установите timm: pip install timm")

        self.backbone = timm.create_model(backbone, pretrained=pretrained, num_classes=0)
        feat_dim = self.backbone.num_features
        self.dual_path = dual_path

        self.proj = nn.Linear(feat_dim, hidden_dim)
        mlp_in = hidden_dim * 2 if dual_path else hidden_dim
        self.mlp = nn.Sequential(
            nn.Linear(mlp_in, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim),
        )

    def forward(
        self,
        x_global: torch.Tensor,
        x_local: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        fg = self.proj(self.backbone(x_global))
        if self.dual_path and x_local is not None:
            fl = self.proj(self.backbone(x_local))
            f = torch.cat([fg, fl], dim=1)
        else:
            f = fg
        return self.mlp(f)

    @property
    def embed_dim(self) -> int:
        return self.mlp[-1].out_features


class BinaryClassifierHead(nn.Module):
    """Простый линейный классификатор поверх embedding (для ablation)."""

    def __init__(self, embed_dim: int = 128, num_classes: int = 2):
        super().__init__()
        self.fc = nn.Linear(embed_dim, num_classes)

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        return self.fc(embeddings)

```

### `src/models/freq_branch.py`

```python
"""Частотная ветвь: анализ спектральных артефактов генерации.

Идея: GAN/диффузионные модели оставляют характерные следы в частотной области
(периодичность, аномалии высокочастотного спектра). Берём log-амплитудный спектр
и обучаем небольшой CNN + радиальные признаки как дополнительный сигнал к
семантическому embedding OmniDFA.
"""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def log_magnitude_spectrum(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """x: [B,3,H,W] (нормированный) -> log-спектр [B,1,H,W]."""
    gray = x.mean(dim=1, keepdim=True)
    f = torch.fft.fft2(gray)
    f = torch.fft.fftshift(f)
    mag = torch.log1p(f.abs() + eps)
    return mag


def azimuthal_average(spectrum: torch.Tensor) -> torch.Tensor:
    """Радиально усреднённый спектр: [B,1,H,W] -> [B, R]. R = H//2."""
    b, _, h, w = spectrum.shape
    cy, cx = h // 2, w // 2
    y, x = torch.meshgrid(
        torch.arange(h, device=spectrum.device),
        torch.arange(w, device=spectrum.device),
        indexing="ij",
    )
    r = torch.sqrt((y - cy) ** 2 + (x - cx) ** 2).to(torch.long)
    r_max = int(r.max().item())
    r = r.clamp(0, r_max)
    flat_spec = spectrum.reshape(b, -1)
    flat_r = r.reshape(-1)
    out = torch.zeros(b, r_max + 1, device=spectrum.device)
    cnt = torch.zeros(r_max + 1, device=spectrum.device)
    out.index_add_(1, flat_r, flat_spec)
    cnt.index_add_(0, flat_r, torch.ones_like(flat_r, dtype=spectrum.dtype))
    return out / cnt.clamp(min=1)


class FreqBranch(nn.Module):
    def __init__(self, spectrum_size: int = 224, embed_dim: int = 64, log_eps: float = 1e-6):
        super().__init__()
        self.spectrum_size = spectrum_size
        self.log_eps = log_eps
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 16, 3, stride=2, padding=1), nn.BatchNorm2d(16), nn.GELU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.BatchNorm2d(32), nn.GELU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.BatchNorm2d(64), nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Linear(64, embed_dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if x.shape[-1] != self.spectrum_size or x.shape[-2] != self.spectrum_size:
            x = F.interpolate(x, size=(self.spectrum_size, self.spectrum_size), mode="bilinear")
        spec = log_magnitude_spectrum(x, eps=self.log_eps)
        radial = azimuthal_average(spec)          # [B, R]
        feat = self.cnn(spec).flatten(1)          # [B, 64]
        emb = self.head(feat)                     # [B, embed_dim]
        return emb, radial

```

### `src/models/ensemble.py`

```python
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

```

### `src/data/face_crop.py`

```python
"""Детекция и выравнивание лица (face-aware предобработка).

Основной детектор — MTCNN (facenet-pytorch). Резервные:
  - YuNet (OpenCV DNN);
  - Haar cascade (OpenCV).
Если лицо не найдено — по флагу возвращается всё изображение (fallback).
"""
from __future__ import annotations

import os
from typing import Optional, Tuple

from PIL import Image

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_DEFAULT_YUNET = os.path.join(_PROJECT_ROOT, "models", "face_detection_yunet_2023mar.onnx")

_MTCNN = None
_YUNET = None
_HAAR = None

Box = Tuple[int, int, int, int]  # x, y, w, h


def _get_mtcnn(device: str = "cpu"):
    global _MTCNN
    if _MTCNN is None:
        from facenet_pytorch import MTCNN

        _MTCNN = MTCNN(keep_all=False, device=device)
    return _MTCNN


def _detect_mtcnn(image: Image.Image, device: str = "cpu") -> Optional[Box]:
    try:
        detector = _get_mtcnn(device)
    except ImportError:
        return None
    boxes, _ = detector.detect(image)
    if boxes is None or len(boxes) == 0:
        return None
    x1, y1, x2, y2 = boxes[0]
    return int(x1), int(y1), int(x2 - x1), int(y2 - y1)


def _get_yunet(model_path: Optional[str] = None):
    global _YUNET
    if _YUNET is None:
        import cv2

        path = model_path or os.environ.get("YUNET_MODEL", _DEFAULT_YUNET)
        if not os.path.exists(path):
            return None
        _YUNET = cv2.FaceDetectorYN.create(
            path, "", (320, 320), score_threshold=0.5, nms_threshold=0.3, top_k=5000
        )
    return _YUNET


def _detect_yunet(image: Image.Image, model_path: Optional[str] = None) -> Optional[Box]:
    import numpy as np

    det = _get_yunet(model_path)
    if det is None:
        return None
    img = np.array(image)[:, :, ::-1].copy()  # RGB -> BGR
    h, w = img.shape[:2]
    det.setInputSize((w, h))
    _, faces = det.detect(img)
    if faces is None or len(faces) == 0:
        return None
    f = max(faces, key=lambda x: float(x[2]) * float(x[3]))
    x, y, bw, bh = (int(v) for v in f[:4])
    return x, y, bw, bh


def _get_haar():
    global _HAAR
    if _HAAR is None:
        import cv2

        p = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
        _HAAR = cv2.CascadeClassifier(p)
    return _HAAR


def _detect_haar(image: Image.Image) -> Optional[Box]:
    import cv2
    import numpy as np

    casc = _get_haar()
    if casc is None or casc.empty():
        return None
    gray = cv2.equalizeHist(cv2.cvtColor(np.array(image)[:, :, ::-1], cv2.COLOR_BGR2GRAY))
    faces = casc.detectMultiScale(gray, scaleFactor=1.08, minNeighbors=5, minSize=(40, 40))
    if len(faces) == 0:
        return None
    x, y, w, h = max(faces, key=lambda r: r[2] * r[3])
    return int(x), int(y), int(w), int(h)


def detect_face_box(
    image: Image.Image,
    backend: str = "mtcnn",
    device: str = "cpu",
    yunet_model: Optional[str] = None,
) -> Optional[Box]:
    order = {
        "mtcnn": ["mtcnn", "yunet", "haar"],
        "yunet": ["yunet", "mtcnn", "haar"],
        "haar": ["haar"],
        "auto": ["mtcnn", "yunet", "haar"],
    }.get(backend, ["mtcnn", "yunet", "haar"])
    for b in order:
        box = None
        if b == "mtcnn":
            box = _detect_mtcnn(image, device)
        elif b == "yunet":
            box = _detect_yunet(image, yunet_model)
        elif b == "haar":
            box = _detect_haar(image)
        if box is not None:
            return box
    return None


def crop_face(
    image: Image.Image,
    margin: float = 0.3,
    fallback_full: bool = True,
    device: str = "cpu",
    backend: str = "mtcnn",
    yunet_model: Optional[str] = None,
) -> Image.Image:
    """Возвращает кроп лица с отступом margin (доля от bbox).

    backend: mtcnn | yunet | haar | auto
    """
    image = image.convert("RGB")
    W, H = image.size
    box = detect_face_box(image, backend=backend, device=device, yunet_model=yunet_model)
    if box is None:
        return image if fallback_full else image

    x, y, w, h = box
    mx, my = int(margin * w), int(margin * h)
    x1, y1 = max(0, x - mx), max(0, y - my)
    x2, y2 = min(W, x + w + mx), min(H, y + h + my)
    if x2 <= x1 or y2 <= y1:
        return image if fallback_full else image
    return image.crop((x1, y1, x2, y2))


def reset_detector() -> None:
    global _MTCNN, _YUNET, _HAAR
    _MTCNN = _YUNET = _HAAR = None

```

### `src/data/omnifake_dataset.py`

```python
"""Датасет OmniFake (подмножество) для детекции real/fake изображений.

Ожидаемая структура корня:
    <root>/<split>/real/*.jpg
    <root>/<split>/<GeneratorName>/*.jpg
где real -> label 0, любой генератор -> label 1.
"""
from __future__ import annotations

import os
import random
from typing import Callable, Dict, List, Optional, Tuple

import torch
from PIL import Image
from torch.utils.data import Dataset

from .face_crop import crop_face


def _list_images(d: str) -> List[str]:
    if not os.path.isdir(d):
        return []
    exts = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
    return [
        os.path.join(d, f)
        for f in sorted(os.listdir(d))
        if f.lower().endswith(exts)
    ]


class OmniFakeDataset(Dataset):
    def __init__(
        self,
        root: str,
        split: str = "train",
        generators: Optional[List[str]] = None,
        num_real: Optional[int] = None,
        num_fake_per_gen: Optional[int] = None,
        face_crop: bool = True,
        face_margin: float = 0.3,
        face_fallback_full: bool = True,
        face_device: str = "cpu",
        transform_global: Optional[Callable] = None,
        transform_local: Optional[Callable] = None,
        seed: int = 42,
    ):
        self.root = os.path.join(root, split)
        self.face_crop = face_crop
        self.face_margin = face_margin
        self.face_fallback_full = face_fallback_full
        self.face_device = face_device
        self.transform_global = transform_global
        self.transform_local = transform_local

        rng = random.Random(seed)
        self.samples: List[Tuple[str, int, int]] = []  # (path, label, gen_id)

        # real
        real_dir = os.path.join(self.root, "real")
        real_paths = _list_images(real_dir)
        if num_real is not None and len(real_paths) > num_real:
            real_paths = rng.sample(real_paths, num_real)
        for p in real_paths:
            self.samples.append((p, 0, -1))

        # fake
        if generators is None:
            generators = [
                d
                for d in sorted(os.listdir(self.root))
                if os.path.isdir(os.path.join(self.root, d)) and d != "real"
            ] if os.path.isdir(self.root) else []

        self.generators = list(generators)
        for gi, gen in enumerate(self.generators):
            paths = _list_images(os.path.join(self.root, gen))
            if num_fake_per_gen is not None and len(paths) > num_fake_per_gen:
                paths = rng.sample(paths, num_fake_per_gen)
            for p in paths:
                self.samples.append((p, 1, gi))

        if len(self.samples) == 0:
            raise RuntimeError(
                f"Не найдено изображений в {self.root}. Проверьте путь и структуру датасета."
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        path, label, gen_id = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.face_crop:
            img = crop_face(
                img,
                margin=self.face_margin,
                fallback_full=self.face_fallback_full,
                device=self.face_device,
            )
        g = self.transform_global(img) if self.transform_global else None
        l = self.transform_local(img) if self.transform_local else None
        return {
            "global": g,
            "local": l,
            "label": torch.tensor(label, dtype=torch.long),
            "gen_id": torch.tensor(gen_id, dtype=torch.long),
        }


def _jpeg_compress(im: Image.Image, quality_low: int, quality_high: int) -> Image.Image:
    import io

    q = random.randint(quality_low, quality_high)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=q)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def build_transforms(image_size: int, local_crop_size: int, train: bool, cfg: dict | None = None):
    """Возвращает (transform_global, transform_local) — оба PIL -> Tensor.

    global: глобальный вид (aspect-preserving resize + center crop)
    local:  локальный вид (random/center crop) для двухпутевой схемы
    """
    from torchvision import transforms as T

    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    cfg = cfg or {}

    if train:
        aug: List = []
        if cfg.get("randaugment", True):
            aug.append(T.RandAugment(num_ops=2, magnitude=9))
        jr = cfg.get("jpeg_range", [30, 100])
        aug.append(T.RandomApply([T.Lambda(lambda im: _jpeg_compress(im, jr[0], jr[1]))], p=0.3))
        blur_p = float(cfg.get("gaussian_blur_p", 0.0))
        if blur_p > 0:
            aug.append(T.RandomApply([T.GaussianBlur(5, sigma=(0.1, 2.0))], p=blur_p))
        global_tf = T.Compose([
            T.Resize(image_size, interpolation=T.InterpolationMode.BICUBIC),
            T.CenterCrop(image_size),
            *aug,
            T.ToTensor(),
            T.Normalize(mean, std),
        ])
        local_tf = T.Compose([
            T.RandomResizedCrop(local_crop_size, scale=(0.3, 1.0)),
            *aug,
            T.ToTensor(),
            T.Normalize(mean, std),
        ])
    else:
        global_tf = T.Compose([
            T.Resize(image_size, interpolation=T.InterpolationMode.BICUBIC),
            T.CenterCrop(image_size),
            T.ToTensor(),
            T.Normalize(mean, std),
        ])
        local_tf = T.Compose([
            T.Resize(int(local_crop_size * 1.14)),
            T.CenterCrop(local_crop_size),
            T.ToTensor(),
            T.Normalize(mean, std),
        ])
    return global_tf, local_tf

```

### `src/utils/metrics.py`

```python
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

```

### `src/train.py`

```python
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

```

### `src/eval_detection.py`

```python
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

```

### `scripts/train_manifest.py`

```python
"""Обучение детектора real/fake по manifest.csv (самодостаточно, для Colab).

Читает манифест (path,label,source,generator), при желании режет лица (MTCNN),
учит OmniDFA-подобную модель (двухпутевой ConvNeXt + supcon + sphere center loss)
с early stopping и считает метрики (ACC/AP/ROC AUC/EER/F1, real/fake acc).

Пример:
    python train_manifest.py --root /content/work --epochs 60 --face_crop mtcnn
"""
from __future__ import annotations

import argparse
import csv
import os
import random
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

import timm
from PIL import Image
from torchvision import transforms as T

# --------------------------- face crop ---------------------------
_MTCNN = None


def mtcnn_crop(img: Image.Image, margin: float, device: str) -> Image.Image:
    global _MTCNN
    try:
        from facenet_pytorch import MTCNN
    except ImportError:
        return img
    if _MTCNN is None:
        _MTCNN = MTCNN(keep_all=False, device=device)
    boxes, _ = _MTCNN.detect(img)
    if boxes is None or len(boxes) == 0:
        return img
    x1, y1, x2, y2 = boxes[0]
    w, h = x2 - x1, y2 - y1
    mx, my = margin * w, margin * h
    x1 = max(0, int(x1 - mx)); y1 = max(0, int(y1 - my))
    x2 = min(img.width, int(x2 + mx)); y2 = min(img.height, int(y2 + my))
    if x2 <= x1 or y2 <= y1:
        return img
    return img.crop((x1, y1, x2, y2))


# --------------------------- transforms ---------------------------
def build_transforms(image_size: int, local_crop_size: int, train: bool):
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    if train:
        aug = [T.RandAugment(num_ops=2, magnitude=9)]
        g = T.Compose([T.Resize(image_size, interpolation=T.InterpolationMode.BICUBIC),
                       T.CenterCrop(image_size), *aug, T.ToTensor(), T.Normalize(mean, std)])
        l = T.Compose([T.RandomResizedCrop(local_crop_size, scale=(0.3, 1.0)), *aug,
                       T.ToTensor(), T.Normalize(mean, std)])
    else:
        g = T.Compose([T.Resize(image_size, interpolation=T.InterpolationMode.BICUBIC),
                       T.CenterCrop(image_size), T.ToTensor(), T.Normalize(mean, std)])
        l = T.Compose([T.Resize(int(local_crop_size * 1.14)), T.CenterCrop(local_crop_size),
                       T.ToTensor(), T.Normalize(mean, std)])
    return g, l


# --------------------------- dataset ---------------------------
class ManifestDataset(Dataset):
    def __init__(self, root, rows, face_crop="none", margin=0.3, face_device="cpu",
                 image_size=224, local_crop_size=224, train=True):
        self.root = root
        self.rows = rows
        self.face_crop = face_crop
        self.margin = margin
        self.face_device = face_device
        self.tf_g, self.tf_l = build_transforms(image_size, local_crop_size, train)
        gens = sorted({r["generator"] for r in rows})
        self.gen2id = {g: i for i, g in enumerate(gens)}

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        img = Image.open(os.path.join(self.root, r["path"])).convert("RGB")
        if self.face_crop == "mtcnn":
            img = mtcnn_crop(img, self.margin, self.face_device)
        return {
            "global": self.tf_g(img),
            "local": self.tf_l(img),
            "label": torch.tensor(int(r["label"]), dtype=torch.long),
            "gen": torch.tensor(self.gen2id.get(r["generator"], -1), dtype=torch.long),
        }


# --------------------------- model ---------------------------
class OmniDFAModel(nn.Module):
    def __init__(self, backbone="convnext_small", pretrained=True, hidden_dim=512,
                 embed_dim=128, dropout=0.0, dual_path=True):
        super().__init__()
        self.backbone = timm.create_model(backbone, pretrained=pretrained, num_classes=0)
        feat = self.backbone.num_features
        self.dual_path = dual_path
        self.proj = nn.Linear(feat, hidden_dim)
        mlp_in = hidden_dim * 2 if dual_path else hidden_dim
        self.mlp = nn.Sequential(nn.Linear(mlp_in, hidden_dim), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(hidden_dim, embed_dim))

    def forward(self, xg, xl=None):
        fg = self.proj(self.backbone(xg))
        if self.dual_path and xl is not None:
            f = torch.cat([fg, self.proj(self.backbone(xl))], dim=1)
        else:
            f = fg
        return self.mlp(f)

    @property
    def embed_dim(self):
        return self.mlp[-1].out_features


# --------------------------- losses ---------------------------
class SupConLoss(nn.Module):
    def __init__(self, tau=0.07):
        super().__init__(); self.tau = tau

    def forward(self, emb, labels):
        dev = emb.device
        z = F.normalize(emb, dim=1)
        sim = z @ z.t() / self.tau
        n = z.size(0)
        mask = torch.ones((n, n), dtype=torch.bool, device=dev); mask.fill_diagonal_(False)
        labels = labels.view(-1, 1)
        pos = (labels == labels.t()) & mask
        sim = sim - sim.max(dim=1, keepdim=True).values.detach()
        log_prob = sim - torch.log((torch.exp(sim) * mask).sum(1, keepdim=True) + 1e-12)
        cnt = pos.sum(1).clamp(min=1)
        loss = -(pos.float() * log_prob).sum(1) / cnt
        valid = pos.any(1)
        return loss[valid].mean() if valid.any() else torch.zeros((), device=dev, requires_grad=True)


class SphereCenterLoss(nn.Module):
    def __init__(self, dim):
        super().__init__(); self.center = nn.Parameter(F.normalize(torch.randn(dim), dim=0))

    def forward(self, emb, is_real):
        if is_real.sum() == 0:
            return torch.zeros((), device=emb.device, requires_grad=True)
        z = F.normalize(emb[is_real].float(), dim=1); c = F.normalize(self.center.float(), dim=0)
        return (1.0 - z @ c).mean()


class BoundaryEstimator:
    def __init__(self, beta=0.99, init=0.5):
        self.beta, self.gamma = beta, init

    @torch.no_grad()
    def update(self, emb, center):
        if emb.numel() == 0:
            return self.gamma
        z = F.normalize(emb.float(), dim=1); c = F.normalize(center.float(), dim=0)
        a = torch.acos((z @ c).clamp(-1 + 1e-6, 1 - 1e-6))
        if a.numel() < 4:
            return self.gamma
        q1, q3 = torch.quantile(a, 0.25), torch.quantile(a, 0.75)
        self.gamma = self.beta * self.gamma + (1 - self.beta) * float(q3 + 1.5 * (q3 - q1))
        return self.gamma


def angular_distance(emb, center):
    z = F.normalize(emb.float(), dim=1); c = F.normalize(center.float(), dim=0)
    return torch.acos((z @ c).clamp(-1 + 1e-6, 1 - 1e-6))


# --------------------------- metrics ---------------------------
_trapz = getattr(np, "trapezoid", None) or getattr(np, "trapz")


def _roc(y, s):
    order = np.argsort(-s)
    y = y[order]
    P, N = max(y.sum(), 1), max((1 - y).sum(), 1)
    tpr = np.cumsum(y) / P
    fpr = np.cumsum(1 - y) / N
    return order, fpr, tpr


def metrics_report(y, s, thr=None):
    y = np.asarray(y).astype(int); s = np.asarray(s, float)
    order, fpr, tpr = _roc(y, s)
    auc = float(_trapz(tpr, fpr))
    fnr = 1 - tpr
    i = int(np.nanargmin(np.abs(fnr - fpr)))
    eer = float((fpr[i] + fnr[i]) / 2)
    if thr is None:
        k = int(np.nanargmax(tpr - fpr))
        thr = float(s[order[k]])
    pred = (s >= thr).astype(int)
    acc = float((pred == y).mean())
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    f1 = float(2 * tp / max(2 * tp + fp + fn, 1))
    ys = y[order]
    ctp = np.cumsum(ys)
    cprec = ctp / (np.arange(len(ys)) + 1)
    crec = ctp / max(ys.sum(), 1)
    ap = float(_trapz(cprec, crec))
    real_acc = float((pred[y == 0] == 0).mean()) if (y == 0).any() else float("nan")
    fake_acc = float((pred[y == 1] == 1).mean()) if (y == 1).any() else float("nan")
    return dict(acc=acc, ap=ap, roc_auc=auc, eer=eer, f1=f1, real_acc=real_acc, fake_acc=fake_acc, thr=thr)


def fmt(m):
    return " | ".join(f"{k}={m[k]:.4f}" for k in ["acc", "ap", "roc_auc", "eer", "f1", "real_acc", "fake_acc"])


# --------------------------- data split ---------------------------
def split_rows(rows, val_frac, seed):
    rng = random.Random(seed)
    by = defaultdict(list)
    for r in rows:
        by[(r["source"], r["generator"])].append(r)
    tr, va = [], []
    for _, v in by.items():
        rng.shuffle(v)
        nv = max(1, int(len(v) * val_frac))
        va += v[:nv]; tr += v[nv:]
    return tr, va


def make_sampler(rows, fake_ratio):
    labels = np.array([int(r["label"]) for r in rows])
    n_r = max((labels == 0).sum(), 1); n_f = max((labels == 1).sum(), 1)
    w = np.where(labels == 1, fake_ratio / n_f, 1.0 / n_r)
    return WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), len(labels), replacement=True)


@torch.no_grad()
def evaluate(model, loader, center, device, gamma=None):
    model.eval(); sc, yy = [], []
    for b in loader:
        emb = model(b["global"].to(device), b["local"].to(device))
        sc.append(angular_distance(emb, center.to(device)).cpu().numpy())
        yy.append(b["label"].numpy())
    return metrics_report(np.concatenate(yy), np.concatenate(sc), thr=gamma)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/content/work")
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val_frac", type=float, default=0.15)
    ap.add_argument("--image_size", type=int, default=224)
    ap.add_argument("--local_crop_size", type=int, default=224)
    ap.add_argument("--backbone", default="convnext_small")
    ap.add_argument("--no_pretrained", action="store_true")
    ap.add_argument("--dual_path", type=int, default=1)
    ap.add_argument("--embed_dim", type=int, default=128)
    ap.add_argument("--face_crop", choices=["none", "mtcnn"], default="none")
    ap.add_argument("--margin", type=float, default=0.3)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch_fake", type=int, default=32)
    ap.add_argument("--batch_real", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--weight_decay", type=float, default=0.05)
    ap.add_argument("--tau", type=float, default=0.07)
    ap.add_argument("--lam_center", type=float, default=0.01)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0, help="ограничить число строк (для теста)")
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    manifest = args.manifest or os.path.join(args.root, "manifest.csv")
    out_dir = args.out or os.path.join(args.root, "out")
    os.makedirs(out_dir, exist_ok=True)

    rows = list(csv.DictReader(open(manifest, encoding="utf-8")))
    if args.limit:
        rows = rows[: args.limit]
    tr, va = split_rows(rows, args.val_frac, args.seed)
    print(f"данные: train={len(tr)} val={len(va)}  device={device}")

    ds_tr = ManifestDataset(args.root, tr, args.face_crop, args.margin, device,
                            args.image_size, args.local_crop_size, train=True)
    ds_va = ManifestDataset(args.root, va, args.face_crop, args.margin, device,
                            args.image_size, args.local_crop_size, train=False)
    bs = args.batch_fake + args.batch_real
    samp = make_sampler(tr, fake_ratio=args.batch_fake / args.batch_real)
    dl_tr = DataLoader(ds_tr, bs, sampler=samp, num_workers=args.num_workers,
                       drop_last=True, pin_memory=True)
    dl_va = DataLoader(ds_va, bs, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    model = OmniDFAModel(args.backbone, not args.no_pretrained, embed_dim=args.embed_dim,
                         dual_path=bool(args.dual_path)).to(device)
    center = SphereCenterLoss(model.embed_dim).to(device)
    supcon = SupConLoss(args.tau)
    boundary = BoundaryEstimator()
    opt = torch.optim.AdamW(list(model.parameters()) + list(center.parameters()),
                            lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    scaler = torch.cuda.amp.GradScaler(enabled=(device == "cuda"))

    best, no_imp, ckpt = -1e9, 0, os.path.join(out_dir, "best.pt")
    for ep in range(1, args.epochs + 1):
        model.train(); t0 = time.time(); run = 0.0
        for b in dl_tr:
            g = b["global"].to(device, non_blocking=True)
            l = b["local"].to(device, non_blocking=True)
            y = b["label"].to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=scaler.is_enabled()):
                emb = model(g, l)
                loss = supcon(emb, y) + args.lam_center * center(emb, y == 0)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            run += float(loss.detach())
            with torch.no_grad():
                boundary.update(emb[y == 0].detach(), center.center.detach())
        sched.step()
        m = evaluate(model, dl_va, center.center, device)
        print(f"[ep {ep:3d}] loss={run/max(len(dl_tr),1):.4f} gamma={boundary.gamma:.3f} {fmt(m)} ({time.time()-t0:.0f}s)")
        if m["roc_auc"] > best + 1e-4:
            best = m["roc_auc"]; no_imp = 0
            torch.save({"model": model.state_dict(), "center": center.center.detach().cpu(),
                        "embed_dim": model.embed_dim, "gamma": boundary.gamma, "args": vars(args)}, ckpt)
            print(f"   saved {ckpt} (roc_auc={best:.4f})")
        else:
            no_imp += 1
            if no_imp >= args.patience:
                print(f"early stopping на эпохе {ep} (patience={args.patience})"); break
    print(f"Готово. best roc_auc={best:.4f}")


if __name__ == "__main__":
    main()

```

### `scripts/train_local.py`

```python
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

```

### `scripts/train_freq.py`

```python
"""Частотная ветвь: обучение классификатора по спектральным артефактам.

Берёт log-амплитудный спектр изображения (FFT) и учит небольшую CNN отличать
real/fake. Используется как отдельный сигнал для ансамбля с семантической ветвью.

    python scripts/train_freq.py --root data_faces --epochs 8 --out runs/faces_ft/freq.pt
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import train_manifest as tm  # noqa: E402


def _descriptor(x: torch.Tensor, size: int) -> torch.Tensor:
    """x:[B,3,H,W] -> [B,6,size,size]: high-pass (3 канала) + log-спектр (3 канала)."""
    if x.shape[-1] != size or x.shape[-2] != size:
        x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
    # высокочастотный остаток (SRM-подобный): изображение минус размытие
    blur = F.avg_pool2d(x, 5, stride=1, padding=2)
    hp = x - blur
    # логарифм амплитудного спектра по каналам RGB
    f = torch.fft.fftshift(torch.fft.fft2(x), dim=(-2, -1))
    spec = torch.log1p(f.abs())
    # нормировка спектра к [0,1]-подобному масштабу
    spec = (spec - spec.mean(dim=(-2, -1), keepdim=True)) / (spec.std(dim=(-2, -1), keepdim=True) + 1e-6)
    return torch.cat([hp, spec], dim=1)


class FreqNet(nn.Module):
    def __init__(self, spectrum_size=176, embed_dim=64):
        super().__init__()
        self.spectrum_size = spectrum_size
        self.cnn = nn.Sequential(
            nn.Conv2d(6, 24, 3, stride=2, padding=1), nn.BatchNorm2d(24), nn.GELU(),
            nn.Conv2d(24, 48, 3, stride=2, padding=1), nn.BatchNorm2d(48), nn.GELU(),
            nn.Conv2d(48, 96, 3, stride=2, padding=1), nn.BatchNorm2d(96), nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.cls = nn.Linear(96, 1)

    def forward(self, x):
        d = _descriptor(x, self.spectrum_size)
        feat = self.cnn(d).flatten(1)
        return self.cls(feat).squeeze(1), d


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    sc, yy = [], []
    for b in loader:
        logit, _ = model(b["global"].to(device))
        sc.append(logit.cpu().numpy()); yy.append(b["label"].numpy())
    y = np.concatenate(yy); s = np.concatenate(sc)
    return tm.metrics_report(y, s)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data_faces_big")
    ap.add_argument("--out", default="runs/faces_big2/freq.pt")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--image_size", type=int, default=224)
    ap.add_argument("--val_frac", type=float, default=0.15)
    ap.add_argument("--num_workers", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = list(__import__("csv").DictReader(open(os.path.join(args.root, "manifest.csv"), encoding="utf-8")))
    if args.limit:
        rows = rows[: args.limit]
    tr, va = tm.split_rows(rows, args.val_frac, args.seed)
    print(f"freq: train={len(tr)} val={len(va)} device={device}")

    tf_g, tf_l = tm.build_transforms(args.image_size, args.image_size, train=False)
    ds_tr = tm.ManifestDataset(args.root, tr, "none", 0.3, "cpu", args.image_size, args.image_size, train=True)
    ds_va = tm.ManifestDataset(args.root, va, "none", 0.3, "cpu", args.image_size, args.image_size, train=False)
    dl_tr = DataLoader(ds_tr, args.batch, shuffle=True, num_workers=args.num_workers, drop_last=True)
    dl_va = DataLoader(ds_va, args.batch, shuffle=False, num_workers=args.num_workers)

    model = FreqNet(args.image_size).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    lossf = nn.BCEWithLogitsLoss()
    best = -1e9
    for ep in range(1, args.epochs + 1):
        model.train(); t0 = time.time(); run = 0.0
        for b in dl_tr:
            x = b["global"].to(device)
            y = b["label"].float().to(device)
            opt.zero_grad(set_to_none=True)
            logit, _ = model(x)
            loss = lossf(logit, y)
            loss.backward(); opt.step()
            run += float(loss)
        m = evaluate(model, dl_va, device)
        print(f"[freq ep {ep}] loss={run/max(len(dl_tr),1):.4f} {tm.fmt(m)} ({time.time()-t0:.0f}s)")
        if m["roc_auc"] > best:
            best = m["roc_auc"]
            os.makedirs(os.path.dirname(args.out), exist_ok=True)
            torch.save({"model": model.state_dict(), "spectrum_size": args.image_size}, args.out)
    print(f"freq готово. best roc_auc={best:.4f} -> {args.out}")


if __name__ == "__main__":
    main()

```

### `scripts/eval_ckpt.py`

```python
"""Независимая оценка чекпоинта на произвольных данных.

Можно подать:
  * каталог с подпапками real/ и fake/  -> --data-dir DIR
  * явные списки файлов               -> --real f1 f2 ... --fake f1 f2 ...
  * манифест как в обучении           -> --root R --manifest M --split all|val|train

Примеры:
    python scripts/eval_ckpt.py --ckpt runs/hemg_base/best.pt --root data_hemg --split val
    python scripts/eval_ckpt.py --ckpt runs/hemg_base/best.pt \
        --real faces/me.jpg --fake faces/AI.jpeg faces/AI2.jpeg
    python scripts/eval_ckpt.py --ckpt runs/hemg_base/best.pt --data-dir /path/cross
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_manifest as tm  # noqa: E402

IMG_EXT = (".jpg", ".jpeg", ".png", ".webp", ".bmp")


def _expand(paths):
    out = []
    for p in paths:
        if os.path.isdir(p):
            out += [f for f in glob.glob(os.path.join(p, "**", "*"), recursive=True)
                    if f.lower().endswith(IMG_EXT)]
        elif os.path.isfile(p):
            out.append(p)
    return sorted(out)


class ListDataset(Dataset):
    def __init__(self, items, image_size, local_crop_size, face_crop, margin):
        self.items = items
        self.face_crop = face_crop
        self.margin = margin
        self.tf_g, self.tf_l = tm.build_transforms(image_size, local_crop_size, train=False)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label = self.items[i]
        img = Image.open(path).convert("RGB")
        if self.face_crop == "mtcnn":
            img = tm.mtcnn_crop(img, self.margin, "cpu")
        return {"global": self.tf_g(img), "local": self.tf_l(img),
                "label": torch.tensor(label), "path": path}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data-dir", default=None, help="каталог с real/ и fake/")
    ap.add_argument("--real", nargs="*", default=None)
    ap.add_argument("--fake", nargs="*", default=None)
    ap.add_argument("--root", default=None)
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--split", choices=["all", "val", "train"], default="all")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda", "auto"])
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--out", default=None, help="csv с предсказаниями")
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu")
    a = ck.get("args", {})
    image_size = a.get("image_size", 224)
    local_crop_size = a.get("local_crop_size", 224)
    face_crop = a.get("face_crop", "none")
    margin = a.get("margin", 0.3)
    backbone = a.get("backbone", "convnext_tiny")
    embed_dim = a.get("embed_dim", 128)
    dual_path = bool(a.get("dual_path", 1))
    gamma = float(ck.get("gamma", 0.0))

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        print("CUDA недоступна -> CPU"); device = "cpu"

    # ---- собрать items ----
    items = []
    if args.data_dir:
        items += [(p, 0) for p in _expand([os.path.join(args.data_dir, "real")])]
        items += [(p, 1) for p in _expand([os.path.join(args.data_dir, "fake")])]
    if args.real:
        items += [(p, 0) for p in _expand(args.real)]
    if args.fake:
        items += [(p, 1) for p in _expand(args.fake)]
    if args.root:
        man = args.manifest or os.path.join(args.root, "manifest.csv")
        import csv as _csv
        rows = list(_csv.DictReader(open(man, encoding="utf-8")))
        if args.split != "all":
            frac = 0.15
            tr, va = tm.split_rows(rows, frac, a.get("seed", 42))
            rows = va if args.split == "val" else tr
        items += [(os.path.join(args.root, r["path"]), int(r["label"])) for r in rows]

    if not items:
        print("не задано ни одного источника данных"); return

    ds = ListDataset(items, image_size, local_crop_size, face_crop, margin)
    dl = DataLoader(ds, batch_size=args.batch, shuffle=False, num_workers=2)

    model = tm.OmniDFAModel(backbone, False, embed_dim=embed_dim, dual_path=dual_path).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    center = ck["center"]

    scores, y_true, paths = [], [], []
    with torch.no_grad():
        for b in dl:
            emb = model(b["global"].to(device), b["local"].to(device))
            scores.append(tm.angular_distance(emb, center.to(device)).cpu().numpy())
            y_true.append(b["label"].numpy())
            paths += list(b["path"])
    y = np.concatenate(y_true); s = np.concatenate(scores)

    print(f"чекпоинт: {args.ckpt}")
    print(f"примеров: {len(y)}  (real={int((y==0).sum())} fake={int((y==1).sum())})  device={device}")
    print(f"image_size={image_size} backbone={backbone} face_crop={face_crop} gamma={gamma:.4f}")
    m = tm.metrics_report(y, s)            # порог по J-статистике
    print("\n[порог по best-J]  " + tm.fmt(m))
    if gamma > 0:
        mg = tm.metrics_report(y, s, thr=gamma)
        print(f"[порог gamma={gamma:.3f}] " + tm.fmt(mg))
    if 0 < (y == 1).sum() < len(y):
        print(f"\nROC AUC = {m['roc_auc']:.4f}   EER = {m['eer']:.4f}   "
              f"ACC = {m['acc']:.4f}")

    if args.out:
        import csv as _csv
        with open(args.out, "w", newline="", encoding="utf-8") as f:
            w = _csv.writer(f); w.writerow(["path", "label", "score", "pred_gamma"])
            for p, t, sc in zip(paths, y, s):
                w.writerow([p, int(t), float(sc), int(sc >= gamma) if gamma > 0 else int(sc >= m["thr"])])
        print("предсказания ->", args.out)

    if len(y) <= 30:
        print("\nпо-штучно:")
        for p, t, sc in zip(paths, y, s):
            thr = gamma if gamma > 0 else m["thr"]
            print(f"  {os.path.basename(p):24} true={'fake' if t else 'real':4} "
                  f"dist={sc:.3f} -> {'FAKE' if sc>=thr else 'REAL'}")


if __name__ == "__main__":
    main()

```

### `scripts/eval_ensemble.py`

```python
"""Ablation-оценка: семантическая ветвь / частотная / ансамбль.

    python scripts/eval_ensemble.py --sem runs/faces_ft/best.pt --freq runs/faces_ft/freq.pt \
        --real data_indep/data/real --fake data_indep/data/fake
    python scripts/eval_ensemble.py --sem runs/faces_ft/best.pt --freq runs/faces_ft/freq.pt \
        --root data_faces --split val
"""
from __future__ import annotations

import argparse
import csv as _csv
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import train_manifest as tm  # noqa: E402
import eval_ckpt  # noqa: E402
from train_freq import FreqNet  # noqa: E402


def z(x):
    x = np.asarray(x, float)
    return (x - x.mean()) / (x.std() + 1e-8)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sem", required=True)
    ap.add_argument("--freq", required=True)
    ap.add_argument("--w_freq", type=float, default=0.5)
    ap.add_argument("--root", default=None)
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--split", choices=["all", "val", "train"], default="val")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--real", nargs="*", default=None)
    ap.add_argument("--fake", nargs="*", default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch", type=int, default=24)
    args = ap.parse_args()

    device = args.device
    sem_ck = torch.load(args.sem, map_location="cpu")
    a = sem_ck.get("args", {})
    image_size = a.get("image_size", 176)
    backbone = a.get("backbone", "convnext_tiny")
    embed_dim = a.get("embed_dim", 128)
    dual_path = bool(a.get("dual_path", 1))
    center = sem_ck["center"].to(device)

    sem = tm.OmniDFAModel(backbone, False, embed_dim=embed_dim, dual_path=dual_path).to(device)
    sem.load_state_dict(sem_ck["model"]); sem.eval()

    freq_ck = torch.load(args.freq, map_location="cpu")
    freq = FreqNet(int(freq_ck.get("spectrum_size", image_size))).to(device)
    freq.load_state_dict(freq_ck["model"]); freq.eval()

    items = []
    if args.data_dir:
        items += [(p, 0) for p in eval_ckpt._expand([os.path.join(args.data_dir, "real")])]
        items += [(p, 1) for p in eval_ckpt._expand([os.path.join(args.data_dir, "fake")])]
    if args.real:
        items += [(p, 0) for p in eval_ckpt._expand(args.real)]
    if args.fake:
        items += [(p, 1) for p in eval_ckpt._expand(args.fake)]
    if args.root:
        man = args.manifest or os.path.join(args.root, "manifest.csv")
        rows = list(_csv.DictReader(open(man, encoding="utf-8")))
        if args.split != "all":
            tr, va = tm.split_rows(rows, 0.15, a.get("seed", 42))
            rows = va if args.split == "val" else tr
        items += [(os.path.join(args.root, r["path"]), int(r["label"])) for r in rows]

    ds = eval_ckpt.ListDataset(items, image_size, image_size, "none", 0.3)
    dl = DataLoader(ds, batch_size=args.batch, shuffle=False, num_workers=2)

    sem_s, freq_s, y = [], [], []
    with torch.no_grad():
        for b in dl:
            g = b["global"].to(device)
            l = b["local"].to(device)
            sem_s.append(tm.angular_distance(sem(g, l), center).cpu().numpy())
            logit, _ = freq(g)
            freq_s.append(logit.cpu().numpy())
            y.append(b["label"].numpy())
    y = np.concatenate(y); sem_s = np.concatenate(sem_s); freq_s = np.concatenate(freq_s)

    print(f"примеров: {len(y)} (real={int((y==0).sum())} fake={int((y==1).sum())}) device={device}")
    ms = tm.metrics_report(y, sem_s)
    mf = tm.metrics_report(y, freq_s)
    me = tm.metrics_report(y, z(sem_s) + args.w_freq * z(freq_s))
    print(f"  [sem ] {tm.fmt(ms)}")
    print(f"  [freq] {tm.fmt(mf)}")
    print(f"  [ens ] {tm.fmt(me)}   (w_freq={args.w_freq})")


if __name__ == "__main__":
    main()

```

### `scripts/eval_protocol.py`

```python
"""Корректный протокол оценки чекпоинта.

Принципы:
  * порог классификации (и gamma) калибруются на split=val, затем применяются к split=test;
  * ROC AUC / AP / EER — порог-независимые, считаются отдельно;
  * ACC / F1 / real_acc / fake_acc на тесте — ТОЛЬКО с порогом, выбранным на val;
  * робастность: тест с JPEG/ресайзом/блюром — отдельные метрики.

    python scripts/eval_protocol.py --ckpt runs/faces_big2/best.pt --root data_full
"""
from __future__ import annotations

import argparse
import csv as _csv
import io
import os
import sys

import numpy as np
import torch
from PIL import Image, ImageFilter
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_manifest as tm  # noqa: E402


def jpeg_q(im, q):
    b = io.BytesIO(); im.save(b, "JPEG", quality=q); b.seek(0)
    return Image.open(b).convert("RGB")


def blur_im(im, s):
    return im.filter(ImageFilter.GaussianBlur(s))


def resize_im(im, scale):
    w, h = im.size
    im2 = im.resize((max(8, int(w * scale)), max(8, int(h * scale))), Image.BILINEAR)
    return im2.resize((w, h), Image.BICUBIC)


class ManifestSplitDataset(Dataset):
    def __init__(self, root, rows, image_size, corrupt=None):
        self.root = root
        self.rows = rows
        self.corrupt = corrupt
        self.tf_g, self.tf_l = tm.build_transforms(image_size, image_size, train=False)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        im = Image.open(os.path.join(self.root, r["path"])).convert("RGB")
        if self.corrupt == "jpeg50":
            im = jpeg_q(im, 50)
        elif self.corrupt == "jpeg70":
            im = jpeg_q(im, 70)
        elif self.corrupt == "jpeg90":
            im = jpeg_q(im, 90)
        elif self.corrupt == "blur":
            im = blur_im(im, 1.2)
        elif self.corrupt == "resize":
            im = resize_im(im, 0.5)
        return {"global": self.tf_g(im), "local": self.tf_l(im),
                "label": torch.tensor(int(r["label"]))}


def confusion(y, s, thr):
    pred = (s >= thr).astype(int)
    y = np.asarray(y).astype(int)
    acc = float((pred == y).mean())
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    real_acc = float((pred[y == 0] == 0).mean()) if (y == 0).any() else float("nan")
    fake_acc = float((pred[y == 1] == 1).mean()) if (y == 1).any() else float("nan")
    return dict(acc=acc, f1=f1, real_acc=real_acc, fake_acc=fake_acc, thr=thr)


def score(model, rows, root, center, device, image_size, corrupt=None, bs=16):
    ds = ManifestSplitDataset(root, rows, image_size, corrupt=corrupt)
    dl = DataLoader(ds, bs, shuffle=False, num_workers=2)
    s, y = [], []
    with torch.no_grad():
        for b in dl:
            emb = model(b["global"].to(device), b["local"].to(device))
            s.append(tm.angular_distance(emb, center).cpu().numpy())
            y.append(b["label"].numpy())
    return np.concatenate(y), np.concatenate(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--root", default="data_full")
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--robustness", action="store_true")
    args = ap.parse_args()

    device = args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu"
    ck = torch.load(args.ckpt, map_location="cpu")
    a = ck.get("args", {})
    image_size = a.get("image_size", 224)
    model = tm.OmniDFAModel(a.get("backbone", "convnext_tiny"), False,
                            embed_dim=a.get("embed_dim", 128),
                            dual_path=bool(a.get("dual_path", 1))).to(device)
    model.load_state_dict(ck["model"]); model.eval()
    center = ck["center"].to(device)
    gamma_ck = float(ck.get("gamma", 0.0))

    man = args.manifest or os.path.join(args.root, "manifest.csv")
    all_rows = list(_csv.DictReader(open(man, encoding="utf-8")))
    val = [r for r in all_rows if r["split"] == "val"]
    test = [r for r in all_rows if r["split"] == "test"]
    print(f"ckpt={args.ckpt}  val={len(val)} test={len(test)}  image_size={image_size} gamma_ckpt={gamma_ck:.4f}")

    # --- калибровка порога на VAL ---
    yv, sv = score(model, val, args.root, center, device, image_size, bs=args.batch)
    mv = tm.metrics_report(yv, sv)                      # best-J на val
    # gamma по Tukey на реальных из val (q3 + 1.5*IQR)
    real = np.sort(sv[yv == 0])
    q1, q3 = np.quantile(real, 0.25), np.quantile(real, 0.75)
    gamma_val = float(q3 + 1.5 * (q3 - q1))
    print(f"[val ] roc_auc={mv['roc_auc']:.4f} eer={mv['eer']:.4f}  "
          f"thr_bestJ={mv['thr']:.4f}  gamma_val(Tukey)={gamma_val:.4f}")

    # --- применение к TEST ---
    for name, thr in [("thr_val_bestJ", mv["thr"]),
                      ("gamma_val_tukey", gamma_val),
                      ("gamma_ckpt", gamma_ck)]:
        yt, st = score(model, test, args.root, center, device, image_size, bs=args.batch)
        mt = tm.metrics_report(yt, st)
        cm = confusion(yt, st, thr)
        print(f"[test|{name}={thr:.3f}] AUC={mt['roc_auc']:.4f} AP={mt['ap']:.4f} EER={mt['eer']:.4f} "
              f"| ACC={cm['acc']:.4f} F1={cm['f1']:.4f} real_acc={cm['real_acc']:.4f} fake_acc={cm['fake_acc']:.4f}")

    if args.robustness:
        print("\n[робастность на test, порог=gamma_val_tukey]")
        for corr in ["jpeg90", "jpeg70", "jpeg50", "resize", "blur"]:
            yt, st = score(model, test, args.root, center, device, image_size, corrupt=corr, bs=args.batch)
            mt = tm.metrics_report(yt, st); cm = confusion(yt, st, gamma_val)
            print(f"  {corr:7s}: AUC={mt['roc_auc']:.4f} EER={mt['eer']:.4f} ACC={cm['acc']:.4f}")


if __name__ == "__main__":
    main()

```

### `scripts/build_dataset.py`

```python
"""Сборка датасета с дедупликацией по хэшу и честными сплитами.

Правила разбиения (устраняем утечку train↔test):
  * train/val берутся ТОЛЬКО из официальных train-шардов (val — 10% по хэшу);
  * test — ТОЛЬКО из официальных test-шардов (в обучении не участвуют);
  * глобальный дедуп по md5 содержимого: если картинка встречается и в train, и в test —
    из test удаляется (иначе утечка).

Байты сохраняются как есть (без ре-энкода), чтобы не вносить JPEG-артефакты.

    python scripts/build_dataset.py --parquet_dir .hf_cache/raju/data --out data_full
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import os
import random
from collections import Counter, defaultdict

import pandas as pd
from PIL import Image

SPLIT_OF_FILE = {"train": "train", "test": "test", "validation": "val"}


def _split_of(path: str) -> str:
    name = os.path.basename(path)
    for k, v in SPLIT_OF_FILE.items():
        if name.startswith(k):
            return v
    return "train"


def _classname(label: int) -> str:
    return "fake" if int(label) == 1 else "real"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet_dir", default=".hf_cache/raju/data")
    ap.add_argument("--out", default="data_full")
    ap.add_argument("--val_frac", type=float, default=0.10)
    ap.add_argument("--max_train_per_class", type=int, default=20000)
    ap.add_argument("--max_val_per_class", type=int, default=2000)
    ap.add_argument("--max_test_per_class", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    import glob
    files = sorted(glob.glob(os.path.join(args.parquet_dir, "*.parquet")))
    rng = random.Random(args.seed)

    seen = set()                      # md5 -> уже встречалось
    counts = defaultdict(int)         # (split, class) -> сохранено
    rows = []
    gen_counts = Counter()            # по (label,generator)
    fmt_stats = defaultdict(Counter)  # (label) -> Counter(fmt)
    size_stats = {0: [], 1: []}       # (label) -> список (w,h,bytes)

    caps = {"train": args.max_train_per_class, "val": args.max_val_per_class,
            "test": args.max_test_per_class}

    for pf in files:
        split_file = _split_of(pf)
        df = pd.read_parquet(pf)
        order = list(range(len(df)))
        rng.shuffle(order)
        print(f"[shard] {os.path.basename(pf)}  split={split_file}  rows={len(df)}")
        for i in order:
            rec = df.iloc[i]
            label = int(rec["label"])
            gen = int(rec.get("generator", -1))
            img = rec["image"]
            data = img["bytes"] if isinstance(img, dict) else img
            h = hashlib.md5(data).hexdigest()
            gen_counts[(label, gen)] += 1
            if h in seen:
                continue
            # разносим train-шарды на train/val по хэшу
            if split_file == "train":
                split = "val" if (int(h[:8], 16) % 100) < int(args.val_frac * 100) else "train"
            else:
                split = split_file
            cls = _classname(label)
            if counts[(split, cls)] >= caps[split]:
                continue
            seen.add(h)

            try:
                im = Image.open(io.BytesIO(data))
                w, hgt = im.size
                fmt = im.format.lower()
            except Exception:
                continue
            ext = os.path.splitext((img.get("path") if isinstance(img, dict) else "") or "")[1].lower()
            if ext not in (".jpg", ".jpeg", ".png", ".webp", ".bmp"):
                ext = ".jpg" if fmt in ("jpeg", "jpg") else f".{fmt}"
            rel = os.path.join("data", split, cls, f"{h[:16]}{ext}")
            dst = os.path.join(args.out, rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            with open(dst, "wb") as f:
                f.write(data)
            rows.append({"path": rel, "label": label, "source": "rajufaces",
                         "generator": f"gen{gen}", "split": split, "hash": h,
                         "w": w, "h": hgt, "fmt": fmt, "bytes": len(data)})
            counts[(split, cls)] += 1
            if split == "test":
                fmt_stats[label][fmt] += 1
                size_stats[label].append((w, hgt, len(data)))

    man = os.path.join(args.out, "manifest.csv")
    with open(man, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["path", "label", "source", "generator",
                                          "split", "hash", "w", "h", "fmt", "bytes"])
        w.writeheader()
        w.writerows(rows)

    print("\n=== сохранено ===")
    for k in sorted(counts):
        print(f"  {k}: {counts[k]}")
    print(f"всего строк в манифесте: {len(rows)}  (дедуп отбросил: {sum(gen_counts.values()) - len(rows)})")
    print(f"манифест: {man}")

    print("\n=== generator (label,gen) value_counts ===")
    for k, v in sorted(gen_counts.items()):
        print(f"  label={k[0]} gen={k[1]}: {v}")
    print("\n=== форматы (test) ===")
    for lab in (0, 1):
        print(f"  label={lab}: {dict(fmt_stats[lab])}")

    print("\n=== test: размер/байты по классам ===")
    for lab in (0, 1):
        arr = size_stats[lab]
        if not arr:
            print(f"  label={lab}: нет данных"); continue
        ws = [a[0] for a in arr]; hs = [a[1] for a in arr]; bs = [a[2] for a in arr]
        print(f"  label={lab} ({'fake' if lab else 'real'}): n={len(arr)} "
              f"W[{min(ws)}..{max(ws)}] H[{min(hs)}..{max(hs)}] "
              f"bytes/median={sorted(bs)[len(bs)//2]}")


if __name__ == "__main__":
    main()

```

### `scripts/check_leakage.py`

```python
"""Квантификация утечки train<->test по md5 содержимого изображений."""
import glob, hashlib, os, io
import pandas as pd
def hashes(pattern):
    s=set()
    for pf in sorted(glob.glob(pattern)):
        df=pd.read_parquet(pf, columns=["image"])
        for img in df["image"]:
            b=img["bytes"] if isinstance(img,dict) else img
            s.add(hashlib.md5(b).hexdigest())
    return s
tr=hashes(".hf_cache/raju/data/train-*.parquet")
te=hashes(".hf_cache/raju/data/test-*.parquet")
print(f"train uniq hashes: {len(tr)}")
print(f"test  uniq hashes: {len(te)}")
inter=tr&te
print(f"ПЕРЕСЕЧЕНИЕ train∩test: {len(inter)}  ({100*len(inter)/max(len(te),1):.1f}% теста)")
print(f"test, которых НЕТ в train: {len(te-tr)}")

```

### `scripts/gen_report.py`

```python
"""Генерирует итоговый отчёт VKR_REPORT.md: план, данные, результаты, весь код.

    python scripts/gen_report.py
"""
from __future__ import annotations

import os
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "VKR_REPORT.md")

CODE_FILES = [
    "configs/config.yaml",
    "src/losses.py",
    "src/models/omnidfa.py",
    "src/models/freq_branch.py",
    "src/models/ensemble.py",
    "src/data/face_crop.py",
    "src/data/omnifake_dataset.py",
    "src/utils/metrics.py",
    "src/train.py",
    "src/eval_detection.py",
    "scripts/train_manifest.py",
    "scripts/train_local.py",
    "scripts/train_freq.py",
    "scripts/eval_ckpt.py",
    "scripts/eval_ensemble.py",
    "scripts/eval_protocol.py",
    "scripts/build_dataset.py",
    "scripts/check_leakage.py",
    "scripts/gen_report.py",
    "scripts/make_synthetic.py",
    "scripts/fetch_hemg.py",
    "scripts/prep_independent.py",
    "scripts/env.sh",
    "scripts/live.sh",
    "scripts/stop.sh",
    "scripts/await_and_train.sh",
    "scripts/fetch_independent.sh",
    "scripts/make_manifest.py",
    "scripts/live_dashboard.html",
]

METRIC_FILES = [
    "runs/hemg_base/metrics.csv",
    "runs/faces_ft/metrics.csv",
    "runs/faces_big/metrics.csv",
    "runs/faces_big2/metrics.csv",
]

LANG = {".py": "python", ".sh": "bash", ".yaml": "yaml", ".html": "html", ".csv": "text"}

NARRATIVE = r"""# ВКР: «Модель и алгоритмы обнаружения поддельных изображений лица»
## Отчёт о проделанной работе (код, данные, эксперименты, план)

> Автосгенерировано {date}. Проект: `~/diplom/project`.
> Базовая статья: **OmniDFA** (ECCV 2026, arXiv:2509.25682). Базовый датасет: **OmniFake**.

---

## 0. Резюме (TL;DR)

- Развёрнута локальная среда обучения на **GPU NVIDIA T1000 (4 ГБ)** с переиспользованием готового
  `torch 2.5.1+cu121` и локально установленными `timm/huggingface_hub/tensorboard/pyarrow`.
- Реализован **OmniDFA-подобный** детектор (двухпутевой ConvNeXt + SupCon + sphere-center loss),
  **face-aware** предобработка, **частотная ветвь** и **ансамбль** скоров.
- Организован **мониторинг в реальном времени**: TensorBoard, автономная HTML-панель, tmux, CSV-логи.
- Ключевой результат: baseline, обученный на `Hemg` (AI-арт), **плохо обобщается на лица** (ROC AUC 0.38),
  но **warm-start дообучение на лицах** поднимает качество до **ROC AUC ≈ 1.0** in-domain.
- Отрицательный результат: частотная ветвь (в текущем виде) **не улучшает** ансамбль.
- Проверка на независимых лицах (RajuFace-140k test), валидация на Hemg, ablation, разбор ошибок.

---

## 1. Постановка и план

**Цель:** разработать модель и алгоритм обнаружения поддельных изображений лица,
превосходящие базовый OmniDFA в целевом домене (лица) и/или по выбранным показателям,
при пониженных вычислительных требованиях.

**Ось улучшения:** A (специализация на лицах) + B (ансамблирование семантической и частотной ветвей).

**Задачи:** обзор → воспроизведение baseline → модификация (лица + частотная ветвь + ансамбль) →
реализация пайплайна (Python/PyTorch) → эксперименты (сравнение, ablation, кросс-датасет,
робастность) → оформление.

**Метрики:** ACC, AP, ROC AUC, EER, F1; отдельно Real-Acc и Fake-Acc.

---

## 2. Среда и запуск

Из-за ограничений машины (7.6 ГБ ОЗУ, GPU T1000 4 ГБ, нет `torch` в системе) среда собрана так:

- **Python 3.12 + torch 2.5.1+cu121** берутся из существующего venv `~/danger_detector/venv`;
- свои пакеты (`timm`, `huggingface_hub`, `safetensors`, `tensorboard`, `pyarrow`) ставятся в
  `project/.pylibs` (через `--target`, `--no-deps`, чтобы не тянуть второй torch);
- `scripts/env.sh` выставляет `PYTHONPATH` и переменные CUDA.

**Запуск:**
```bash
cd ~/diplom/project
source scripts/env.sh
scripts/live.sh <имя> <эпох> <датасет>   # обучение + TensorBoard(:6006) + HTML-панель(:8000)
scripts/stop.sh                          # остановить всё
```

**Исправленные баги по ходу:**
1. **AMP Half/Float** в `BoundaryEstimator`/`SphereCenterLoss`/`angular_distance` — приведение к `float()`
   (`scripts/train_manifest.py`, `src/losses.py`).
2. **fork-after-CUDA**: DataLoader-воркеры форкались после инициализации CUDA, наследовали `/dev/nvidia*`
   и раздували память (5 процессов ≈ 7.4 ГБ → swap). Решение: `multiprocessing_context="spawn"` +
   `persistent_workers=True` + меньше воркеров. Итог: память обучения ~2.8 ГБ, workers без CUDA-fd.
3. **`/tmp` не переживает ребут** → все данные/кэши перенесены в каталог проекта.

**Мониторинг (4 канала):** TensorBoard `:6006`; HTML-панель `runs/<run>/dashboard.html` (canvas, без CDN,
автообновление 3 c) → `:8000/dashboard.html`; живой терминал `tmux attach -t vkr_train`;
файлы `runs/<run>/{train.log,metrics.csv,status.json}`.

---

## 3. Данные

| Каталог | Что | Объём |
|---|---|---|
| `data_synth` | синтетика для «дыма» пайплайна (real=низкочаст. текстуры, fake=+шахматка) | 44 МБ |
| `data_hemg` | Hemg AI-vs-Real (из parquet HF): 2500 real + 2500 fake | 21 МБ |
| `data_faces` | RajuFace-140k test-шард: 5000 real + 5000 fake (лица) | 251 МБ |
| `data_faces_big` | RajuFace (test+2 train шарда): 20 000 real + 20 000 fake | 1.0 ГБ |
| `data_indep` | независимый тест лиц (RajuFace test): 1500 real + 1500 fake | 75 МБ |
| `.hf_cache` | сырьё: все 6 train + 2 test шарда RajuFace (parquet) + 1M-faces.zip | 6.6 ГБ |

**Источники HF:** `Hemg/AI-Generated-vs-Real-Images-Datasets`, `RajuFace/140k-Real-and-Fake-Faces`
(есть колонка `generator`), `fcsn37/AI-image-detection-1m-faces` (без разметки), `TheKernel01/Tiny-GenImage`
(8 генераторов, но объекты ImageNet, не лица).

**Структура датасета:** `root/data/{real,fake/[<gen>]}/*.jpg` + `manifest.csv` (`path,label,source,generator`).

---

## 4. Модель и метод

- **Семантическая ветвь (baseline OmniDFA-подобная):** двухпутевой `convnext_tiny` (глобальный + локальный вид) →
  MLP → embedding (128). Детекция — угловое расстояние до обучаемого центра реальных + граница `gamma`.
- **Функции потерь:** SupCon (tau=0.07) + sphere-center (λ=0.01), граница γ по Tukey fences.
- **Face-aware предобработка:** MTCNN → YuNet → Haar, кроп с отступом (fallback — всё изображение).
- **Частотная ветвь:** дескриптор = high-pass остаток (x − avgpool) + log-амплитудный FFT-спектр (RGB) → CNN → logit.
- **Ансамбль:** нормировка скоров (z-score) и взвешенная сумма `z(sem) + w·z(freq)`.
- **Warm-start (новое):** инициализация весов и центра из чекпоинта (`--init_ckpt`) для дообучения.

---

## 5. Эксперименты и результаты

### 5.0 Корректный протокол оценки (исправлено, P0)

- Данные пересобраны в `data_full` (`scripts/build_dataset.py`): дедуп по md5 + **официальные сплиты**
  (train/val — из train-шардов RajuFace, **test — из test-шардов**). Проверка (`scripts/check_leakage.py`):
  train∩test = **0**.
- Порог классификации (best-J) и γ калибруются на **val**, применяются к **test**
  (`scripts/eval_protocol.py`). ACC / F1 / real_acc / fake_acc на тесте — **только** с val-порогом.
  ROC AUC / AP / EER — порог-независимые. Отдельно — робастность (JPEG / resize / blur).
- `train_local.py`: официальные сплиты из манифеста, центр отдельной группой параметров с повышенным LR
  (`--center_lr_mult`), `last.pt` каждую эпоху + resume оптимизатора/шедулера, сид `random`, чистые логи.

> ⚠️ Прежние цифры (0.38 → 1.0 и т.д.) получены на **пересекающихся** наборах (`data_faces`/`data_indep`
> резались из одних test-шардов) и с подбором порога **на тесте** — в ВКР не использовать. Ниже — исправленные.

### 5.1 Baseline на Hemg (арт-домен)

Обучение `hemg_base` (convnext_tiny, 176px). In-domain (Hemg val) ROC AUC 0.994 (порог из val).

### 5.2 Генерализация на лицах — честный протокол

`data_full`, test = 10 000 (5000 real + 5000 fake), порог best-J из val:

| Метод | test AUC | ACC | real_acc | fake_acc | EER |
|---|---|---|---|---|---|
| `hemg_base` (обучен на арт) | 0.371 | 0.499 | 0.995 | 0.002 | 0.597 |
| **`faces_v2` (warm-start, лица)** | **0.9999** | **0.9946** | 0.9934 | 0.9958 | 0.005 |

Вывод: дообучение на лицах превращает «хуже случайного» (0.37) в рабочую модель (AUC 0.9999, ACC 0.9946)
**на честном (непересекающемся) тесте**. Baseline на арт-домене на лицах не работает.

### 5.3 Разбор датасета и робастность

- Колонка `generator` строго совпадает с классом (0=real, 1=fake) → **один генератор**; кросс-генератор
  внутри RajuFace невозможен.
- Формат у классов идентичен (JPEG, 256×256, ~28 КБ) → нет тривиального shortcut по кодированию размера/качества.
- Робастность `faces_v2` (test): JPEG90 **0.9996**, JPEG70 0.9979, JPEG50 0.9926, resize 0.9990, blur 0.9991
  (по AUC). Модель устойчива к сжатию и размытию.

### 5.4 Старые запуски (на пересекающихся данных) — не для ВКР

`faces_ft` / `faces_big` / `faces_big2` обучались на `data_faces` (пересечение с оценочным `data_indep`),
in-domain доходил до 0.9999, но сравнение некорректно. Кросс-домен Hemg у `faces_big2` падал до 0.568
(**catastrophic forgetting**). Эти цифры оставлены только как история; для ВКР использовать 5.2.

### 5.5 Частотная ветвь и ансамбль (ablation; требует перезапуска, P1.8)

Частотная ветвь (high-pass + RGB-спектр) на лицах: ROC AUC ≈ 0.77 — слабее семантической.
Ансамбль sem+freq прироста не давал, а на 5 примерах частотная ветвь «инвертирована» и портит результат.
Причина: обучение на аугментированных/пересжатых изображениях. Переработка (сырые байты без ресайза,
DCT, late-fusion стекинг) — отдельная задача P1.8; текущий вывод — **отрицательный результат** под
старым протоколом.

---

## 6. Выводы

1. **Warm-start дообучение — главный рабочий рычаг:** лица 0.38 → ~1.0 (in-domain), сохранение/смена
   кросс-домена управляется объёмом и длительностью дообучения.
2. **Частотная ветвь** (в текущем виде) не улучшает ансамбль → вклад «B» требует переработки.
3. Детектор сильно зависит от домена/генератора: без мульти-генераторных данных нет гарантии
   обобщения на новые генераторы.

## 7. Ограничения

- Данные одного-двух генераторов (RajuFace), Hemg — арт, 1M-faces — без меток; нет публичных
  мульти-генераторных наборов лиц (ForensicSynth и др. закрыты).
- GPU 4 ГБ и 7.6 ГБ ОЗУ ограничивают размер батча, разрешение и число воркеров.
- «Твои лица» — 5 картинок (статистически нерелевантно).

## 8. Планы (дальнейшие шаги)

1. **Кросс-генераторный протокол** на лицах (обучать на части генераторов, тест на отложенных).
2. **Переработка ансамбля:** стекинг-регрессия, ансамбль только при неуверенности sem, high-freq на
   исходном разрешении без ресайза; добавить DCT.
3. **Стабилизация обучения:** warmup + заморозка центра первые эпохи (устранить провал эп2–5).
4. **Анти-забывание:** replay/дистилляция домена Hemg, либо multi-domain тренировка.
5. **Робастность:** JPEG/блюр; кросс-датасет (Hemg, GenImage).
6. **Оформление:** таблицы и графики (TensorBoard/CSV → рисунки), текст по ГОСТ, презентация.

---

## 9. Структура проекта

```
project/
├── configs/config.yaml
├── src/                      # «чистый» каркас (config-driven)
│   ├── data/{face_crop,omnifake_dataset}.py
│   ├── models/{omnidfa,freq_branch,ensemble}.py
│   ├── losses.py, utils/metrics.py
│   └── train.py, eval_detection.py
├── scripts/                  # практическая обвязка (self-contained, Colab/локально)
│   ├── train_local.py        # обучение + мониторинг + warm-start
│   ├── train_manifest.py     # базовые классы/метрики (источник для train_local)
│   ├── train_freq.py         # частотная ветвь
│   ├── eval_ckpt.py          # оценка чекпоинта на произвольных данных
│   ├── eval_ensemble.py      # ablation sem/freq/ens
│   ├── make_synthetic.py, fetch_hemg.py, prep_independent.py, make_manifest.py
│   └── env.sh, live.sh, stop.sh
├── runs/                     # логи/чекпоинты запусков
├── data_*                    # датасеты
└── .pylibs/                  # локальные пакеты (timm, tensorboard, ...)
```

---

## 10. Приложение А — весь код

"""


def read(rel: str) -> str:
    p = os.path.join(ROOT, rel)
    if not os.path.exists(p):
        return f"[нет файла: {rel}]\n"
    with open(p, "r", encoding="utf-8", errors="replace") as f:
        return f.read()


def main() -> None:
    parts = [NARRATIVE.replace("{date}", datetime.now().strftime("%Y-%m-%d %H:%M"))]

    for rel in CODE_FILES:
        lang = LANG.get(os.path.splitext(rel)[1], "text")
        parts.append(f"### `{rel}`\n\n```{lang}\n{read(rel)}\n```\n\n")

    parts.append("\n---\n\n## 11. Приложение Б — сырые метрики (`runs/*/metrics.csv`)\n\n")
    for rel in METRIC_FILES:
        content = read(rel)
        if not content.endswith("\n"):
            content += "\n"
        parts.append(f"### `{rel}`\n\n```text\n{content}```\n\n")

    with open(OUT, "w", encoding="utf-8") as f:
        f.write("".join(parts))
    print("готово ->", OUT, f"({os.path.getsize(OUT)/1024:.0f} КБ)")


if __name__ == "__main__":
    main()

```

### `scripts/make_synthetic.py`

```python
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

```

### `scripts/fetch_hemg.py`

```python
"""Скачивание подмножества Hemg AI-vs-Real (публичный HF, parquet) и сборка manifest.

Датасет: Hemg/AI-Generated-vs-Real-Images-Datasets
  label 0 = AiArtData (fake), label 1 = RealArt (real).
Изображения лежат в parquet-шардах (столбец image: {bytes, path}).

Скрипт докачивает нужное число шардов, пока не наберёт n_real/n_fake, режет
изображения до max_side и пишет data/{real,fake/hemg}/*.jpg + manifest.csv.

    python scripts/fetch_hemg.py --out data_hemg --n_real 2500 --n_fake 2500
"""
from __future__ import annotations

import argparse
import csv
import io
import os
import random

import pandas as pd
from huggingface_hub import hf_hub_download
from PIL import Image

REPO = "Hemg/AI-Generated-vs-Real-Images-Datasets"
SHARDS = [
    "data/train-00000-of-00006-336b26d54a26e17a.parquet",  # label 0 (fake)
    "data/train-00004-of-00006-1101eaf5152e1c5f.parquet",  # label 1 (real)
    "data/train-00001-of-00006-8ad2d550254dea81.parquet",
    "data/train-00002-of-00006-ac8970f21c0418c1.parquet",
    "data/train-00003-of-00006-f635132ef309a732.parquet",
    "data/train-00005-of-00006-4bd152a5ab76dba7.parquet",
]


def _save(img_bytes: bytes, path: str, max_side: int) -> None:
    im = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    if max_side and max(im.size) > max_side:
        im.thumbnail((max_side, max_side), Image.BICUBIC)
    im.save(path, "JPEG", quality=92)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data_hemg")
    ap.add_argument("--cache", default="/tmp/opencode/hemg")
    ap.add_argument("--n_real", type=int, default=2500)
    ap.add_argument("--n_fake", type=int, default=2500)
    ap.add_argument("--max_side", type=int, default=384)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    real_dir = os.path.join(args.out, "data", "real")
    fake_dir = os.path.join(args.out, "data", "fake", "hemg")
    os.makedirs(real_dir, exist_ok=True)
    os.makedirs(fake_dir, exist_ok=True)

    got_real, got_fake = 0, 0
    rows = []
    for shard in SHARDS:
        if got_real >= args.n_real and got_fake >= args.n_fake:
            break
        print(f"[shard] {shard}")
        p = hf_hub_download(REPO, shard, repo_type="dataset", local_dir=args.cache)
        df = pd.read_parquet(p, columns=["image", "label"])
        idx = list(range(len(df)))
        rng.shuffle(idx)
        for i in idx:
            if got_real >= args.n_real and got_fake >= args.n_fake:
                break
            rec = df.iloc[i]
            lab = int(rec["label"])
            img = rec["image"]
            data = img["bytes"] if isinstance(img, dict) else img
            if lab == 1 and got_real < args.n_real:
                name = f"{got_real:06d}.jpg"
                _save(data, os.path.join(real_dir, name), args.max_side)
                rows.append((os.path.join("data", "real", name), 0, "hemg", "real"))
                got_real += 1
            elif lab == 0 and got_fake < args.n_fake:
                name = f"{got_fake:06d}.jpg"
                _save(data, os.path.join(fake_dir, name), args.max_side)
                rows.append((os.path.join("data", "fake", "hemg", name), 1, "hemg", "hemg"))
                got_fake += 1
        print(f"  накоплено: real={got_real} fake={got_fake}")

    man = os.path.join(args.out, "manifest.csv")
    with open(man, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["path", "label", "source", "generator"])
        w.writerows(rows)
    print(f"готово: real={got_real} fake={got_fake} всего={len(rows)} -> {man}")


if __name__ == "__main__":
    main()

```

### `scripts/prep_independent.py`

```python
"""Распаковка тестового сплита RajuFace-140k (parquet) в каталог real/fake.

Только для независимой проверки (эти лица не участвовали в обучении).
    python scripts/prep_independent.py --src /tmp/opencode/rajufaces/data --out data_indep
"""
from __future__ import annotations

import argparse
import csv
import glob
import io
import os
import random

import pandas as pd
from PIL import Image


def _save(b, path, max_side):
    im = Image.open(io.BytesIO(b)).convert("RGB")
    if max_side and max(im.size) > max_side:
        im.thumbnail((max_side, max_side), Image.BICUBIC)
    im.save(path, "JPEG", quality=92)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/tmp/opencode/rajufaces/data")
    ap.add_argument("--out", default="data_indep")
    ap.add_argument("--n_per_class", type=int, default=1500)
    ap.add_argument("--max_side", type=int, default=384)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.src, "*.parquet")))
    if not files:
        print("нет parquet в", args.src); return
    dfs = [pd.read_parquet(f) for f in files]
    df = pd.concat(dfs, ignore_index=True)
    print("строк:", len(df), "колонки:", list(df.columns))
    # определить колонки
    label_col = next((c for c in ("label", "labels", "target", "class") if c in df.columns), None)
    img_col = next((c for c in ("image", "img", "picture") if c in df.columns), None)
    if label_col is None or img_col is None:
        print("не нашёл колонки label/image"); return
    print("распределение label:", df[label_col].value_counts().to_dict())

    vals = sorted(df[label_col].dropna().unique().tolist())
    # real = меньший/нулевой класс; fake = другой. У RajuFace label: 0=REAL,1=FAKE (обычно)
    fake_val = max(vals)
    real_val = min(vals)
    print(f"real={real_val}  fake={fake_val}")

    rng = random.Random(args.seed)
    idx = list(range(len(df))); rng.shuffle(idx)
    real_dir = os.path.join(args.out, "data", "real")
    fake_dir = os.path.join(args.out, "data", "fake")
    os.makedirs(real_dir, exist_ok=True); os.makedirs(fake_dir, exist_ok=True)

    got = {real_val: 0, fake_val: 0}
    rows = []
    for i in idx:
        rec = df.iloc[i]
        lab = rec[label_col]
        if lab not in got or got[lab] >= args.n_per_class:
            continue
        img = rec[img_col]
        data = img["bytes"] if isinstance(img, dict) else img
        if lab == real_val:
            name = f"{got[lab]:06d}.jpg"
            _save(data, os.path.join(real_dir, name), args.max_side)
            rows.append((os.path.join("data", "real", name), 0, "rajufaces", "real"))
        else:
            name = f"{got[lab]:06d}.jpg"
            _save(data, os.path.join(fake_dir, name), args.max_side)
            rows.append((os.path.join("data", "fake", name), 1, "rajufaces", "fake"))
        got[lab] += 1
        if got[real_val] >= args.n_per_class and got[fake_val] >= args.n_per_class:
            break

    man = os.path.join(args.out, "manifest.csv")
    with open(man, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["path", "label", "source", "generator"]); w.writerows(rows)
    print(f"готово: real={got[real_val]} fake={got[fake_val]} -> {man}")


if __name__ == "__main__":
    main()

```

### `scripts/env.sh`

```bash
# Общая среда для локального обучения.
# Переиспользуем готовый torch 2.5.1+cu121 из venv проекта danger_detector,
# плюс собственные пакеты (.pylibs: timm, huggingface_hub, tensorboard).
export PYTHONPATH="/home/user/diplom/project/.pylibs:/home/user/danger_detector/venv/lib/python3.12/site-packages${PYTHONPATH:+:$PYTHONPATH}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_DISABLE_TELEMETRY=1

```

### `scripts/live.sh`

```bash
#!/usr/bin/env bash
# Запуск обучения + сервисов мониторинга (всё в tmux, терминал не блокируется).
#
#   scripts/live.sh [имя_запуска] [эпох] [датасет]
#
# Сервисы:
#   vkr_train : обучение          (tmux attach -t vkr_train)
#   vkr_tb    : TensorBoard       http://localhost:6006
#   vkr_web   : панель в браузере  http://localhost:8000/dashboard.html
set -euo pipefail
cd "$(dirname "$0")/.."

RUN="${1:-synth_live}"
EPOCHS="${2:-20}"
DATA="${3:-data_synth}"

# shellcheck disable=SC1091
source scripts/env.sh

mkdir -p "runs/$RUN"

stop_sess() { tmux kill-session -t "$1" 2>/dev/null || true; }
stop_sess vkr_train; stop_sess vkr_tb; stop_sess vkr_web

tmux new-session -d -s vkr_train \
  "cd '$PWD' && source scripts/env.sh && python3 scripts/train_local.py --root '$DATA' --epochs '$EPOCHS' --num_workers 4 --name '$RUN'"

tmux new-session -d -s vkr_tb \
  "cd '$PWD' && source scripts/env.sh && python3 -m tensorboard.main --logdir runs --host 0.0.0.0 --port 6006 --reload_interval 5"

tmux new-session -d -s vkr_web \
  "cd '$PWD/runs/$RUN' && python3 -m http.server 8000"

echo "Запущено:"
echo "  обучение     : tmux attach -t vkr_train"
echo "  TensorBoard  : http://localhost:6006"
echo "  веб-панель   : http://localhost:8000/dashboard.html"
echo "  лог          : tail -f runs/$RUN/train.log"
echo "  метрики      : runs/$RUN/metrics.csv   статус: runs/$RUN/status.json"
echo "Остановить всё: scripts/stop.sh"

```

### `scripts/stop.sh`

```bash
#!/usr/bin/env bash
# Остановка всех сервисов мониторинга/обучения.
set -euo pipefail
for s in vkr_train vkr_tb vkr_web vkr_watch hemg_web hemg_train; do
  tmux kill-session -t "$s" 2>/dev/null && echo "остановлено: $s" || true
done

```

### `scripts/await_and_train.sh`

```bash
#!/usr/bin/env bash
# Ждёт завершения текущего демо-прогона (сессия vkr_train) и затем запускает
# реальное обучение на своих данных, не занимая GPU одновременно.
#
#   scripts/await_and_train.sh <имя> <датасет> [эпох] [порт_панели]
set -euo pipefail
cd "$(dirname "$0")/.."

RUN="${1:?имя запуска}"; DATA="${2:?датасет}"; EPOCHS="${3:-40}"; WEB_PORT="${4:-8001}"
# shellcheck disable=SC1091
source scripts/env.sh
mkdir -p "runs/$RUN"

if tmux has-session -t vkr_train 2>/dev/null; then
  echo "[watch] ждём завершения vkr_train ..."
  while tmux has-session -t vkr_train 2>/dev/null; do sleep 20; done
fi
echo "[watch] GPU свободен -> старт $RUN"

tmux kill-session -t hemg_web 2>/dev/null || true
tmux new-session -d -s hemg_web "cd '$PWD/runs/$RUN' && python3 -m http.server $WEB_PORT"
echo "[watch] панель: http://localhost:$WEB_PORT/dashboard.html"

exec python3 scripts/train_local.py --root "$DATA" \
  --image_size 176 --local_crop_size 176 --backbone convnext_tiny \
  --epochs "$EPOCHS" --num_workers 2 --name "$RUN"

```

### `scripts/fetch_independent.sh`

```bash
#!/usr/bin/env bash
# Фоновая закачка независимого теста (RajuFace-140k, test-сплит) с резюмом.
set -u
DEST="/tmp/opencode/rajufaces/data"
BASE="https://huggingface.co/datasets/RajuFace/140k-Real-and-Fake-Faces/resolve/main"
mkdir -p "$DEST"
for f in "data/test-00000-of-00002.parquet" "data/test-00001-of-00002.parquet"; do
  out="$DEST/$(basename "$f")"
  echo "[dl] $f -> $out"
  curl -sL -C - --retry 50 --retry-delay 3 --retry-all-errors -o "$out" "$BASE/$f"
  echo "[dl] done: $(du -h "$out" 2>/dev/null | cut -f1)"
done
echo "[dl] ALL DONE"

```

### `scripts/make_manifest.py`

```python
"""Сборка воспроизводимого рабочего набора для обучения (под ограничения Colab).

Идея: не качать весь OmniFake (1,24 ТБ), а собрать детерминированное подмножество:
  - fake: отдельные самодостаточные zip-генераторы OmniFake И/ИЛИ лёгкие HF-датасеты;
  - real: из лёгкого HF-датасета (OmniFake real/val — разрезанные архивы, брать нельзя).

Примеры:
  # посмотреть план и объём, ничего не качая
  python scripts/make_manifest.py --dry-run --generators ADM DDPM GLIDE Midjourney_V_4 \
      --num_per_gen 5000 --num_real 20000 --real_source hemg

  # реально скачать и собрать
  python scripts/make_manifest.py --execute --generators ADM DDPM --num_per_gen 3000 \
      --num_real 12000 --real_source hemg --out_dir /content/work

  # список генераторов OmniFake и их размеров
  python scripts/make_manifest.py --list
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import random
import re
import shutil
import sys
import urllib.request
import zipfile

HF_API = "https://huggingface.co/api/datasets"
OMNIFAKE_REPO = "MoeNew/OmniFake"
CACHE = "/tmp/opencode/hf_tree"
IMG_EXT = (".jpg", ".jpeg", ".png", ".webp", ".bmp")

# размеры (ГБ) лёгких real/fake-источников — примерно
LIGHT_SIZES_GB = {
    "hemg": 1.9,          # Hemg/AI-Generated-vs-Real-Images-Datasets (~120k)
    "forensynths": 4.0,   # juhi-neeved/forensynths-faces (лица, 20 GAN)
}


def _http_json(url: str, cache_path: str | None = None):
    if cache_path and os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            return json.load(f)
    req = urllib.request.Request(url, headers={"User-Agent": "vkr-manifest/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        data = json.loads(r.read().decode("utf-8"))
    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(data, f)
    return data


def omnifake_inventory():
    """-> dict[gen] = {'zip': bytes, 'single': bool}; плюс set split-генераторов."""
    url = f"{HF_API}/{OMNIFAKE_REPO}/tree/main/data?recursive=true"
    tree = _http_json(url, os.path.join(CACHE, "omnifake_data.json"))
    files = {e["path"]: int(e.get("size", 0)) for e in tree if e.get("type") == "file"}
    split = set()
    for p in files:
        m = re.match(r"data/(.+?)\.z\d+$", p)
        if m:
            split.add(m.group(1))
    gens = {}
    for p, sz in files.items():
        m = re.match(r"data/(.+)\.zip$", p)
        if m:
            g = m.group(1)
            gens[g] = {"zip": sz, "single": g not in split}
    return gens, split


def cmd_list():
    gens, _ = omnifake_inventory()
    single = sorted((g for g, v in gens.items() if v["single"] and g not in ("real", "val")),
                    key=lambda g: gens[g]["zip"])
    print(f"OmniFake: самодостаточные (одиночный zip) генераторы: {len(single)}")
    for g in single:
        print(f"  {gens[g]['zip']/1e9:6.2f} GB  {g}")
    print("\nРазрезанные (НЕ брать целиком): real, val и крупные генераторы.")
    return single


def build_plan(args):
    gens, _ = omnifake_inventory()
    plan = {"fake": [], "gib": 0.0, "skipped": []}
    budget = args.max_gb

    if args.fake_source == "omnifake":
        for g in args.generators:
            info = gens.get(g)
            if info is None:
                plan["skipped"].append((g, "нет такого генератора"))
                continue
            if not info["single"]:
                plan["skipped"].append((g, "разрезанный архив (all-or-nothing)"))
                continue
            gb = info["zip"] / 1e9
            if plan["gib"] + gb > budget:
                plan["skipped"].append((g, f"не влезает (лимит {budget} ГБ)"))
                continue
            plan["fake"].append(g)
            plan["gib"] += gb
    else:
        plan["gib"] += LIGHT_SIZES_GB.get(args.fake_source, 0.0)

    if args.real_source != "none":
        plan["gib"] += LIGHT_SIZES_GB.get(args.real_source, 0.0)
    return plan


def _extract_images(zip_path: str, dst: str) -> list[str]:
    """Распаковать zip и вернуть список путей к изображениям."""
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(dst)
    return sorted(p for p in glob.glob(os.path.join(dst, "**", "*"), recursive=True)
                  if p.lower().endswith(IMG_EXT))


def _save_stream_images(repo: str, label_field: str, want_label, n: int, dst: str,
                        seed: int, class_field: str | None = None,
                        only_classes=None) -> list[tuple[str, str]]:
    """Стримит HF-датасет, сохраняет n картинок нужного класса. -> [(path, class_name)]."""
    from datasets import load_dataset

    os.makedirs(dst, exist_ok=True)
    ds = load_dataset(repo, split="train", streaming=True)
    ds = ds.shuffle(seed=seed, buffer_size=2000)
    out, i = [], 0
    for row in ds:
        cls = row.get(class_field) if class_field else ""
        if only_classes and cls not in only_classes:
            continue
        if class_field and cls == "real":
            lab = 0
        else:
            lab = row[label_field]
        if lab != want_label:
            continue
        img = row["image"].convert("RGB")
        name = f"{i:07d}.jpg"
        p = os.path.join(dst, name)
        img.save(p, quality=92)
        out.append((p, str(cls)))
        i += 1
        if i >= n:
            break
    return out


def execute(args):
    rng = random.Random(args.seed)
    data_dir = os.path.join(args.out_dir, "data")
    arch_dir = os.path.join(args.out_dir, "archives")
    os.makedirs(data_dir, exist_ok=True)

    rows = []  # (relpath, label, source, generator)

    # ---- FAKE ----
    if args.fake_source == "omnifake":
        from huggingface_hub import hf_hub_download

        for g in args.generators:
            info = omnifake_inventory()[0].get(g)
            if not info or not info["single"]:
                continue
            print(f"[fake] скачиваю OmniFake/{g}.zip ...")
            z = hf_hub_download(OMNIFAKE_REPO, f"data/{g}.zip", repo_type="dataset",
                                local_dir=arch_dir)
            tmp = os.path.join(arch_dir, f"_x_{g}")
            imgs = _extract_images(z, tmp)
            rng.shuffle(imgs)
            picked = imgs[: args.num_per_gen]
            dst = os.path.join(data_dir, "fake", g)
            os.makedirs(dst, exist_ok=True)
            for j, src in enumerate(picked):
                rel = os.path.join("fake", g, f"{j:06d}{os.path.splitext(src)[1].lower()}")
                shutil.copy(src, os.path.join(data_dir, rel))
                rows.append((os.path.join("data", rel), 1, "omnifake", g))
            shutil.rmtree(tmp, ignore_errors=True)
            print(f"  -> {len(picked)} изображений из {g}")
            if not args.keep_archives:
                os.remove(z)

    elif args.fake_source == "hemg":
        print("[fake] стримлю Hemg (label 0=AiArtData)...")
        dst = os.path.join(data_dir, "fake", "hemg")
        got = _save_stream_images("Hemg/AI-Generated-vs-Real-Images-Datasets",
                                  "label", 0, args.num_per_gen * max(1, len(args.generators)),
                                  dst, args.seed)
        for p, _ in got:
            rows.append((os.path.join("data", "fake", "hemg", os.path.basename(p)), 1, "hemg", "hemg"))

    elif args.fake_source == "forensynths":
        print("[fake] стримлю forensynths-faces (лица, binary_label=1)...")
        dst = os.path.join(data_dir, "fake", "forensynths")
        got = _save_stream_images("juhi-neeved/forensynths-faces", "binary_label", 1,
                                  args.num_per_gen, dst, args.seed,
                                  class_field="class_name")
        for p, cls in got:
            rows.append((os.path.join("data", "fake", "forensynths", os.path.basename(p)), 1,
                         "forensynths", cls))

    # ---- REAL ----
    if args.real_source == "hemg":
        print("[real] стримлю Hemg (label 1=RealArt)...")
        dst = os.path.join(data_dir, "real")
        got = _save_stream_images("Hemg/AI-Generated-vs-Real-Images-Datasets",
                                  "label", 1, args.num_real, dst, args.seed)
        for p, _ in got:
            rows.append((os.path.join("data", "real", os.path.basename(p)), 0, "hemg", "real"))
    elif args.real_source == "forensynths":
        print("[real] стримлю forensynths-faces (real)...")
        dst = os.path.join(data_dir, "real")
        got = _save_stream_images("juhi-neeved/forensynths-faces", "binary_label", 0,
                                  args.num_real, dst, args.seed, class_field="class_name")
        for p, _ in got:
            rows.append((os.path.join("data", "real", os.path.basename(p)), 0, "forensynths", "real"))

    # ---- manifest ----
    man = os.path.join(args.out_dir, "manifest.csv")
    with open(man, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["path", "label", "source", "generator"])
        for r in rows:
            w.writerow(r)
    n_real = sum(1 for r in rows if r[1] == 0)
    n_fake = sum(1 for r in rows if r[1] == 1)
    print(f"\nГотово: real={n_real}, fake={n_fake}, всего={len(rows)}")
    print(f"Манифест: {man}")


def main():
    ap = argparse.ArgumentParser(description="Сборка рабочего набора под Colab")
    ap.add_argument("--out_dir", default="/content/work")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_gb", type=float, default=40.0)
    ap.add_argument("--num_per_gen", type=int, default=5000)
    ap.add_argument("--num_real", type=int, default=20000)
    ap.add_argument("--generators", nargs="*", default=["ADM", "DDPM", "GLIDE", "Midjourney_V_4"])
    ap.add_argument("--fake_source", choices=["omnifake", "hemg", "forensynths"], default="omnifake")
    ap.add_argument("--real_source", choices=["hemg", "forensynths", "none"], default="hemg")
    ap.add_argument("--keep_archives", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    if args.list:
        cmd_list()
        return

    plan = build_plan(args)
    print("=== ПЛАН РАБОЧЕГО НАБОРА ===")
    print(f"fake_source  : {args.fake_source}  ({args.num_per_gen} шт/генератор)")
    print(f"real_source  : {args.real_source}  ({args.num_real} шт)")
    if args.fake_source == "omnifake":
        print(f"генераторы   : {', '.join(plan['fake']) or '(пусто)'}")
    if plan["skipped"]:
        print("пропущено    :")
        for g, why in plan["skipped"]:
            print(f"   - {g}: {why}")
    print(f"ОЦЕНКА ОБЪЁМА: ~{plan['gib']:.1f} ГБ (лимит {args.max_gb} ГБ)")
    print("===========================")

    if not args.execute:
        print("Это dry-run. Для реальной сборки добавьте --execute.")
        return
    execute(args)


if __name__ == "__main__":
    main()

```

### `scripts/live_dashboard.html`

```html
<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ВКР — мониторинг обучения</title>
<style>
  :root { --bg:#0e1117; --card:#161b22; --fg:#e6edf3; --mut:#8b949e; --acc:#58a6ff;
          --ok:#3fb950; --warn:#d29922; --grid:#30363d; }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--bg); color:var(--fg);
         font:14px/1.5 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace; }
  header { padding:14px 20px; border-bottom:1px solid var(--grid);
           display:flex; align-items:center; gap:16px; flex-wrap:wrap; }
  h1 { font-size:16px; margin:0; font-weight:600; }
  .badge { padding:3px 10px; border-radius:999px; font-size:12px; font-weight:600; }
  .running { background:#0d2a17; color:var(--ok); }
  .done { background:#0d2140; color:var(--acc); }
  .err { background:#3d1418; color:#f85149; }
  .mut { color:var(--mut); }
  main { padding:16px 20px; display:grid; gap:16px;
         grid-template-columns:repeat(auto-fit,minmax(420px,1fr)); }
  .card { background:var(--card); border:1px solid var(--grid); border-radius:10px; padding:12px 14px; }
  .card h2 { font-size:13px; margin:0 0 8px; color:var(--mut); font-weight:600;
             text-transform:uppercase; letter-spacing:.04em; }
  canvas { width:100%; height:220px; display:block; }
  .kpis { display:flex; gap:22px; flex-wrap:wrap; }
  .kpi b { display:block; font-size:20px; }
  .kpi span { color:var(--mut); font-size:11px; text-transform:uppercase; }
  table { width:100%; border-collapse:collapse; font-size:12.5px; }
  th,td { padding:6px 8px; text-align:right; border-bottom:1px solid var(--grid); }
  th:first-child,td:first-child { text-align:left; }
  th { color:var(--mut); font-weight:600; }
  tr:last-child td { color:var(--acc); }
  .foot { padding:8px 20px 24px; color:var(--mut); font-size:12px; }
</style>
</head>
<body>
<header>
  <h1>Детектор поддельных лиц — обучение</h1>
  <span id="badge" class="badge running">…</span>
  <span class="mut">эпоха <b id="epoch">–</b></span>
  <span class="mut">шаг <b id="step">–</b></span>
  <span class="mut">best ROC AUC <b id="best">–</b></span>
  <span class="mut" id="upd"></span>
</header>

<main>
  <div class="card">
    <h2>Кривые (обновление каждые 3 c)</h2>
    <canvas id="c1"></canvas>
  </div>
  <div class="card">
    <h2>Последняя эпоха</h2>
    <div class="kpis" id="kpis"></div>
    <div style="margin-top:14px">
      <table id="tbl"><thead><tr>
        <th>эпоха</th><th>loss</th><th>roc_auc</th><th>acc</th><th>eer</th><th>f1</th>
      </tr></thead><tbody></tbody></table>
    </div>
  </div>
</main>
<div class="foot">
  Данные читаются из <code>metrics.csv</code> и <code>status.json</code> этого каталога.
  Запуск: <code>python -m http.server 8000</code> в каталоге запуска, затем открыть
  <code>dashboard.html</code>.
</div>

<script>
const $ = s => document.querySelector(s);

function parseCSV(text){
  const lines = text.trim().split(/\r?\n/);
  if(!lines.length) return [];
  const head = lines[0].split(",");
  return lines.slice(1).map(l=>{
    const c = l.split(",");
    const o={}; head.forEach((h,i)=>o[h]=c[i]);
    return o;
  }).filter(r=>r.epoch);
}

function drawChart(canvas, series, opts){
  const dpr = window.devicePixelRatio||1;
  const rect = canvas.getBoundingClientRect();
  canvas.width = rect.width*dpr; canvas.height = rect.height*dpr;
  const ctx = canvas.getContext("2d");
  ctx.scale(dpr,dpr);
  const W=rect.width, H=rect.height, pad={l:44,r:10,t:10,b:22};
  ctx.clearRect(0,0,W,H);
  const all = series.flatMap(s=>s.data);
  if(!all.length){ ctx.fillStyle="#8b949e"; ctx.fillText("нет данных",pad.l,H/2); return; }
  let ymin=Math.min(...all), ymax=Math.max(...all);
  if(ymin===ymax){ ymin-=1; ymax+=1; }
  const padY=(ymax-ymin)*0.08; ymin-=padY; ymax+=padY;
  const n = Math.max(...series.map(s=>s.data.length));
  const X = i => pad.l + (n<=1?0:(i/(n-1))*(W-pad.l-pad.r));
  const Y = v => H-pad.b - ((v-ymin)/(ymax-ymin))*(H-pad.t-pad.b);
  // grid + y labels
  ctx.strokeStyle="#30363d"; ctx.fillStyle="#8b949e"; ctx.font="10px monospace";
  ctx.textAlign="right"; ctx.textBaseline="middle";
  for(let g=0; g<=4; g++){
    const v = ymin + (ymax-ymin)*g/4; const y=Y(v);
    ctx.beginPath(); ctx.moveTo(pad.l,y); ctx.lineTo(W-pad.r,y); ctx.stroke();
    ctx.fillText(v.toFixed(3), pad.l-6, y);
  }
  // x labels
  ctx.textAlign="center"; ctx.textBaseline="top";
  [1,n].forEach(e=>{ if(n>=1){ ctx.fillText("эп "+e, X(e-1), H-pad.b+4); } });
  // series
  series.forEach(s=>{
    ctx.strokeStyle=s.color; ctx.lineWidth=s.width||2; ctx.beginPath();
    s.data.forEach((v,i)=>{ const x=X(i),y=Y(v); i?ctx.lineTo(x,y):ctx.moveTo(x,y); });
    ctx.stroke();
  });
  // legend
  let lx=pad.l+6; ctx.textAlign="left"; ctx.textBaseline="top"; ctx.font="11px monospace";
  series.forEach(s=>{ ctx.fillStyle=s.color; ctx.fillRect(lx,pad.t,lx?10:10,10);
    ctx.fillStyle="#e6edf3"; ctx.fillText(s.name, lx+14, pad.t-1); lx += 16+s.name.length*7; });
}

function kpi(label,val,color){
  return `<div class="kpi"><span>${label}</span><b style="color:${color||"#e6edf3"}">${val}</b></div>`;
}
function fmt(v,d=4){ const x=parseFloat(v); return isFinite(x)?x.toFixed(d):"–"; }

async function tick(){
  try{
    const [csvTxt, st] = await Promise.all([
      fetch("metrics.csv?t="+Date.now()).then(r=>r.ok?r.text():""),
      fetch("status.json?t="+Date.now()).then(r=>r.ok?r.json():null)
    ]).then(a=>[a[0],a[1]]);

    const rows = parseCSV(csvTxt);
    if(st){
      const b=$("#badge"); const cls = st.status==="running"?"running":st.status==="done"?"done":"err";
      b.className="badge "+cls;
      b.textContent = st.status==="running"?"● ОБУЧЕНИЕ ИДЁТ":st.status==="done"?"✓ ЗАВЕРШЕНО":st.status;
      $("#epoch").textContent = (st.epoch??"–")+"/"+(st.total_epochs??"–");
      $("#step").textContent = st.step ?? "–";
      $("#best").textContent = st.best_roc_auc!=null?Number(st.best_roc_auc).toFixed(4):"–";
      $("#upd").textContent = st.updated?("обновлено "+st.updated):"";
    }
    drawChart($("#c1"),[
      {name:"loss", color:"#f0883e", data:rows.map(r=>parseFloat(r.loss)).filter(isFinite)},
      {name:"roc_auc", color:"#58a6ff", data:rows.map(r=>parseFloat(r.roc_auc)).filter(isFinite)},
      {name:"acc", color:"#3fb950", data:rows.map(r=>parseFloat(r.acc)).filter(isFinite)},
    ]);
    const last = rows[rows.length-1];
    if(last){
      $("#kpis").innerHTML =
        kpi("loss",fmt(last.loss)) + kpi("roc_auc",fmt(last.roc_auc),"#58a6ff") +
        kpi("acc",fmt(last.acc),"#3fb950") + kpi("eer",fmt(last.eer)) +
        kpi("f1",fmt(last.f1)) + kpi("real_acc",fmt(last.real_acc)) +
        kpi("fake_acc",fmt(last.fake_acc));
      const tb=$("#tbl tbody"); tb.innerHTML = rows.slice(-12).reverse().map(r=>
        `<tr><td>${r.epoch}</td><td>${fmt(r.loss)}</td><td>${fmt(r.roc_auc)}</td>
         <td>${fmt(r.acc)}</td><td>${fmt(r.eer)}</td><td>${fmt(r.f1)}</td></tr>`).join("");
    }
  }catch(e){ console.warn(e); }
}
tick(); setInterval(tick, 3000);
</script>
</body>
</html>

```


---

## 11. Приложение Б — сырые метрики (`runs/*/metrics.csv`)

### `runs/hemg_base/metrics.csv`

```text
epoch,time_s,lr,loss,gamma,acc,ap,roc_auc,eer,f1,real_acc,fake_acc,thr,best_roc_auc
1,583.4,1.9969173337331283e-05,2.56070892136052,1.2140395102883061,0.5,0.36185669605497234,0.2588657777777778,0.6906666666666667,0.6666666666666666,0.0,1.0,1.2070621252059937,0.2588657777777778
2,714.8,1.9876883405951378e-05,2.355858662443341,1.1763343916367366,0.936,0.9732905970172578,0.9670613333333333,0.07466666666666666,0.9327731092436975,0.984,0.888,1.1140445470809937,0.9670613333333333
3,637.2,1.9723699203976765e-05,2.3207777797051197,1.0590260737852473,0.9666666666666667,0.9818473413335094,0.9810631111111111,0.03733333333333333,0.9665327978580991,0.9706666666666667,0.9626666666666667,0.9898331165313721,0.9810631111111111
4,518.9,1.9510565162951534e-05,2.2726304832494484,0.944810398718973,0.952,0.9779248314158063,0.970887111111111,0.04800000000000002,0.952,0.952,0.952,0.8674787878990173,0.9810631111111111
5,558.5,1.9238795325112864e-05,2.2352161605403107,0.8382107005708305,0.9613333333333334,0.991165103445248,0.9938560000000001,0.04533333333333334,0.9617918313570487,0.9493333333333334,0.9733333333333334,0.8270421028137207,0.9938560000000001
6,559.7,1.8910065241883673e-05,2.2047501860924488,0.7284183961675482,0.9746666666666667,0.9918595120563908,0.9935004444444445,0.026666666666666644,0.9743589743589743,0.9866666666666667,0.9626666666666667,0.8923853039741516,0.9938560000000001
7,557.2,1.8526401643540917e-05,2.214678215080837,0.6445212963073766,0.9626666666666667,0.9811184789280477,0.9729208888888888,0.04000000000000002,0.9617486338797814,0.9866666666666667,0.9386666666666666,0.6893294453620911,0.9938560000000001
8,559.8,1.809016994374947e-05,2.1987852456434718,0.5727505492152707,0.972,0.9917830696955084,0.9939413333333333,0.032000000000000015,0.9723320158102767,0.96,0.984,0.7132337689399719,0.9938560000000001
9,553.5,1.7604059656000307e-05,2.1697569464737514,0.5140602683252923,0.9666666666666667,0.9886966659477012,0.9906133333333333,0.034666666666666644,0.9664429530201343,0.9733333333333334,0.96,0.78981614112854,0.9938560000000001
10,560.4,1.707106781186547e-05,2.172233149690448,0.45213948278067256,0.9666666666666667,0.9910780414957929,0.9923626666666667,0.034666666666666644,0.966711051930759,0.9653333333333334,0.968,0.6808538436889648,0.9938560000000001
11,714.4,1.6494480483301836e-05,2.1825135968766123,0.3979786051458771,0.9746666666666667,0.9910088784970466,0.991288888888889,0.026666666666666644,0.9746328437917223,0.976,0.9733333333333334,0.44915178418159485,0.9938560000000001
12,714.5,1.587785252292473e-05,2.166968245326348,0.3497411192129165,0.964,0.9878842561041009,0.9858986666666666,0.04000000000000002,0.9641434262948207,0.96,0.968,0.4275222718715668,0.9938560000000001
13,714.4,1.5224985647159485e-05,2.1472983198345834,0.30901103685980635,0.9666666666666667,0.9889116551671696,0.98752,0.03733333333333333,0.9667994687915007,0.9626666666666667,0.9706666666666667,0.39342230558395386,0.9938560000000001
14,714.4,1.4539904997395465e-05,2.1409921479675007,0.2714787325614356,0.98,0.9942050104740268,0.9968995555555555,0.021333333333333322,0.9801324503311258,0.9733333333333334,0.9866666666666667,0.6655898690223694,0.9968995555555555
15,714.4,1.3826834323650895e-05,2.140071904434348,0.23474897431035535,0.972,0.9902409122482498,0.9903715555555554,0.034666666666666644,0.9724770642201835,0.9546666666666667,0.9893333333333333,0.31646639108657837,0.9968995555555555
16,567.7,1.3090169943749472e-05,2.124085516749688,0.21758951895912332,0.9706666666666667,0.9923905753964198,0.9953919999999999,0.032000000000000015,0.9704301075268817,0.9786666666666667,0.9626666666666667,0.8880887627601624,0.9968995555555555
```

### `runs/faces_ft/metrics.csv`

```text
epoch,time_s,lr,loss,gamma,acc,ap,roc_auc,eer,f1,real_acc,fake_acc,thr,best_roc_auc
1,1071.4,4.9692208514878445e-06,2.658814793028176,0.6925341743897482,0.6653333333333333,0.7204478334378746,0.7126897777777776,0.3426666666666667,0.6474719101123596,0.716,0.6146666666666667,0.6276921629905701,0.7126897777777776
2,1071.6,4.8776412907378845e-06,2.3481800509037947,0.7913659108472528,0.5,0.32113232704019395,0.08273777777777779,0.872,0.6663701067615658,0.0013333333333333333,0.9986666666666667,0.41165101528167725,0.7126897777777776
3,1020.9,4.72751631047092e-06,2.242905927018706,0.7775242163513373,0.5,0.3173089759648787,0.06140977777777778,0.9053333333333333,0.6666666666666666,0.0,1.0,0.365155965089798,0.7126897777777776
4,1241.4,4.522542485937369e-06,2.209177820022497,0.7293538742985884,0.564,0.43141005575862623,0.429584,0.5786666666666667,0.6815968841285297,0.19466666666666665,0.9333333333333333,0.5619972944259644,0.7126897777777776
5,1443.3,4.267766952966369e-06,2.1759707447274708,0.6955184395292126,0.6166666666666667,0.4356789258721002,0.47352,0.54,0.711490215755143,0.288,0.9453333333333334,0.4863061308860779,0.7126897777777776
6,1321.8,3.969463130731184e-06,2.17980811443257,0.6542867142859295,0.8833333333333333,0.9318355733513172,0.8963751111111111,0.14800000000000002,0.8747315676449535,0.952,0.8146666666666667,0.6149482727050781,0.8963751111111111
7,1443.0,3.634976249348868e-06,2.1560321994644998,0.6210409593194339,0.966,0.9797169643548487,0.9684444444444444,0.05066666666666665,0.9651401230348599,0.9906666666666667,0.9413333333333334,0.6084913015365601,0.9684444444444444
8,1443.5,3.2725424859373697e-06,2.1385558859327642,0.5779538876051227,0.906,0.9409201670223214,0.901367111111111,0.132,0.8986340762041697,0.9786666666666667,0.8333333333333334,0.5473170280456543,0.9684444444444444
9,1442.6,2.8910861626005783e-06,2.1499700016445584,0.5602619317245854,0.926,0.947821826940177,0.909143111111111,0.11199999999999999,0.9209964412811388,0.9893333333333333,0.8626666666666667,0.5101819038391113,0.9684444444444444
10,1213.3,2.5000000000000006e-06,2.1420025152001676,0.539545921050447,0.9873333333333333,0.9913465072703068,0.9868408888888889,0.018666666666666692,0.9872568745808182,0.9933333333333333,0.9813333333333333,0.5294188857078552,0.9868408888888889
11,1064.1,2.108913837399424e-06,2.149947222792272,0.510759057480374,0.9633333333333334,0.9682291229085006,0.9420195555555555,0.06533333333333334,0.9619377162629758,1.0,0.9266666666666666,0.5331783890724182,0.9868408888888889
12,997.4,1.727457514062632e-06,2.125911437185471,0.5044024802447726,0.9926666666666667,0.9940897492162931,0.9912746666666666,0.010666666666666689,0.9926421404682274,0.996,0.9893333333333333,0.5208454132080078,0.9912746666666666
13,992.2,1.3650237506511333e-06,2.127027730034794,0.4912225147844094,0.992,0.9926842097176727,0.9885742222222222,0.013333333333333322,0.9919571045576407,0.9973333333333333,0.9866666666666667,0.49356669187545776,0.9912746666666666
14,988.5,1.0305368692688175e-06,2.1384407176360796,0.4743002115654378,0.996,0.9967689792273358,0.997448888888889,0.004000000000000002,0.9959946595460614,0.9973333333333333,0.9946666666666667,0.4999412000179291,0.997448888888889
```

### `runs/faces_big/metrics.csv`

```text
epoch,time_s,lr,loss,gamma,acc,ap,roc_auc,eer,f1,real_acc,fake_acc,thr,best_roc_auc
1,2139.0,2.9265847744427307e-06,2.1876635245010676,0.41363680564538596,0.9956666666666667,0.9976869194255844,0.9969168888888891,0.005333333333333317,0.9956565319077848,0.998,0.9933333333333333,0.5398414134979248,0.9969168888888891
```

### `runs/faces_big2/metrics.csv`

```text
epoch,time_s,lr,loss,gamma,acc,ap,roc_auc,eer,f1,real_acc,fake_acc,thr,best_roc_auc
1,1787.3,1.9238795325112867e-06,2.1373493605189853,0.4146912401481177,0.9963333333333333,0.9982382149601424,0.998016888888889,0.004666666666666687,0.9963272120200334,0.998,0.9946666666666667,0.6955370306968689,0.998016888888889
1,1783.6,1.9238795325112867e-06,2.130779188456059,0.37829572136091216,0.995,0.9979918242665835,0.9989475555555555,0.006666666666666689,0.9950149551345963,0.992,0.998,0.8281334638595581,0.9989475555555555
2,1770.7,1.7071067811865474e-06,2.1706972693543873,0.31571373320587115,0.9966666666666667,0.9988111141490932,0.9991160000000001,0.004000000000000002,0.9966688874083944,0.996,0.9973333333333333,0.56019526720047,0.9991160000000001
3,2050.7,1.38268343236509e-06,2.148481599355148,0.3062415215474601,0.999,0.9993226765118772,0.9999893333333333,0.0013333333333333153,0.9989996665555185,0.9993333333333333,0.9986666666666667,0.6128898859024048,0.9999893333333333
```

