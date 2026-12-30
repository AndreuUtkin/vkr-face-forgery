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
