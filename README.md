# ВКР: обнаружение поддельных изображений лица

Код и материалы к выпускной квалификационной работе
«Модель и алгоритмы обнаружения поддельных изображений лица»
(НГТУ им. Р.Е. Алексеева, каф. ВСТ; направление 09.04.01).

## Идея
Собственная реализация парадигмы **OmniDFA** (arXiv:2509.25682), специализированная на лицах:
двухпутевой ConvNeXt + Metric-Learning (SupCon + sphere-center, детекция по угловому расстоянию
до центра реальных) + **частотная ветвь** (FFT/DCT) и ансамблирование.
Прямое сравнение с оригиналом OmniDFA на OmniFake не проводилось.

## Что в репозитории
- `scripts/` — практическая обвязка:
  - `train_local.py` — обучение (+ мониторинг, явные сплиты, отдельный LR центра, resume);
  - `train_manifest.py` — модель/лоссы/метрики (база для train_local);
  - `build_dataset.py`, `check_leakage.py` — сборка датасета (дедуп по md5, официальные сплиты);
  - `eval_protocol.py` — честная оценка (порог из val → test, робастность, TPR@FPR, bootstrap-CI);
  - `crossgen_eval.py`, `fetch_crossgen.py` — кросс-генераторный/кросс-доменный тест;
  - `train_freq2.py`, `freq2.py`, `stack_eval.py` — частотная ветвь и ансамбль;
  - `linear_probe.py`, `train_bce.py` — бейзлайны; `compute_cost.py`, `overfit_checks.py` — диагностика;
  - `make_figures.py`, `make_arch.py`, `md_to_docx.py`, `append_code.py` — отчёт (PNG/MD/DOCX).
- `src/` — «чистый» каркас (config-driven).
- `figures/` — рисунки, `results.json` — сводка метрик, `ОТЧЁТ_предварительный.*` — отчёт.

> Данные (`data_*`), кэш моделей (`.hf_cache`), чекпоинты (`runs/*.pt`) и локальные пакеты
> (`.pylibs`) **исключены** из репозитория (см. `.gitignore`).

## Быстрый старт
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch torchvision timm scikit-learn pyarrow pandas pillow matplotlib pyyaml \
            huggingface_hub safetensors thop tensorboard
# данные: собрать подмножество RajuFace (см. build_dataset.py / fetch_crossgen.py)
python3 scripts/build_dataset.py --parquet_dir .hf_cache/raju/data --out data_full
# обучение + мониторинг (TensorBoard :6006, HTML-панель :8000)
python3 scripts/train_local.py --root data_full --image_size 160 --epochs 12 \
    --lr 5e-6 --center_lr_mult 20 --limit_per_class 8000 --name faces
# честная оценка
python3 scripts/eval_protocol.py --ckpt runs/faces/best.pt --root data_full --robustness
```

## Ключевые результаты (честный протокол: порог из val → test)
| Метод | test AUC | ACC |
|---|---|---|
| Перенос арт-домена (Hemg) на лица | 0.371 | 0.499 |
| Линейный зонд (frozen ConvNeXt) | 0.9646 | 0.9017 |
| Наш метод (дообучение на лицах) | 0.9999 | 0.9946 |

Отрицательный результат: ансамбль с частотной ветвью (в текущей реализации) прироста не даёт.
Ограничение: одногенераторный датасет (RajuFace); кросс-генераторная генерализация проверяется
(`crossgen_eval.py`).

## Отчёт
- `ОТЧЁТ_предварительный.md` — исходник (теория, метод, эксперименты, рисунки, код);
- `ОТЧЁТ_предварительный.docx` / `.pdf` — собранные версии.

## Описание процесса
Полный воспроизводимый пайплайн (данные → обучение → оценка → отчёт) — в [`PROCESS.md`](PROCESS.md).

## Чекпоинты
Файлы моделей (`.pt`, ~110 МБ) превышают лимит GitHub и выложены в **Releases** этого репозитория
(см. раздел Releases на странице репо). Включают: `faces_v2` (основная модель), `faces_inet`
(ablation warm-start), `faces_xgen` (кросс-генераторное обучение), `hemg_base` (baseline), `freq2v2`
(частотная ветвь).

Лицензия: учебный проект (НГТУ).
