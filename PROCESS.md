# Описание процесса (workflow)

Полный воспроизводимый пайплайн ВКР: от данных до отчёта. Все команды — из каталога `project/`.

## 0. Окружение
- Python 3.12 + PyTorch 2.5.1+cu121 (берётся из существующего venv), плюс локально установленные
  `timm/huggingface_hub/safetensors/tensorboard/pyarrow/thop` в `.pylibs`.
- `scripts/env.sh` выставляет `PYTHONPATH` (`.pylibs` + venv с torch), `PYTORCH_CUDA_ALLOC_CONF`,
  `HF_HUB_DISABLE_XET=1` (иначе HF-загрузки зависают).
```bash
source scripts/env.sh
```

## 1. Данные
1. **Арт-домен (для warm-start):** `data_hemg` — `scripts/fetch_hemg.py` (Hemg AI-vs-Real, parquet).
2. **Лица (основной):** RajuFace-140k — скачиваются parquet-шарды (train×6, test×2) в `.hf_cache/raju/data`.
3. **Сборка с дедупом и официальными сплитами:** `scripts/build_dataset.py`
   (train/val — из train-шардов, test — из test-шардов; дедуп по md5; train читается первым).
   → `data_full/` (train 20k/класс, val 2k/класс, test 5k/класс).
4. **Контроль утечки:** `scripts/check_leakage.py` (пересечение train∩test по md5).
5. **Кросс-генераторный тест:** `scripts/fetch_crossgen.py` (CelebA-real, StyleGAN2)
   и `scripts/assemble_cross.py` (диффузия text2img, faceswap insight из OpenRL/DeepFakeFace).
   → `data_cross/` (real CelebA + 3 невиданных генератора).
6. **Кросс-генераторное обучение (leave-one-generator-out):** `scripts/build_xgen.py`
   → `data_xgen/` (train: real{RajuFace,CelebA} + fake{RajuFace-GAN,StyleGAN2};
   test: fake{диффузия,faceswap} — невиданные). Изображения — симлинками.

## 2. Обучение (`scripts/train_local.py`)
Единый скрипт: модель (двухпутевой ConvNeXt + MLP-embedding), лоссы (SupCon + sphere-center),
явные сплиты из манифеста, центр — отдельная группа параметров (LR×20), `last.pt` каждую эпоху,
resume, мониторинг (TensorBoard + HTML-панель + `metrics.csv`/`status.json`).
```bash
# основной прогон (warm-start на лицах)
python3 scripts/train_local.py --root data_full --init_ckpt runs/hemg_base/best.pt \
  --image_size 160 --epochs 12 --lr 5e-6 --center_lr_mult 20 --patience 4 \
  --limit_per_class 8000 --num_workers 2 --name faces_v2
# ablation: старт с ImageNet (без Hemg)
python3 scripts/train_local.py --root data_full --image_size 160 --epochs 10 \
  --lr 5e-6 --center_lr_mult 20 --patience 4 --limit_per_class 8000 --name faces_inet
# кросс-генераторное обучение
python3 scripts/train_local.py --root data_xgen --init_ckpt runs/hemg_base/best.pt \
  --image_size 160 --epochs 14 --lr 5e-6 --center_lr_mult 20 --limit_per_class 0 --name faces_xgen
```
Мониторинг: TensorBoard `:6006`, HTML-панель `runs/<run>/dashboard.html` на `:8000`, лог `runs/<run>/train.log`.

## 3. Оценка (честный протокол)
- `scripts/eval_protocol.py` — порог/γ из **val** → применение к **test**; threshold-free (AUC/AP/EER);
  робастность (JPEG/resize/blur); TPR@FPR=1% и bootstrap-CI.
- `scripts/crossgen_eval.py` — по каждому генератору: sem / freq / ens (порог из val `data_full`).

## 4. Частотная ветвь и ансамбль
- `scripts/train_freq2.py` + `scripts/freq2.py` — дескриптор (high-pass + log|DCT| + log|FFT| + радиальный),
  CNN с 4×4-пулингом, поканальная нормировка.
- `scripts/stack_eval.py` — стекинг sem+freq (логистическая регрессия на val).

## 5. Бейзлайны
- `scripts/linear_probe.py` — замороженный ConvNeXt + логистическая регрессия.
- `scripts/train_bce.py` — ConvNeXt + CE (2 класса).
- `scripts/compute_cost.py` — параметры/FLOPs/VRAM/время инференса.

## 6. Диагностика
- `scripts/overfit_checks.py` — train/val/test, kNN/linear-probe, near-dup, label-shuffle, метаданные-shortcut.
- `scripts/control_freq.py` — контроль «источник vs синтетичность» для частотной ветви.

## 7. Отчёт
```bash
python3 scripts/make_figures.py     # figures/*.png (числа — из results.json)
python3 scripts/make_arch.py        # схемы архитектуры
python3 scripts/append_code.py ОТЧЁТ_предварительный.md   # приложение с кодом
python3 scripts/md_to_docx.py ОТЧЁТ_предварительный.md ОТЧЁТ_предварительный.docx
soffice --headless --convert-to pdf --outdir . ОТЧЁТ_предварительный.docx
```

## Запуски (runs/)
| run | данные | init | назначение |
|---|---|---|---|
| `synth_live` | data_synth | — | дымовой прогон пайплайна |
| `hemg_base` | data_hemg | ImageNet | baseline на арт-домене |
| `faces_ft` | data_faces (старый) | hemg_base | ранняя версия (пересекающиеся данные) |
| `faces_v2` | data_full | hemg_base | **основная модель** (warm-start) |
| `faces_inet` | data_full | ImageNet | ablation warm-start |
| `faces_xgen` | data_xgen | hemg_base | **кросс-генераторное обучение** |
| `bce_tiny` | data_full | ImageNet | бейзлайн CE |

## Чекпоинты
Файлы `.pt` (~110 МБ) превышают лимит GitHub, поэтому опубликованы в **Releases** (см. README).
