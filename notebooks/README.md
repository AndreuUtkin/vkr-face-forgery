# Colab: первые шаги

Данные и веса на Colab не лежат в репозитории. Ниже — порядок действий.

## 1. Установка

```bash
pip install -r requirements.txt
```

## 2. Проверка окружения

```bash
python -c "import torch, timm; print(torch.__version__, torch.cuda.is_available(), timm.__version__)"
```

## 3. Датасет (подмножество OmniFake)

Полный датасет — 2,34 млн картинок; на Colab качаем/берём подмножество.

Вариант A (быстро, для отладки пайплайна): взять 1–2 генератора + real.
Вариант B: `huggingface-cli download MoeNew/OmniFake` нужных папок.

Структура каталога (см. `configs/config.yaml`):

```
OmniFake/
├── train/{real, <Generator>...}/*.jpg
└── val/{real, <Generator>...}/*.jpg
```

## 4. Baseline OmniDFA (reference)

Веса: `huggingface.co/MoeNew/OmniDFA`, код: `github.com/teheperinko541/OmniDFA`.
Используются для получения эталонных цифр на выбранном подмножестве/бенчмарках.

## 5. Обучение и оценка

```bash
python src/train.py --config configs/config.yaml
python src/eval_detection.py --config configs/config.yaml --ckpt outputs/best.pt
```

## 6. Бенчмарки (после baseline)

GenImage, Chameleon (OOD) и лицевые: FF++, Celeb-DF. Добавляются как отдельные
test-наборы через `--split`/`--fake_file_path` (добавим скрипт по мере надобности).
