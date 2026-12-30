#!/usr/bin/env bash
# Оценка обученной модели.
set -e
CKPT="${1:-outputs/best.pt}"
python src/eval_detection.py --config configs/config.yaml --ckpt "$CKPT"
