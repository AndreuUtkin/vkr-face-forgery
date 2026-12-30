#!/usr/bin/env bash
# Обучение baseline (semantic) на подмножестве OmniFake.
set -e
python src/train.py --config configs/config.yaml
