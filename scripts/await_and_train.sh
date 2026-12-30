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
