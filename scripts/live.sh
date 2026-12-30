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
