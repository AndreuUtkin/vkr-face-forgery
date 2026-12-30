#!/usr/bin/env bash
# Остановка всех сервисов мониторинга/обучения.
set -euo pipefail
for s in vkr_train vkr_tb vkr_web vkr_watch hemg_web hemg_train; do
  tmux kill-session -t "$s" 2>/dev/null && echo "остановлено: $s" || true
done
