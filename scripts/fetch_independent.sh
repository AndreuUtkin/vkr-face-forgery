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
