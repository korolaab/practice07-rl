#!/bin/bash
# Этап 1: обычная Gemma 4 E2B пишет абзацы по ситуациям, обучается детектор 1.
# RTX 4090: ~5 минут (плюс один раз скачивание модели — несколько гигабайт).
# Если на той же видеокарте в Docker работает ollama, задайте имя её контейнера —
# скрипт остановит его на время обучения: OLLAMA_CONTAINER=ollama ./stage1.sh
cd "$(dirname "$0")" && mkdir -p logs
if [ -n "$OLLAMA_CONTAINER" ]; then
  docker stop "$OLLAMA_CONTAINER"
  trap 'docker start "$OLLAMA_CONTAINER"' ERR   # при сбое — вернуть ollama
fi
set -e
echo "тексты генератора -> logs/gen_base.log"
./run.sh scripts/gen_base.py > logs/gen_base.log 2>&1
echo "детектор 1 -> logs/detector_r1.log"
./run.sh scripts/train_detector.py --out data/detector_r1.joblib > logs/detector_r1.log 2>&1
echo "ЭТАП 1 ГОТОВ"
