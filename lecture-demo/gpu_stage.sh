#!/bin/bash
# GPU-этап демо: генераторы A и B пишут фейки, обе модели считают «удивление».
# RTX 4090: ~10 минут плюс скачивание моделей (ruGPT-3 small и Gemma 4 E4B, ~16 ГБ).
# Gemma 4 E4B в bf16 занимает 16,5 ГиБ — нужна видеокарта на 24 ГБ.
# Если на той же видеокарте в Docker работает ollama: OLLAMA_CONTAINER=ollama ./gpu_stage.sh —
# контейнер остановится на время этапа и запустится обратно, даже если этап упадёт.
cd "$(dirname "$0")" && mkdir -p logs
if [ -n "$OLLAMA_CONTAINER" ]; then
  docker stop "$OLLAMA_CONTAINER"
  trap 'docker start "$OLLAMA_CONTAINER" >/dev/null' EXIT
fi
set -e
echo "генератор A -> logs/gen_a.log";       ./run.sh scripts/gen_a.py      > logs/gen_a.log 2>&1
echo "генератор B -> logs/gen_b.log";       ./run.sh scripts/gen_b.py      > logs/gen_b.log 2>&1
echo "удивление -> logs/perplexity.log";    ./run.sh scripts/perplexity.py > logs/perplexity.log 2>&1
echo "GPU-ЭТАП ГОТОВ"
