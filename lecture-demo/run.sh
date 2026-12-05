#!/bin/bash
# Запуск скрипта демо в контейнере: ./run.sh scripts/<имя>.py [аргументы]
# Папка lecture-demo/ видна в контейнере как /work. Модели скачиваются в hf_cache/.
# CPU=1 — без видеокарты (так считается next_token.py, ~2 мин).
cd "$(dirname "$0")"
gpu="--gpus all"; [ -n "$CPU" ] && gpu=""
docker run --rm $gpu --network host --ipc=host -v "$PWD":/work -w /work \
  -e HF_HOME=/work/hf_cache -e PYTHONPATH=/work/scripts \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e OLLAMA_URL -e JUDGE_MODEL -e OMP_NUM_THREADS \
  "${IMAGE:-lecture07-demo}" python "$@"
