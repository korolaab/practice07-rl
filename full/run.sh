#!/bin/bash
# Запускает любой скрипт внутри Docker-образа practice07-rl:
#   ./run.sh scripts/grpo.py [аргументы]
# Каталог full/ подключается в контейнер как /work (рабочий каталог), модели
# скачиваются в full/hf_cache. Настройки передаются переменными окружения:
#   MIN_WORDS=60 MAX_STEPS=200 OUT=outputs_r1 TAG=r1 ./run.sh scripts/grpo.py
cd "$(dirname "$0")"
docker run --rm --gpus all --network host --ipc=host -v "$PWD":/work -w /work \
  -e HF_HOME=/work/hf_cache -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e MAX_STEPS -e TIME_BUDGET_MIN -e DETECTOR -e OUT -e TAG -e INIT_ADAPTER -e N_RL_TEXTS \
  -e MIN_WORDS -e GRAD_CKPT -e OLLAMA_URL -e JUDGE_MODEL -e THREADS \
  "${IMAGE:-practice07-rl}" python "$@"
