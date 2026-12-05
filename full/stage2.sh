#!/bin/bash
# Этап 2: обучение с наградой.
#   раунд 1 — генератор учится нравиться детектору 1 (тексты короче 60 слов получают 0);
#   детектор 2 — доучивается на текстах генератора после раунда 1;
#   раунд 2 — генератор продолжает учиться, теперь против детектора 2;
#   score.py — доли «человек» на 100 отложенных ситуациях.
# RTX 4090: ~55 минут. Ход обучения: tail -f logs/grpo_r1.log
cd "$(dirname "$0")" && mkdir -p logs
if [ -n "$OLLAMA_CONTAINER" ]; then
  docker stop "$OLLAMA_CONTAINER"
  trap 'docker start "$OLLAMA_CONTAINER"' ERR
fi
set -e
export MIN_WORDS=${MIN_WORDS:-60}
# gradient checkpointing Unsloth на длинных ответах падал с CheckpointError — выключен
export GRAD_CKPT=${GRAD_CKPT:-0}
echo "раунд 1 -> logs/grpo_r1.log"
MAX_STEPS=${R1_STEPS:-200} TIME_BUDGET_MIN=${R1_BUDGET:-45} OUT=outputs_r1 TAG=r1 DETECTOR=data/detector_r1.joblib \
  ./run.sh scripts/grpo.py > logs/grpo_r1.log 2>&1
OUT=outputs_r1 ./run.sh scripts/report.py > logs/report_r1.log 2>&1
echo "детектор 2 -> logs/detector_r2.log"
./run.sh scripts/train_detector.py --extra data/rl_after_r1.jsonl --out data/detector_r2.joblib > logs/detector_r2.log 2>&1
R2="MAX_STEPS=${R2_STEPS:-150} TIME_BUDGET_MIN=${R2_BUDGET:-25} OUT=outputs_r2 TAG=r2 DETECTOR=data/detector_r2.joblib"
echo "раунд 2 -> logs/grpo_r2.log"
# раунд 2 продолжает адаптер раунда 1 (идея GAN); если не получилось — свежий LoRA
env $R2 INIT_ADAPTER=outputs_r1/lora_adapter ./run.sh scripts/grpo.py > logs/grpo_r2.log 2>&1 || \
  env $R2 ./run.sh scripts/grpo.py > logs/grpo_r2_fresh.log 2>&1
OUT=outputs_r2 ./run.sh scripts/report.py > logs/report_r2.log 2>&1
./run.sh scripts/score.py > logs/score.log 2>&1
echo "ЭТАП 2 ГОТОВ: logs/score.log, outputs_r1/reward.png, outputs_r2/reward.png"
