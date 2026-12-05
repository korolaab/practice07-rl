#!/bin/bash
# Этап 3 (необязательный): модель-судья через ollama ставит оценки смысла и стиля,
# metrics.py собирает итоговую таблицу data/final_table.md.
# Нужна запущенная ollama с моделью судьи (по умолчанию gemma4:31b, ~20 ГБ):
#   JUDGE_MODEL=gemma4:31b OLLAMA_URL=http://127.0.0.1:11434 ./stage3_judge.sh
# Если ollama в Docker и была остановлена этапами 1–2: OLLAMA_CONTAINER=ollama ./stage3_judge.sh
cd "$(dirname "$0")" && mkdir -p logs
[ -n "$OLLAMA_CONTAINER" ] && docker start "$OLLAMA_CONTAINER"
URL=${OLLAMA_URL:-http://127.0.0.1:11434}
for i in $(seq 60); do curl -sf "$URL/api/version" >/dev/null && break; sleep 3; done
curl -sf "$URL/api/version" >/dev/null || { echo "ollama не отвечает по адресу $URL"; exit 1; }
set -e
echo "судья -> logs/judge.log"
./run.sh scripts/judge.py > logs/judge.log 2>&1
./run.sh scripts/metrics.py > logs/metrics.log 2>&1
echo "ЭТАП 3 ГОТОВ: data/final_table.md"
