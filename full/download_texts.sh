#!/bin/bash
# Скачивает пять произведений Достоевского с az.lib.ru в data/raw (перекодировка cp1251 -> utf-8).
# Нужно, только если хотите заново собрать корпус: ./run.sh scripts/prep_data.py
# Сайт иногда обрывает загрузку на середине — скрипт повторяет, пока страница не скачается целиком.
cd "$(dirname "$0")"
mkdir -p data/raw && cd data/raw
for t in 0010 0050 0060 0230 0290; do
  ok=0
  for try in 1 2 3 4 5 6 7 8; do
    curl -s -o text_$t.html "http://az.lib.ru/d/dostoewskij_f_m/text_$t.shtml"
    if grep -qi "</html>" text_$t.html; then ok=1; break; fi
    echo "text_$t: оборвалось, попытка $try"; sleep 3
  done
  [ $ok = 1 ] || { echo "text_$t: не скачалось — попробуйте позже"; exit 1; }
  iconv -f cp1251 -t utf-8 text_$t.html > text_$t.utf8.html
  echo "text_$t: $(wc -c < text_$t.utf8.html) байт"
done
