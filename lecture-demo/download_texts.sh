#!/bin/bash
# Скачивает тексты четырёх авторов с az.lib.ru в raw/ (перекодировка cp1251 -> utf-8).
# Нужно, только если хотите заново собрать корпус: ./run.sh scripts/prep_corpus.py
# Список страниц — PAGES в scripts/prep_corpus.py; probe_dost_text_0060 — начало
# «Преступления и наказания», только для пробы «удивления» (в корпус не входит).
# Сайт иногда обрывает загрузку на середине — скрипт повторяет, пока страница не скачается.
cd "$(dirname "$0")"
mkdir -p raw
declare -A DIR=([dost]=d/dostoewskij_f_m [push]=p/pushkin_a_s [tols]=t/tolstoj_lew_nikolaewich [chek]=c/chehow_a_p)
pages=$(grep -oE '\("(dost|push|tols|chek)_text_[^"]+"' scripts/prep_corpus.py | tr -d '("')
for f in $pages probe_dost_text_0060; do
  [ -s raw/$f.html ] && continue
  a=${f#probe_}; a=${a%%_*}; page=${f#*${a}_}
  url="http://az.lib.ru/${DIR[$a]}/$page.shtml"
  ok=0
  for try in 1 2 3 4 5 6 7 8; do
    curl -s -o raw/$f.cp1251 "$url"
    if grep -qi "</html>" raw/$f.cp1251; then ok=1; break; fi
    echo "$f: оборвалось, попытка $try"; sleep 3
  done
  [ $ok = 1 ] || { echo "$f: не скачалось ($url) — попробуйте позже"; exit 1; }
  iconv -f cp1251 -t utf-8 raw/$f.cp1251 > raw/$f.html && echo "$f: готово"
done
