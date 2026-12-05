"""Абзац Достоевского -> одна строка-ситуация (судья gemma4:31b в ollama, temperature 0).
Нужны: все det (детектор: нейросеть пишет по ситуациям тех же абзацев), все eval,
800 случайных rl (промпты GRPO). Дозаписывает data/situations.jsonl (можно перезапускать).
Запуск (ollama запущена): ./run.sh scripts/situations.py"""
import json, os, random, re, time, requests
from concurrent.futures import ThreadPoolExecutor
from common import load_jsonl

URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/") + "/api/chat"
JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "gemma4:31b")  # любая модель из `ollama list`
PROMPT = ("Перескажи ситуацию из этого фрагмента прозы ОДНОЙ короткой строкой (до 15 слов), "
          "как завязку для писателя. Без имён персонажей (заменяй на роли: «студент», «чиновник», "
          "«молодая женщина»), без названий произведений, без цитат из текста. "
          "Пример: «должник ночью идёт к старухе-процентщице». Выведи только эту строку.\n\nФрагмент:\n{t}")
N_RL = 800
OUT = "data/situations.jsonl"

paras = load_jsonl("data/paragraphs.jsonl")
rl = [p for p in paras if p["split"] == "rl"]
rl_ids = {p["id"] for p in random.Random(1).sample(rl, N_RL)}
need = [p for p in paras if p["split"] in ("det", "eval") or p["id"] in rl_ids]
done = {r["id"] for r in load_jsonl(OUT)} if os.path.exists(OUT) else set()
todo = [p for p in need if p["id"] not in done]
print(f"need {len(need)}, done {len(done)}, todo {len(todo)}", flush=True)


def ask(p):
    r = requests.post(URL, json={"model": JUDGE_MODEL, "stream": False, "think": False,
                                 "options": {"temperature": 0},
                                 "messages": [{"role": "user", "content": PROMPT.format(t=p["text"])}]},
                      timeout=600)
    s = r.json()["message"]["content"].strip().splitlines()[0].strip().strip("«»\"").strip()
    return {"id": p["id"], "split": p["split"], "work": p["work"], "situation": s}


t0 = time.time()
with open(OUT, "a", encoding="utf-8") as f, ThreadPoolExecutor(int(os.environ.get("THREADS", 4))) as ex:
    for i, row in enumerate(ex.map(ask, todo)):
        f.write(json.dumps(row, ensure_ascii=False) + "\n"); f.flush()
        if i % 50 == 0:
            print(i, f"{time.time() - t0:.0f}s", row["situation"], flush=True)
print(f"situations time {time.time() - t0:.0f}s for {len(todo)}", flush=True)
