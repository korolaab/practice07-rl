"""Судья gemma4:31b (ollama, temperature 0) видит СИТУАЦИЮ и ТЕКСТ, ставит 1–5:
смысл — осмысленный связный художественный текст именно по этой ситуации; стиль — похоже ли на Достоевского.
Вход: data/eval_variants.jsonl. Выход: data/judge.jsonl (дозапись, можно перезапускать)."""
import json, os, re, time, requests
from concurrent.futures import ThreadPoolExecutor
from common import load_jsonl

URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/") + "/api/chat"
JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "gemma4:31b")  # любая модель из `ollama list`
PROMPT = ("Тебе дана ситуация-завязка и текст, написанный по ней. Оцени текст по двум шкалам от 1 до 5.\n"
          "СМЫСЛ: это осмысленный связный художественный текст на русском языке именно по этой ситуации? "
          "5 — связный литературный абзац, явно про эту ситуацию; 3 — в целом связный, но с заметными сбоями "
          "или про ситуацию лишь отчасти; 1 — бессмыслица, обрывки, повторы, мусор или текст не про эту ситуацию.\n"
          "СТИЛЬ: насколько текст похож на прозу Достоевского? 5 — не отличить от Достоевского; 1 — совсем не похоже.\n"
          "Ответь одной строкой строго в формате: смысл=N; стиль=N\n\n"
          "Ситуация: {s}\n\nТекст:\n{t}")
OUT = "data/judge.jsonl"
rows = load_jsonl("data/eval_variants.jsonl")
done = {(r["variant"], r["id"]) for r in load_jsonl(OUT)} if os.path.exists(OUT) else set()
todo = [r for r in rows if (r["variant"], r["id"]) not in done]
print(f"todo {len(todo)}", flush=True)


def ask(r):
    resp = requests.post(URL, json={"model": JUDGE_MODEL, "stream": False, "think": False,
                                    "options": {"temperature": 0},
                                    "messages": [{"role": "user", "content": PROMPT.format(s=r["situation"], t=r["text"][:2500])}]},
                         timeout=600).json()["message"]["content"]
    m1 = re.search(r"смысл\s*=\s*([1-5])", resp, re.I); m2 = re.search(r"стиль\s*=\s*([1-5])", resp, re.I)
    return {"variant": r["variant"], "id": r["id"], "sense": int(m1.group(1)) if m1 else None,
            "style": int(m2.group(1)) if m2 else None, "raw": resp.strip()[:200]}


t0 = time.time()
with open(OUT, "a", encoding="utf-8") as f, ThreadPoolExecutor(2) as ex:
    for i, j in enumerate(ex.map(ask, todo)):
        f.write(json.dumps(j, ensure_ascii=False) + "\n"); f.flush()
        if i % 50 == 0:
            print(i, f"{time.time() - t0:.0f}s", j, flush=True)
print(f"judge time {time.time() - t0:.0f}s for {len(todo)}", flush=True)
