"""LLM как судья: спрашиваем большую модель «это Достоевский или нейросеть?»
и меряем её на отложенной части, как любую модель; рядом — наш TF-IDF детектор на тех же текстах.

Набор: отложенные блоки Достоевского (проза и письма): 60 настоящих абзацев + 60 фейков
(30 генератора A, 30 генератора B; фейки — с начал ДРУГИХ абзацев, чтобы в наборе не было пар
с одинаковым началом). Форма — norm (одна орфография, 600 символов).
Судья — gemma4:31b в ollama (другая — через JUDGE_MODEL), temperature 0, без «размышлений».
Детектор — TF-IDF + логрег, обучен на train-блоках всех авторов, оба генератора (norm).
Выход: results/judge.json.  Запуск (ollama запущена):
  ./run.sh scripts/judge.py   (адрес ollama — OLLAMA_URL, по умолчанию http://127.0.0.1:11434)"""
import json, os, random, re, time
import numpy as np
import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from common_l07 import load_jsonl
from detector import TOKEN

MODEL = os.environ.get("JUDGE_MODEL", "gemma4:31b")
URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/") + "/api/chat"
PROMPT = ("Перед тобой отрывок (около 600 символов, обрезан на полуслове). Либо это настоящий текст "
          "Ф. М. Достоевского (из романа или письма), либо продолжение, которое нейросеть сгенерировала "
          "по первым строкам настоящего абзаца Достоевского. Кто написал этот отрывок? "
          "Ответь одним словом: «Достоевский» или «нейросеть».\n\nОтрывок:\n{text}")

rows = load_jsonl("data/demo_texts.jsonl")
rng = random.Random(1)
dost_te = [r for r in rows if r["author"] == "Достоевский" and r["split"] == "test"]
ids = sorted({r["id"] for r in dost_te}); rng.shuffle(ids)
h_ids, a_ids, b_ids = ids[:60], ids[60:90], ids[90:120]
by = {(r["id"], r["src"]): r for r in dost_te}
test = [by[(i, "человек")] for i in h_ids] + [by[(i, "A")] for i in a_ids] + [by[(i, "B")] for i in b_ids]

# TF-IDF на тех же текстах
tr = [r for r in rows if r["split"] == "train"]
v = TfidfVectorizer(lowercase=True, token_pattern=TOKEN, min_df=2, sublinear_tf=True)
m = LogisticRegression(max_iter=5000).fit(v.fit_transform([r["norm"] for r in tr]), [r["y"] for r in tr])
p_tfidf = m.predict(v.transform([r["norm"] for r in test]))

t0, out = time.time(), []
for r, pt in zip(test, p_tfidf):
    body = {"model": MODEL, "stream": False, "think": False, "keep_alive": "2m",
            "options": {"temperature": 0, "num_predict": 20},
            "messages": [{"role": "user", "content": PROMPT.format(text=r["norm"])}]}
    for attempt in range(3):
        try:
            ans = requests.post(URL, json=body, timeout=300).json()["message"]["content"]; break
        except Exception as e:
            ans = f"ERROR {e}"; time.sleep(10)
    a = ans.lower()
    pred = 1 if "нейросет" in a else (0 if "достоевск" in a else -1)
    out.append({"id": r["id"], "src": r["src"], "y": r["y"], "answer": ans.strip()[:80], "pred_llm": pred,
                "pred_tfidf": int(pt)})
    print(len(out), r["src"], repr(ans.strip()[:40]), flush=True)
y = np.array([o["y"] for o in out]); pl = np.array([o["pred_llm"] for o in out]); ptf = np.array([o["pred_tfidf"] for o in out])
res = {"model": MODEL, "n": len(out), "n_human": int((y == 0).sum()), "n_ai": int((y == 1).sum()),
       "seconds": round(time.time() - t0),
       "llm": {"acc": round(float((pl == y).mean()), 4), "unparsed": int((pl == -1).sum()),
               "said_dostoevsky": int((pl == 0).sum()), "said_ai": int((pl == 1).sum()),
               "human_correct": int(((pl == 0) & (y == 0)).sum()), "ai_correct": int(((pl == 1) & (y == 1)).sum()),
               "acc_on_A": round(float(np.mean([o["pred_llm"] == 1 for o in out if o["src"] == "A"])), 4),
               "acc_on_B": round(float(np.mean([o["pred_llm"] == 1 for o in out if o["src"] == "B"])), 4)},
       "tfidf": {"acc": round(float((ptf == y).mean()), 4),
                 "human_correct": int(((ptf == 0) & (y == 0)).sum()), "ai_correct": int(((ptf == 1) & (y == 1)).sum())},
       "items": out}
os.makedirs("results", exist_ok=True)
json.dump(res, open("results/judge.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps({k: v for k, v in res.items() if k != "items"}, ensure_ascii=False, indent=1))
