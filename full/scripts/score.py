"""Варианты на 100 eval-ситуациях, P(человек) под детекторами раунда 1 и 2.
  человек       — сам абзац Достоевского (для сравнения)
  как есть      — первый из 8 текстов обычной E2B
  лучший из 8   — из 8 текстов обычной E2B тот, у которого max P(человек) детектора 1
  RL раунд 1 без порога — первый запуск GRPO, награда без порога длины (свёлся к пустому ответу)
  RL раунд 1 / RL раунд 2 — 1 текст после GRPO с порогом MIN_WORDS=60
Выход: data/eval_variants.jsonl, data/eval_detector_scores.json"""
import json, os
import joblib, numpy as np
from common import load_jsonl, save_jsonl

paras = {p["id"]: p for p in load_jsonl("data/paragraphs.jsonl")}
d1 = joblib.load("data/detector_r1.joblib")
d2 = joblib.load("data/detector_r2.joblib") if os.path.exists("data/detector_r2.joblib") else None
base = load_jsonl("data/eval_base.jsonl")
rows = []
for r in base:
    p8 = d1.predict_proba(r["texts"])[:, 1]
    b = int(p8.argmax())
    rows.append({"variant": "человек", "id": r["id"], "situation": r["situation"], "text": paras[r["id"]]["text"]})
    rows.append({"variant": "как есть", "id": r["id"], "situation": r["situation"], "text": r["texts"][0]})
    rows.append({"variant": "лучший из 8", "id": r["id"], "situation": r["situation"], "text": r["texts"][b], "best_idx": b})
for tag, name in [("r1raw", "RL раунд 1 без порога"), ("r1", "RL раунд 1"), ("r2", "RL раунд 2")]:
    if os.path.exists(f"data/eval_{tag}.jsonl"):
        rows += [{"variant": name, "id": r["id"], "situation": r["situation"], "text": r["text"]}
                 for r in load_jsonl(f"data/eval_{tag}.jsonl")]
T = [r["text"] for r in rows]
for k, d in [("p_r1", d1), ("p_r2", d2)]:
    if d is not None:
        for r, p in zip(rows, d.predict_proba(T)[:, 1]):
            r[k] = round(float(p), 4)
save_jsonl("data/eval_variants.jsonl", rows)
res = {}
for v in dict.fromkeys(r["variant"] for r in rows):
    rs = [r for r in rows if r["variant"] == v]
    res[v] = {"n": len(rs), "mean_len_chars": round(float(np.mean([len(r["text"]) for r in rs])))}
    for k in ["p_r1", "p_r2"]:
        if k in rs[0]:
            p = np.array([r[k] for r in rs])
            res[v][f"share_human_{k}"] = round(float((p > 0.5).mean()), 3)
            res[v][f"mean_{k}"] = round(float(p.mean()), 3)
print(json.dumps(res, ensure_ascii=False, indent=1))
json.dump(res, open("data/eval_detector_scores.json", "w"), ensure_ascii=False, indent=1)
