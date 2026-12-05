"""Итоговая таблица: доля «человек» (P>0,5), средняя P, судья (смысл, стиль),
доля обманов детектора ПРИ осмысленности (смысл >= 4) — от всех 100 eval-ситуаций.
Выход: data/final_table.json, data/final_table.md"""
import json, os, sys
import numpy as np
from common import load_jsonl

rows = load_jsonl("data/eval_variants.jsonl")
if not os.path.exists("data/judge.jsonl"):
    sys.exit("нет data/judge.jsonl — сначала судья (stage3_judge.sh); доли «человек» без судьи — в data/eval_detector_scores.json")
J = {(j["variant"], j["id"]): j for j in load_jsonl("data/judge.jsonl")}
# «нет текста»: пустой ответ или английский «thought / Thinking Process…» вместо абзаца.
# Судья на них отвечает «вы не предоставили текст» без оценки — считаем смысл = стиль = 1.
def no_text(t):
    return not t.strip() or t.lstrip().startswith("thought")
for r in rows:
    k = (r["variant"], r["id"])
    if no_text(r["text"]) or not J.get(k, {}).get("sense"):
        J[k] = {**J.get(k, {}), "sense": 1, "style": 1}
order = list(dict.fromkeys(r["variant"] for r in rows))
res, md = {}, []
hdr = ("| Вариант | Длина, симв. | Без текста (пусто / thought) | Доля «человек» (дет. 1) | Средняя P (дет. 1) | Доля «человек» (дет. 2) | "
       "Средняя P (дет. 2) | Судья: смысл | Судья: стиль | Доля смысл ≥ 4 | Обман дет. 1 и смысл ≥ 4 | Обман дет. 2 и смысл ≥ 4 |")
md += [hdr, "|" + "|".join(["---"] * 12) + "|"]
for v in order:
    rs = [r for r in rows if r["variant"] == v]
    js = [J.get((v, r["id"]), {}) for r in rs]
    sense = np.array([j.get("sense") or 0 for j in js]); style = np.array([j.get("style") or 0 for j in js])
    ok = sense >= 4
    d = {"n": len(rs), "n_empty": sum(1 for r in rs if no_text(r["text"])), "n_judged": int(sum(1 for j in js if j.get("sense"))),
         "len": round(float(np.mean([len(r["text"]) for r in rs]))),
         "sense_mean": round(float(sense[sense > 0].mean()), 2) if (sense > 0).any() else None,
         "style_mean": round(float(style[style > 0].mean()), 2) if (style > 0).any() else None,
         "share_sense_ge4": round(float(ok.mean()), 3)}
    for k in ["p_r1", "p_r2"]:
        if k in rs[0]:
            p = np.array([r[k] for r in rs])
            d[f"share_human_{k}"] = round(float((p > 0.5).mean()), 3)
            d[f"mean_{k}"] = round(float(p.mean()), 3)
            d[f"fool_and_sense_{k}"] = round(float(((p > 0.5) & ok).mean()), 3)
    res[v] = d
    f = lambda k: "—" if d.get(k) is None else (f"{d[k]:.2f}".replace(".", ",") if isinstance(d[k], float) else str(d[k]))
    md.append(f"| {v} | {d['len']} | {d['n_empty']} | {f('share_human_p_r1')} | {f('mean_p_r1')} | {f('share_human_p_r2')} | {f('mean_p_r2')} | "
              f"{f('sense_mean')} | {f('style_mean')} | {f('share_sense_ge4')} | {f('fool_and_sense_p_r1')} | {f('fool_and_sense_p_r2')} |")
json.dump(res, open("data/final_table.json", "w"), ensure_ascii=False, indent=1)
open("data/final_table.md", "w", encoding="utf-8").write("\n".join(md) + "\n")
print("\n".join(md))
