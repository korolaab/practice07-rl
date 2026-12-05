"""Детектор «человек / нейросеть»: TF-IDF (слова 1–2-граммы) + логрегрессия.
Человек = абзацы Достоевского det-части; нейросеть = E2B по ситуациям ТЕХ ЖЕ абзацев.
Перед детектором все тексты нормализуются одинаково (common.norm: регистр, ё->е).
Отложенная часть — 20 % блоков абзацев (оба текста одной ситуации всегда по одну сторону).

Проверки утечек: длина (распределения + логрег только по длине), «ё», характерные слова.
Если детектор по одной длине угадывает > 60 %, длины выравниваются отбором
(в каждой корзине по 50 символов оставляется поровну текстов каждого класса).
--extra FILE: тексты генератора после RL добавляются в класс «нейросеть» (раунд 2).
"""
import argparse, json
import joblib, numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit, cross_val_score
from sklearn.pipeline import make_pipeline
from common import load_jsonl, norm

ap = argparse.ArgumentParser()
ap.add_argument("--extra", default=None)
ap.add_argument("--out", default="data/detector_r1.joblib")
a = ap.parse_args()
rng = np.random.default_rng(0)
paras = {p["id"]: p for p in load_jsonl("data/paragraphs.jsonl")}
ai = [r for r in load_jsonl("data/ai_det.jsonl") if r["text"].strip()]
rows = [{"text": paras[r["id"]]["text"], "y": 1, "g": paras[r["id"]]["block"], "src": "человек"} for r in ai] + \
       [{"text": r["text"], "y": 0, "g": paras[r["id"]]["block"], "src": "E2B"} for r in ai]
rep = {"n_pairs": len(ai)}


def length_report(rs):
    L = {s: np.array([len(r["text"]) for r in rs if r["src"] == s]) for s in sorted({r["src"] for r in rs})}
    out = {s: {"n": int(len(v)), "p10": int(np.percentile(v, 10)), "median": int(np.median(v)),
               "p90": int(np.percentile(v, 90))} for s, v in L.items()}
    X = np.array([[np.log(len(r["text"])), np.log(len(r["text"].split()) + 1)] for r in rs])
    y = np.array([r["y"] for r in rs])
    out["acc_length_only_cv5"] = round(float(cross_val_score(LogisticRegression(), X[:, :1], y, cv=5).mean()), 3)
    out["acc_len_and_words_cv5"] = round(float(cross_val_score(LogisticRegression(), X, y, cv=5).mean()), 3)
    return out


rep["yo_share"] = {s: round(float(np.mean(["ё" in r["text"] for r in rows if r["src"] == s])), 3)
                   for s in sorted({r["src"] for r in rows})}
rep["length_before"] = length_report(rows)
print("длины/ё до выравнивания:", rep["yo_share"], rep["length_before"], flush=True)
if rep["length_before"]["acc_length_only_cv5"] > 0.6:
    bins = {}
    for i, r in enumerate(rows):
        bins.setdefault(len(r["text"]) // 50, {0: [], 1: []})[r["y"]].append(i)
    keep = []
    for b in bins.values():
        k = min(len(b[0]), len(b[1]))
        keep += list(rng.choice(b[0], k, replace=False)) + list(rng.choice(b[1], k, replace=False))
    rows = [rows[i] for i in sorted(keep)]
    rep["length_after"] = length_report(rows)
    print("после выравнивания длин отбором:", rep["length_after"], flush=True)
if a.extra:  # раунд 2: выравнивание то же (тот же отбор), RL-тексты добавляются после
    rows += [{"text": r["text"], "y": 0, "g": f"extra-{i // 10}", "src": "после RL"}
             for i, r in enumerate(load_jsonl(a.extra)) if r["text"].strip()]
    rep["length_with_extra"] = length_report(rows)
    rep["yo_share_extra"] = round(float(np.mean(["ё" in r["text"] for r in rows if r["src"] == "после RL"])), 3)

X = [r["text"] for r in rows]; y = np.array([r["y"] for r in rows]); g = [r["g"] for r in rows]
tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=0).split(X, y, g))
det = make_pipeline(
    TfidfVectorizer(preprocessor=norm, ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=50000),
    LogisticRegression(C=4.0, max_iter=3000, class_weight="balanced"),
)
det.fit([X[i] for i in tr], y[tr])
pred = det.predict([X[i] for i in te])
rep["n_train"], rep["n_test"] = int(len(tr)), int(len(te))
rep["acc_test"] = round(float((pred == y[te]).mean()), 3)
rep["acc_test_by_source"] = {s: round(float(np.mean([pred[j] == y[i] for j, i in enumerate(te) if rows[i]["src"] == s])), 3)
                             for s in sorted({r["src"] for r in rows})}
# независимая проверка: отложенные eval-абзацы против первого текста E2B по их ситуациям
try:
    ev = load_jsonl("data/eval_base.jsonl")
    Xe = [paras[r["id"]]["text"] for r in ev] + [r["texts"][0] for r in ev]
    ye = np.array([1] * len(ev) + [0] * len(ev))
    rep["acc_eval_human_vs_base"] = round(float((det.predict(Xe) == ye).mean()), 3)
except FileNotFoundError:
    pass
lr, vec = det[-1], det[0]
names = vec.get_feature_names_out(); order = lr.coef_[0].argsort()
rep["top_ai"] = [f"{names[i]} {lr.coef_[0][i]:.2f}" for i in order[:30]]
rep["top_human"] = [f"{names[i]} {lr.coef_[0][i]:.2f}" for i in order[::-1][:30]]
pt = det.predict_proba([X[i] for i in te])[:, 1]
rep["corr_P_len_test"] = round(float(np.corrcoef(pt, [len(X[i]) for i in te])[0, 1]), 3)
print(json.dumps(rep, ensure_ascii=False, indent=1), flush=True)
joblib.dump(det, a.out)
json.dump(rep, open(a.out.replace(".joblib", "_report.json"), "w"), ensure_ascii=False, indent=1)
