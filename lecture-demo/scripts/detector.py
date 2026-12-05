"""Детектор «человек / нейросеть»: TF-IDF + логистическая регрессия (как на практике 4), CPU.

Форма текста:
  raw  — как есть: человек — как на az.lib.ru (тире «--», кавычки "…", «ё» местами, длина
         600–1200), нейросеть — начало абзаца + продолжение генератора как вышло;
  norm — «уравняли форму»: одна орфография (ё→е, кавычки «», тире —, многоточие …) и одна длина
         (первые 600 символов по границе слова) у всех.
Признаки — слова и знаки (кавычки, тире, многоточие) — чтобы детектор мог увидеть оформление.
Пары: у каждого абзаца-человека ровно один фейк каждого генератора (с того же начала), поэтому
все проверки сбалансированы 50/50; в анализ идут пары, где фейк набрал ≥ 600 символов.

Выход: results/detector.json, data/demo_texts.jsonl (тексты для ноутбука).
Запуск (CPU): ./run.sh scripts/detector.py"""
import json, os, re
from collections import Counter
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score
from common_l07 import WINDOW, load_jsonl, save_jsonl, norm_form, join

TOKEN = r"(?u)\b\w+\b|[«»\"„“”—–…]|--|(?<=\s)-(?=\s)"


def vec():
    return TfidfVectorizer(lowercase=True, token_pattern=TOKEN, min_df=2, sublinear_tf=True)


def fit_eval(tr, te, form, return_model=False):
    v = vec()
    Xtr = v.fit_transform([r[form] for r in tr]); ytr = [r["y"] for r in tr]
    m = LogisticRegression(max_iter=5000, C=1.0).fit(Xtr, ytr)
    yte = np.array([r["y"] for r in te])
    p = m.predict(v.transform([r[form] for r in te]))
    res = {"acc": round(float((p == yte).mean()), 4), "n_train": len(tr), "n_test": len(te),
           "human_called_ai": int(((p == 1) & (yte == 0)).sum()), "n_human_test": int((yte == 0).sum()),
           "ai_called_human": int(((p == 0) & (yte == 1)).sum()), "n_ai_test": int((yte == 1).sum())}
    return (res, v, m) if return_model else res


def top_features(v, m, k=20):
    names = np.array(v.get_feature_names_out()); w = m.coef_[0]
    o = np.argsort(w)
    return {"нейросеть": [(names[i], round(float(w[i]), 2)) for i in o[::-1][:k]],
            "человек": [(names[i], round(float(w[i]), 2)) for i in o[:k]]}


if __name__ == "__main__":
    human = load_jsonl("data/human.jsonl")
    fakes = {g: {f["id"]: f for f in load_jsonl(f"data/fake_{g.lower()}.jsonl")} for g in "AB"}
    pref = {h["id"]: h["prefix"] for h in human}
    for f in fakes["B"].values():  # B склеивался join(); пересклеиваем с правкой повтора слова на стыке
        f["text_raw"] = join(pref[f["id"]], f["continuation"])
    ok = [h for h in human if all(len(fakes[g].get(h["id"], {}).get("text_raw", "")) >= WINDOW for g in "AB")]
    rows = []
    for h in ok:
        base = {k: h[k] for k in ["id", "author", "kind", "work", "block", "split"]}
        rows.append({**base, "y": 0, "src": "человек", "raw": h["text_raw"], "norm": norm_form(h["text_raw"])})
        for g in "AB":
            t = fakes[g][h["id"]]["text_raw"]
            rows.append({**base, "y": 1, "src": g, "raw": t, "norm": norm_form(t)})
    save_jsonl("data/demo_texts.jsonl", rows)
    H = lambda f=lambda r: True: [r for r in rows if r["y"] == 0 and f(r)]
    F = lambda g, f=lambda r: True: [r for r in rows if r["src"] == g and f(r)]
    out = {"pairs_used": len(ok), "pairs_total": len(human),
           "dropped_short_fake": {g: sum(len(fakes[g].get(h["id"], {}).get("text_raw", "")) < WINDOW for h in human) for g in "AB"},
           "pairs_by_group": Counter(f"{r['author']} / {r['kind']}" for r in rows if r["y"] == 0)}
    L = lambda rs, form: [len(r[form]) for r in rs]
    out["length_median"] = {form: {s: int(np.median(L([r for r in rows if r["src"] == s], form)))
                                   for s in ["человек", "A", "B"]} for form in ["raw", "norm"]}
    out["yo_share"] = {s: round(float(np.mean(["ё" in r["raw"] for r in rows if r["src"] == s])), 3) for s in ["человек", "A", "B"]}
    out["double_dash_share"] = {s: round(float(np.mean(["--" in r["raw"] for r in rows if r["src"] == s])), 3) for s in ["человек", "A", "B"]}
    out["ascii_quote_share"] = {s: round(float(np.mean(['"' in r["raw"] for r in rows if r["src"] == s])), 3) for s in ["человек", "A", "B"]}

    # --- первая модель «в лоб» — как есть, случайное деление 80/20 ---------------
    exp = {}
    for gens in ["B", "A", "AB"]:
        data = H() + sum([F(g) for g in gens], [])
        if gens == "AB":  # баланс: на каждого человека — один фейк, генератор чередуется
            data = H() + [r for r in rows if r["y"] == 1 and r["src"] == ("A" if r["id"] % 2 else "B")]
        tr, te = train_test_split(data, test_size=0.2, random_state=0, stratify=[r["y"] for r in data])
        for form in ["raw", "norm"]:
            if form == "raw" and gens == "B":
                res, v, m = fit_eval(tr, te, form, return_model=True)
                out["top_features_raw_B"] = top_features(v, m)
            elif form == "norm" and gens == "B":
                res, v, m = fit_eval(tr, te, form, return_model=True)
                out["top_features_norm_B_random"] = top_features(v, m)
            else:
                res = fit_eval(tr, te, form)
            exp[f"random | {form} | человек vs {gens}"] = res
        # деление блоками (соседние абзацы одной сцены не попадают и в обучение, и в проверку)
        trb = [r for r in data if r["split"] == "train"]; teb = [r for r in data if r["split"] == "test"]
        for form in ["raw", "norm"]:
            if form == "norm" and gens == "B":
                res, v, m = fit_eval(trb, teb, form, return_model=True)
                out["top_features_norm_B_blocks"] = top_features(v, m)
            else:
                res = fit_eval(trb, teb, form)
            exp[f"blocks | {form} | человек vs {gens}"] = res
    # длина как единственный признак (raw): логрегрессия по числу символов, 5 фолдов
    for gens in ["A", "B"]:
        data = H() + F(gens)
        X = np.array([[len(r["raw"])] for r in data]); y = np.array([r["y"] for r in data])
        exp[f"length only | raw | человек vs {gens}"] = {"acc_cv5": round(float(cross_val_score(
            LogisticRegression(max_iter=1000), X / 1000, y, cv=5).mean()), 4)}
    # --- учим на одном — проверяем на другом (norm) ------------------------------
    dost_p = lambda r: r["author"] == "Достоевский" and r["kind"] == "проза"
    dost_l = lambda r: r["author"] == "Достоевский" and r["kind"] == "письма"
    tc = lambda r: r["author"] in ("Толстой", "Чехов")
    push = lambda r: r["author"] == "Пушкин"
    tr_ = lambda f: (lambda r: f(r) and r["split"] == "train")
    te_ = lambda f: (lambda r: f(r) and r["split"] == "test")
    lanes = {}
    for g in ["B", "A"]:
        lanes[f"{g}: Достоевский-проза (train) -> Достоевский-проза (test)"] = fit_eval(H(tr_(dost_p)) + F(g, tr_(dost_p)), H(te_(dost_p)) + F(g, te_(dost_p)), "norm")
        lanes[f"{g}: Достоевский-проза (всё) -> Толстой и Чехов (всё)"] = fit_eval(H(dost_p) + F(g, dost_p), H(tc) + F(g, tc), "norm")
        lanes[f"{g}: Достоевский-проза (всё) -> Пушкин (всё)"] = fit_eval(H(dost_p) + F(g, dost_p), H(push) + F(g, push), "norm")
        lanes[f"{g}: Достоевский-проза (всё) -> письма Достоевского (всё)"] = fit_eval(H(dost_p) + F(g, dost_p), H(dost_l) + F(g, dost_l), "norm")
    allr = lambda r: True
    for a, b in [("A", "B"), ("B", "A"), ("A", "A"), ("B", "B")]:
        lanes[f"генератор {a} (train, все авторы) -> генератор {b} (test)"] = fit_eval(H(tr_(allr)) + F(a, tr_(allr)), H(te_(allr)) + F(b, te_(allr)), "norm")
    out["experiments"] = exp
    out["lanes"] = lanes
    os.makedirs("results", exist_ok=True)
    json.dump(out, open("results/detector.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in out.items() if not k.startswith("top_")}, ensure_ascii=False, indent=1))
    for k in ["top_features_raw_B", "top_features_norm_B_random", "top_features_norm_B_blocks"]:
        print(k)
        for c in ["нейросеть", "человек"]:
            print("  ", c, ", ".join(f"{n} {w}" for n, w in out[k][c][:15]))
