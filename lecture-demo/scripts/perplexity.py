"""«Удивление» модели (perplexity) на одинаковом окне 600 символов, одна орфография.

Группы (отложенная часть, до N_PER_GROUP текстов в каждой):
  известные места (probes) — начала «Преступления и наказания», «Идиота», «Карамазовых»,
    «Анны Карениной», «Капитанской дочки», «Пиковой дамы», «Дамы с собачкой», «Тварь ли я…»;
  письма Достоевского, проза Достоевского, проза других авторов — человек;
  фейки A (ruGPT-3 small) и B (Gemma 4 E4B).
Модели-оценщики: Gemma 4 E4B (тот же, что генератор B) и ruGPT-3 small.
Для каждого текста — perplexity = exp(среднее −log p по токенам, кроме первого) и «удивление»
каждого слова (сумма −log p его токенов) для подсветки.
Выход: results/perplexity.json.  Запуск (GPU): ./run.sh scripts/perplexity.py"""
import html, json, math, os, random, re, time
import torch
DEV = "cuda" if torch.cuda.is_available() else "cpu"
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModelForImageTextToText
from common_l07 import GEN_A, GEN_B, load_jsonl, norm_form, join

N_PER_GROUP = 150
PROBES = [  # (страница, начало, название)
    ("probe_dost_text_0060", "В начале июля", "Достоевский. «Преступление и наказание», начало"),
    ("probe_dost_text_0060", "Тварь ли я дрожащая", "Достоевский. «Преступление и наказание», «Тварь ли я дрожащая…»"),
    ("dost_text_0070", "В конце ноября, в оттепель", "Достоевский. «Идиот», начало"),
    ("dost_text_0100", "Алексей Федорович Карамазов был", "Достоевский. «Братья Карамазовы», начало гл. 1"),
    ("tols_text_0080", "Все счастливые семьи", "Толстой. «Анна Каренина», начало"),
    ("push_text_0430", "Отец мой Андрей Петрович", "Пушкин. «Капитанская дочка», начало"),
    ("push_text_0426", "Однажды играли в карты", "Пушкин. «Пиковая дама», начало"),
    ("chek_text_1899_dama_s_sobachkoy", "Говорили, что на набережной", "Чехов. «Дама с собачкой», начало"),
]


def page_text(f):
    t = open(f"raw/{f}.html", encoding="utf-8").read()
    t = re.sub(r"<sup>.*?</sup>", "", t, flags=re.S)
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", t))).replace("\xa0", " ")


def build_texts():
    items = []
    for f, start, name in PROBES:
        t = page_text(f); i = t.index(start)
        items.append({"group": "известное место", "name": name, "text": norm_form(t[i:i + 900])})
    human = {r["id"]: r for r in load_jsonl("data/human.jsonl")}
    rng = random.Random(0)
    test = [r for r in human.values() if r["split"] == "test"]
    groups = {"письма Достоевского": [r for r in test if r["author"] == "Достоевский" and r["kind"] == "письма"],
              "проза Достоевского": [r for r in test if r["author"] == "Достоевский" and r["kind"] == "проза"],
              "проза Пушкина, Толстого, Чехова": [r for r in test if r["author"] != "Достоевский"]}
    for g, rs in groups.items():
        for r in rng.sample(rs, min(N_PER_GROUP, len(rs))):
            items.append({"group": g, "name": f"{r['work']} #{r['id']}", "id": r["id"], "text": norm_form(r["text_raw"])})
    for gen, path in [("A", "data/fake_a.jsonl"), ("B", "data/fake_b.jsonl")]:
        if not os.path.exists(path):
            continue
        fk = load_jsonl(path)
        if gen == "B":  # пересклеить с правкой повтора слова на стыке (как в detector.py)
            for f in fk:
                f["text_raw"] = join(human[f["id"]]["prefix"], f["continuation"])
        fk = [f for f in fk if human[f["id"]]["split"] == "test" and len(f["text_raw"]) >= 600]
        for f in rng.sample(fk, min(N_PER_GROUP, len(fk))):
            items.append({"group": f"фейк {gen}", "name": f"{gen} по началу #{f['id']}", "id": f["id"],
                          "text": norm_form(f["text_raw"])})
    return items


def score(model, tok, text, bos):
    enc = tok(text, return_offsets_mapping=True, add_special_tokens=False)
    ids = [bos] + enc["input_ids"]
    offs = enc["offset_mapping"]
    x = torch.tensor([ids], device=DEV)
    with torch.no_grad():
        logits = model(input_ids=x).logits[0, :-1].float()
    nll = torch.nn.functional.cross_entropy(logits, x[0, 1:], reduction="none").tolist()
    # первый токен текста предсказывается только по BOS — его не считаем в perplexity
    ppl = math.exp(sum(nll[1:]) / max(1, len(nll) - 1))
    words = [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]
    wsur, k = [], 0
    for ws, we in words:
        s = 0.0
        while k < len(offs) and offs[k][0] < we:
            if offs[k][1] > ws:
                s += nll[k]
            k += 1
        wsur.append(round(s, 3))
    return ppl, wsur, len(nll)


def run_model(name, items):
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(name)
    if "gemma" in name:
        try:
            model = AutoModelForImageTextToText.from_pretrained(name, dtype=torch.bfloat16, device_map=DEV).eval()
        except Exception as e:
            print("ImageTextToText failed:", e, flush=True)
            model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, device_map=DEV).eval()
        bos = tok.bos_token_id
    else:
        model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16).to(DEV).eval()
        bos = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
    res = []
    for it in items:
        ppl, wsur, n = score(model, tok, it["text"], bos)
        res.append({"ppl": round(ppl, 3), "n_tokens": n, "word_surprisal": wsur})
    print(f"{name}: {len(items)} texts, {time.time() - t0:.0f}s", flush=True)
    del model; torch.cuda.empty_cache()
    return res


if __name__ == "__main__":
    items = build_texts()
    out = {"window_chars": 600, "groups": {}, "items": items}
    done = []
    for key, name in [("gemma4_e4b", GEN_B), ("rugpt3small", GEN_A)]:
        try:
            res = run_model(name, items)
        except Exception as e:
            print(f"FAIL {name}: {e}", flush=True); continue
        done.append(key)
        for it, r in zip(items, res):
            it[key] = r
    os.makedirs("results", exist_ok=True)
    json.dump(out, open("results/perplexity.json", "w"), ensure_ascii=False)
    for key in done:
        print("==", key)
        for it in items:
            if it["group"] == "известное место":
                print(f"  {it[key]['ppl']:8.2f}  {it['name']}")
        for g in sorted({it["group"] for it in items} - {"известное место"}):
            v = sorted(it[key]["ppl"] for it in items if it["group"] == g)
            print(f"  {g}: n={len(v)} медиана {v[len(v) // 2]:.2f}  p10 {v[len(v) // 10]:.2f}  p90 {v[9 * len(v) // 10]:.2f}")
