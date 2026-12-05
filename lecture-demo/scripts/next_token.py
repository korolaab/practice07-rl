"""Вероятности следующего слова — для лекции 7 («Как модель выбирает слово»).

Модель — Gemma 4 E4B (тот же, что генератор B и оценщик «удивления»), как в perplexity.py:
голый текст после BOS, без чат-шаблона. Один forward pass на начало фразы → распределение
следующего токена (top-K). Слово часто разбито на несколько токенов, поэтому для каждого
топ-токена слово дописывается жадно (самый вероятный следующий токен, пока не начнётся новое
слово или знак препинания), вероятность слова = произведение вероятностей его токенов на этом
пути. Отдельно — точная вероятность заданных слов («каморки», «комнаты», …) цепочкой токенов.

Запуск на CPU (видеокарта не нужна, ~1–2 мин):
  CPU=1 ./run.sh scripts/next_token.py
Выход: results/next_token.json."""
import json, os, re, time
import torch
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
DEV = "cuda" if torch.cuda.is_available() else "cpu"
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModelForImageTextToText
from common_l07 import GEN_B

TOPK = 10
PROMPTS = [
    {"key": "crime", "text": "В начале июля, в чрезвычайно жаркое время, под вечер, один молодой "
                             "человек вышел из своей",
     "words": ["каморки", "комнаты", "квартиры", "дома", "хаты", "избы", "кельи", "конуры"]},
    {"key": "skazka", "text": "Жили-были дед да",
     "words": ["баба", "бабка", "внучка", "бабушка"]},
]
WORD_END = re.compile(r"^[\s.,;:!?…»«\"—()\-]")


def load():
    tok = AutoTokenizer.from_pretrained(GEN_B)
    try:
        model = AutoModelForImageTextToText.from_pretrained(GEN_B, dtype=torch.bfloat16, device_map=DEV).eval()
    except Exception as e:
        print("ImageTextToText failed:", e, flush=True)
        model = AutoModelForCausalLM.from_pretrained(GEN_B, dtype=torch.bfloat16, device_map=DEV).eval()
    return tok, model


def probs(model, ids):
    with torch.no_grad():
        logits = model(input_ids=torch.tensor([ids], device=DEV)).logits[0, -1].float()
    return torch.softmax(logits, -1)


def complete_word(model, tok, ids, first, p_first, max_tokens=5):
    """Жадно дописать слово, начатое токеном first. Возвращает (слово, p, токены)."""
    seq, p, toks = ids + [first], p_first, [first]
    for _ in range(max_tokens):
        pr = probs(model, seq)
        nxt = int(pr.argmax())
        piece = tok.decode([nxt])
        if not piece or WORD_END.match(piece) or nxt == tok.eos_token_id:
            break
        seq.append(nxt); toks.append(nxt); p *= float(pr[nxt])
    return tok.decode(toks), p, toks


def word_prob(model, tok, ids, word):
    """Точная вероятность слова «␣word» цепочкой токенов (без учёта того, что после него
    начнётся новое слово)."""
    wt = tok(" " + word, add_special_tokens=False)["input_ids"]
    seq, p = list(ids), 1.0
    for t in wt:
        p *= float(probs(model, seq)[t]); seq.append(t)
    return p, [tok.decode([t]) for t in wt]


if __name__ == "__main__":
    t0 = time.time()
    tok, model = load()
    out = {"model": GEN_B, "dtype": "bfloat16", "device": DEV, "mode": "голый текст после BOS, без чат-шаблона",
           "topk": TOPK, "prompts": []}
    for pr_ in PROMPTS:
        ids = [tok.bos_token_id] + tok(pr_["text"], add_special_tokens=False)["input_ids"]
        pr = probs(model, ids)
        top = torch.topk(pr, TOPK)
        rows = []
        for p_, t in zip(top.values.tolist(), top.indices.tolist()):
            w, pw, wt = complete_word(model, tok, ids, t, p_)
            rows.append({"token": tok.decode([t]), "p_token": round(p_, 5),
                         "word_greedy": w, "p_word_greedy": round(pw, 5),
                         "word_tokens": [tok.decode([x]) for x in wt]})
        words = {}
        for w in pr_["words"]:
            pw, pieces = word_prob(model, tok, ids, w)
            words[w] = {"p": float(f"{pw:.3e}"), "tokens": pieces}
        out["prompts"].append({"key": pr_["key"], "text": pr_["text"], "n_tokens": len(ids),
                               "top_tokens": rows, "words": words,
                               "p_top_total": round(sum(top.values.tolist()), 4)})
        print("==", pr_["text"])
        for r in rows:
            print(f"  {r['p_token']:.4f}  {r['token']!r:14}  → {r['word_greedy']!r} {r['p_word_greedy']:.4f}")
        for w, v in words.items():
            print(f"  слово {w!r}: {v['p']:.3e}  {v['tokens']}")
    out["seconds"] = round(time.time() - t0)
    os.makedirs("results", exist_ok=True)
    json.dump(out, open("results/next_token.json", "w"), ensure_ascii=False, indent=1)
    print(f"done {out['seconds']}s", flush=True)
