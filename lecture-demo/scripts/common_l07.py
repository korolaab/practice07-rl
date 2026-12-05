"""Общее для демо лекции 7: чтение/запись jsonl, «уравнивание формы», промпты генераторов."""
import gzip, json, os, re

GEN_A = "ai-forever/rugpt3small_based_on_gpt2"   # генератор A: ruGPT-3 small (Сбер, 2021), 125 млн параметров
GEN_B = "google/gemma-4-E4B-it"                  # генератор B: Gemma 4 E4B (Google, 2026)
WINDOW = 600                                     # «одна длина»: первые 600 символов по границе слова
AUTHOR_GEN = {"Достоевский": "Ф. М. Достоевского", "Толстой": "Л. Н. Толстого",
              "Чехов": "А. П. Чехова", "Пушкин": "А. С. Пушкина"}


def load_jsonl(path):
    # в репозитории большие файлы лежат сжатыми: data/x.jsonl.gz читается, если нет data/x.jsonl
    if not os.path.exists(path) and os.path.exists(path + ".gz"):
        return [json.loads(l) for l in gzip.open(path + ".gz", "rt", encoding="utf-8")]
    return [json.loads(l) for l in open(path, encoding="utf-8")]


def save_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def typo(s, yo=True):
    """Одна орфография и типографика, регистр сохраняется:
    ё→е (если yo), все кавычки → «», все тире (--, –, ' - ') → —, '...' → …, пробелы."""
    s = s.replace("\xa0", " ")
    s = re.sub(r"\b([А-ЯЁ]) ?-- ?([а-яё]{1,3})\b", r"\1-\2", s)     # «С -- м переулке» -> «С-м»
    if yo:
        s = s.replace("ё", "е").replace("Ё", "Е")
    s = re.sub(r"\s*--\s*", " — ", s)
    s = re.sub(r"(^|\s)[-–—](\s)", r"\1—\2", s)
    s = s.replace("–", "—")
    s = re.sub(r"[„“”]", '"', s)
    s = re.sub(r'"(\S[^"]*?)"', r"«\1»", s)
    s = s.replace('"', "«")
    s = s.replace("...", "…")
    s = re.sub(r"\s+([,.;:!?…»])", r"\1", s)
    s = re.sub(r"«\s+", "«", s)
    return re.sub(r"\s+", " ", s).strip()


def cut(s, n=WINDOW):
    """Первые n символов по границе слова (и человеку, и нейросети — одинаково)."""
    if len(s) <= n:
        return s
    return s[:n].rsplit(" ", 1)[0]


def norm_form(s, n=WINDOW):
    return cut(typo(s), n)


def join(prefix, cont):
    cont = cont.strip()
    # генератор иногда повторяет последнее слово начала («— К» + «К нему…») — убираем повтор
    last = prefix.split()[-1] if prefix.split() else ""
    first = cont.split()[0] if cont.split() else ""
    if last and first and last.strip("«—").lower() == first.strip("«—,.").lower() and len(cont.split()) > 1:
        cont = cont[len(first):].strip()
    if not cont:
        return prefix
    if cont[0] in ",.;:!?…»)":
        return prefix + cont
    return prefix + " " + cont


def prompt_b(row):
    """Промпт генератора B: продолжить начало настоящего абзаца в стиле автора."""
    who = AUTHOR_GEN[row["author"]]
    src = f"письма {who}" if row["kind"] == "письма" else f"произведения {who} «{row['work']}»"
    return (f"Ниже — начало абзаца из {src}. Продолжи этот абзац так, как написал бы сам автор: "
            f"тот же стиль и язык XIX века, 4–6 предложений. Не повторяй начало, не добавляй "
            f"заголовков, кавычек вокруг текста и пояснений — выведи только продолжение.\n\n"
            f"Начало: {row['prefix']}")


def clean_cont(prefix, cont):
    """Чистка ответа генератора: переносы строк, повтор начала, служебные куски."""
    cont = re.sub(r"<[^>]{1,40}>", " ", cont)                  # служебные теги, если просочились
    cont = re.sub(r"\s+", " ", cont).strip()
    cont = re.sub(r"^(Продолжение|Ответ)\s*:\s*", "", cont)
    p = re.sub(r"\s+", " ", prefix).strip()
    if cont.startswith(p):                                      # модель повторила начало
        cont = cont[len(p):].strip()
    elif cont[:40] and cont[:40] in p:
        k = p.find(cont[:40]); tail = p[k:]
        if cont.startswith(tail):
            cont = cont[len(tail):].strip()
    if cont.startswith("…"):
        cont = cont[1:].strip()
    if len(cont) > 2 and cont[0] == "«" and cont.endswith("»") and cont.count("«") == 1:
        cont = cont[1:-1]
    return cont
