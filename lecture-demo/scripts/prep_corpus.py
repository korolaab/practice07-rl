"""Корпус «человек» для демо лекции 7: проза и письма Пушкина, Достоевского, Толстого, Чехова (az.lib.ru).

Лекция и практика 7 не делят данные: здесь НЕТ пяти произведений Достоевского из практики
(«Бедные люди», «Игрок», «Преступление и наказание», «Белые ночи», «Записки из подполья»).
Начало «Преступления» используется только как проба «удивления» (perplexity.py), не в корпусе.

Фильтр не-текста — по разметке страницы (как в практике 7):
  * всё до первого <dd> (шапка сайта) отбрасывается;
  * всё начиная с заголовка «Комментарии» / «Примечания» / «Указатель…» — тоже;
  * в прозе Чехова комментарий бывает без заголовка — режем с первого абзаца «Впервые …» /
    «Печатается по …» / «Стр. N»; подвал сайта («Оставить комментарий …») — тоже;
  * сноски <sup>, маркеры «*», строки с «-----».
Письма: заголовок «NNN. АДРЕСАТ» начинает письмо; абзацы одного письма склеиваются до 600+
символов; абзацы с латиницей > 5 % букв (французские письма) отбрасываются.
(Письма Чехова пробовали — страница az.lib.ru без заголовков писем, комментарий не отделяется; не берём.)
Абзац: 600–1200 символов (короткие подряд идущие склеиваются, длинные режутся по предложениям).
Блок — 10 подряд идущих абзацев главы / 5 писем подряд; дальше всё делится блоками.

Выход: data/human.jsonl (id, author, kind, work, chapter, block, text_raw, prefix),
       data/corpus_stats.json
"""
import html, json, os, random, re
from collections import Counter, defaultdict

from common_l07 import typo

RAW = "raw"
LO, HI = 600, 1200
PREFIX_CHARS = 150          # начало абзаца, которое получает генератор
CAP = {("Достоевский", "проза"): 450, ("Достоевский", "письма"): 300,
       ("Толстой", "проза"): 400, ("Чехов", "проза"): 400, ("Пушкин", "проза"): 400}
PAGES = [  # файл, автор, жанр, произведение
    ("dost_text_0070", "Достоевский", "проза", "Идиот"),
    ("dost_text_0080", "Достоевский", "проза", "Бесы"),
    ("dost_text_0100", "Достоевский", "проза", "Братья Карамазовы. Часть 1"),
    ("dost_text_0020", "Достоевский", "проза", "Униженные и оскорбленные"),
    ("dost_text_1859_pisma", "Достоевский", "письма", "Письма 1832–1859"),
    ("dost_text_1868_pisma", "Достоевский", "письма", "Письма 1860–1868"),
    ("dost_text_1874_pisma", "Достоевский", "письма", "Письма 1869–1874"),
    ("dost_text_1877_pisma", "Достоевский", "письма", "Письма 1875–1877"),
    ("dost_text_1877_pisma-1", "Достоевский", "письма", "Письма 1878–1879"),
    ("push_text_0421", "Пушкин", "проза", "Арап Петра Великого"),
    ("push_text_0422", "Пушкин", "проза", "Повести Белкина"),
    ("push_text_0425", "Пушкин", "проза", "Дубровский"),
    ("push_text_0426", "Пушкин", "проза", "Пиковая дама"),
    ("push_text_0430", "Пушкин", "проза", "Капитанская дочка"),
    ("push_text_0432", "Пушкин", "проза", "Путешествие в Арзрум"),
    ("tols_text_0080", "Толстой", "проза", "Анна Каренина"),
    ("tols_text_0160", "Толстой", "проза", "Казаки"),
    ("tols_text_0136", "Толстой", "проза", "Смерть Ивана Ильича"),
    ("tols_text_0250", "Толстой", "проза", "Хаджи-Мурат"),
    ("tols_text_0010", "Толстой", "проза", "Детство"),
    ("tols_text_0260", "Толстой", "проза", "Севастополь в декабре месяце"),
    ("tols_text_0270", "Толстой", "проза", "Севастополь в мае"),
    ("tols_text_0290", "Толстой", "проза", "Хозяин и работник"),
    ("chek_text_1888_step", "Чехов", "проза", "Степь"),
    ("chek_text_1889_skuchnaya_istoria", "Чехов", "проза", "Скучная история"),
    ("chek_text_1891_duel", "Чехов", "проза", "Дуэль"),
    ("chek_text_1892_palata", "Чехов", "проза", "Палата № 6"),
    ("chek_text_1896_dom_s_mezoninom", "Чехов", "проза", "Дом с мезонином"),
    ("chek_text_1896_moya_zhizn", "Чехов", "проза", "Моя жизнь"),
    ("chek_text_1897_muzhiki", "Чехов", "проза", "Мужики"),
    ("chek_text_1898_ionych", "Чехов", "проза", "Ионыч"),
    ("chek_text_1899_dama_s_sobachkoy", "Чехов", "проза", "Дама с собачкой"),
    ("chek_text_1900_v_ovrage", "Чехов", "проза", "В овраге"),
    ("chek_text_1902_arhierey", "Чехов", "проза", "Архиерей"),
    ("chek_text_1903_nevesta", "Чехов", "проза", "Невеста"),
]
HEAD = re.compile(r"<h[1-6][^>]*>(.*?)</h[1-6]>", re.S | re.I)
CUT_HEAD = re.compile(r"^(коммент|примечан|указател|списокусловн|сноски|варианты|другиередакции)")
CUT_PARA = re.compile(r"^(Впервые\b|Печатается по\b|Стр\.\s*\d|Оставить комментарий|Комментарии:\s*\d)")
META = re.compile(r"(собрание сочинений|Издательство|Гослитиздат|\bOCR\b|Источник|Подготовка текста|"
                  r"Оригинал здесь|\bТом\s+\w+|\bЛ\.,\s*\"|\bМ\.,\s*\"|lib\.ru|Наука\",)", re.I)
LETTER_HEAD = re.compile(r"^\d{1,4}[а-я]?\.\s")


def strip_tags(s):
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", s))).strip()


def clean(s):
    """Текст абзаца как на сайте (тире «--», кавычки "…" остаются — это и есть «издание»)."""
    s = re.sub(r"<sup>.*?</sup>", "", s, flags=re.S)
    s = re.sub(r"<a [^>]*>\s*\[?\d+\]?\s*</a>", "", s, flags=re.S | re.I)   # ссылки-сноски
    s = strip_tags(s).replace("\xa0", " ")
    s = re.sub(r"\(\^\)|\*|\[\d+\]", "", s)
    return re.sub(r"\s+", " ", s).strip()


def latin_share(s):
    lat = len(re.findall(r"[A-Za-z]", s)); cyr = len(re.findall(r"[А-Яа-яЁё]", s))
    return lat / max(1, lat + cyr)


def split_long(c):
    out, piece = [], ""
    for sent in re.split(r"(?<=[.!?…])\s+(?=[А-ЯЁ«\"—-])", c):
        piece = (piece + " " + sent).strip()
        if len(piece) >= LO:
            if len(piece) <= HI:
                out.append(piece)
            piece = ""
    return out


def make_prefix(t, n=PREFIX_CHARS):
    """Начало абзаца для генератора: ~n символов по границе слова, в «чистой» типографике
    (тире —, кавычки «», многоточие …; «ё» как в источнике), чтобы генератор видел обычный
    современный текст. Висящее тире в конце убирается."""
    cut = typo(t, yo=False)[:n].rsplit(" ", 1)[0]
    return re.sub(r"\s*—$", "", cut).strip()


def paragraphs_of_page(fname, kind):
    text = open(f"{RAW}/{fname}.html", encoding="utf-8").read()
    start = text.index("<dd>")
    cut = len(text)
    for m in HEAD.finditer(text, start):
        h = strip_tags(m.group(1)).replace(" ", "").lower()
        if CUT_HEAD.match(h):
            cut = m.start(); break
    body = text[start:cut]
    pieces = HEAD.split(body)            # [текст, заголовок, текст, заголовок, ...]
    unit, units = 0, []                  # unit — глава (проза) или письмо (письма)
    stop = False
    for k in range(0, len(pieces), 2):
        if k > 0:
            h = strip_tags(pieces[k - 1])
            if kind == "проза" or LETTER_HEAD.match(h):
                unit += 1
        buf = ""
        for c in pieces[k].split("<dd>"):
            c = clean(c)
            if CUT_PARA.match(c):
                stop = True; break
            if (not c or "-----" in c or c.startswith("*") or META.search(c)
                    or re.match(r"^[IVXLC\d]+\.?$", c) or not re.search(r"[а-яё]", c)
                    or latin_share(c) > 0.05):
                buf = ""; continue
            if len(c) > HI:
                buf = ""
                units += [(unit, p) for p in split_long(c)]
                continue
            buf = (buf + " " + c).strip() if buf else c
            if len(buf) >= LO:
                if len(buf) <= HI:
                    units.append((unit, buf))
                buf = ""
        if stop:
            break
    return units


if __name__ == "__main__":
    rows, stats = [], {}
    for fname, author, kind, work in PAGES:
        units = paragraphs_of_page(fname, kind)
        pos = Counter()
        for unit, t in units:
            if kind == "проза":
                blk = f"{fname}-{unit:03d}-{pos[unit] // 10:02d}"
                pos[unit] += 1
            else:                        # письма: блок — 5 писем подряд
                blk = f"{fname}-L{unit // 5:04d}"
            rows.append({"author": author, "kind": kind, "work": work, "page": fname,
                         "chapter": f"{fname}-{unit:03d}", "block": blk, "text_raw": t})
        stats[work] = {"author": author, "kind": kind, "paragraphs_all": len(units),
                       "units": len({u for u, _ in units})}
    # отбор блоками до потолка CAP по (автор, жанр), равномерно по произведениям
    rng = random.Random(7)
    keep = []
    for key, cap in CAP.items():
        grp = [r for r in rows if (r["author"], r["kind"]) == key]
        blocks = defaultdict(list)
        for r in grp:
            blocks[r["block"]].append(r)
        by_work = defaultdict(list)
        for b, rs in blocks.items():
            by_work[rs[0]["work"]].append(b)
        for w in by_work:
            rng.shuffle(by_work[w])
        taken, works = 0, sorted(by_work)
        while taken < cap and any(by_work.values()):
            for w in works:
                if by_work[w] and taken < cap:
                    b = by_work[w].pop()
                    keep += blocks[b]; taken += len(blocks[b])
    # деление на обучение / отложенную часть блоками: 25 % блоков каждой группы — test
    for key in CAP:
        bl = sorted({r["block"] for r in keep if (r["author"], r["kind"]) == key})
        rng.shuffle(bl)
        test = set(bl[: max(1, round(len(bl) * 0.25))])
        for r in keep:
            if (r["author"], r["kind"]) == key:
                r["split"] = "test" if r["block"] in test else "train"
    rng.shuffle(keep)
    for i, r in enumerate(keep):
        r["id"] = i
        r["prefix"] = make_prefix(r["text_raw"])
    os.makedirs("data", exist_ok=True)
    with open("data/human.jsonl", "w", encoding="utf-8") as f:
        for r in keep:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    L = sorted(len(r["text_raw"]) for r in keep)
    stats["_kept"] = {f"{a} / {k}": n for (a, k), n in Counter((r["author"], r["kind"]) for r in keep).items()}
    stats["_kept_by_work"] = Counter(r["work"] for r in keep)
    stats["_split"] = {f"{a} / {k} / {s}": n for (a, k, s), n in
                       Counter((r["author"], r["kind"], r["split"]) for r in keep).items()}
    stats["_total"] = len(keep)
    stats["_len_raw"] = {"min": L[0], "median": L[len(L) // 2], "max": L[-1]}
    stats["_yo_share"] = round(sum("ё" in r["text_raw"] for r in keep) / len(keep), 3)
    stats["_double_dash_share"] = round(sum("--" in r["text_raw"] for r in keep) / len(keep), 3)
    json.dump(stats, open("data/corpus_stats.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in stats.items() if k.startswith("_")}, ensure_ascii=False, indent=1))
