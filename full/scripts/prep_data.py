"""Нарезка прозы Достоевского (az.lib.ru) на абзацы 600–1200 символов (длина как у ответа генератора), только сам текст произведения.

Фильтр не-прозы — по разметке страницы az.lib.ru, а не руками:
  * всё до первого <dd> (шапка сайта) отбрасывается;
  * всё начиная с заголовка (<h2>/<h4>) «Комментарии» / «Примечания» до конца страницы
    отбрасывается — там статьи издателей, критика, сноски;
  * внутри текста отбрасываются куски-сноски (строки из «-----» и начинающиеся со «*»/«(^)»).
Абзац длиннее 1200 символов режется по границам предложений на куски 600–1200.
Заголовки <h2>/<h4> внутри текста делят его на главы, глава — на блоки по 10 подряд идущих
абзацев. Деление на части — блоками целиком, внутри каждого произведения отдельно:
  eval — по 20 абзацев из каждого произведения (100);
  det  — блоки для детектора (~900 абзацев, пропорционально размеру произведений);
  rl   — остальные блоки, промпты GRPO.
Так соседние абзацы одной сцены не попадают одновременно в обучение детектора и в оценку.
Выход: data/paragraphs.jsonl, data/prep_stats.json, data/removed_old_paragraphs.jsonl
(абзацы старой нарезки, которые новый фильтр убрал, — для проверки глазами).
"""
import html, json, os, random, re
from collections import Counter, defaultdict

RAW = "data/raw"
WORKS = {"0010": "Бедные люди", "0050": "Игрок", "0060": "Преступление и наказание",
         "0230": "Белые ночи", "0290": "Записки из подполья"}
LO, HI = 600, 1200
N_EVAL_PER_WORK, N_DET = 20, 900
HEAD = re.compile(r"<h[1-6][^>]*>(.*?)</h[1-6]>", re.S | re.I)


def strip_tags(s):
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", s))).strip()


def clean(s):
    s = re.sub(r"<sup>.*?</sup>", "", s, flags=re.S)
    s = strip_tags(s).replace("\xa0", " ")
    s = re.sub(r"\(\^\)|\*", "", s)                       # маркеры сносок
    s = re.sub(r"(^|\s)-{1,2}(\s)", r"\1—\2", s)           # «--» и « - » -> тире
    s = re.sub(r'"(\S[^"]*?)"', r"«\1»", s)
    return re.sub(r"\s+", " ", s).strip()


paras, stats = [], {}
for wid, title in WORKS.items():
    text = open(f"{RAW}/text_{wid}.utf8.html", encoding="utf-8").read()
    start = text.index("<dd>")
    cut = len(text)
    for m in HEAD.finditer(text, start):
        h = strip_tags(m.group(1)).replace(" ", "").lower()
        if h.startswith("комментари") or h.startswith("примечани"):
            cut = m.start(); stats[title] = {"cut_heading": strip_tags(m.group(1))[:40],
                                             "kept_chars": cut - start, "dropped_chars": len(text) - cut}
            break
    body = text[start:cut]
    # главы: делим по заголовкам
    pieces = HEAD.split(body)  # [текст, заголовок, текст, заголовок, ...]
    chap, n_before = 0, len(paras)
    for k in range(0, len(pieces), 2):
        chap += 1
        buf = ""
        for c in pieces[k].split("<dd>"):
            c = clean(c)
            if (not c or c.startswith("Источник") or "-----" in c or c.startswith("*")
                    or re.match(r"^[IVXLC\d]+\.?$", c) or not re.search(r"[а-яё]", c)):
                buf = ""
                continue
            if len(c) > HI:  # длинный абзац -> куски по предложениям
                buf = ""
                piece = ""
                for sent in re.split(r"(?<=[.!?…])\s+(?=[А-ЯЁ«—])", c):
                    piece = (piece + " " + sent).strip()
                    if len(piece) >= LO:
                        if len(piece) <= HI:
                            paras.append({"work": title, "chapter": f"{wid}-{chap:02d}", "text": piece})
                        piece = ""
                continue
            buf = (buf + " " + c).strip() if buf else c
            if len(buf) >= LO:
                if len(buf) <= HI:
                    paras.append({"work": title, "chapter": f"{wid}-{chap:02d}", "text": buf})
                buf = ""
    stats[title]["paragraphs"] = len(paras) - n_before
    stats[title]["chapters"] = len({p["chapter"] for p in paras[n_before:]})

# деление блоками по 10 подряд идущих абзацев главы, отдельно в каждом произведении
rng = random.Random(0)
pos = Counter()
for p in paras:
    p["block"] = f"{p['chapter']}-{pos[p['chapter']] // 10:02d}"
    pos[p["chapter"]] += 1
det_frac = N_DET / (len(paras) - N_EVAL_PER_WORK * len(WORKS))
for title in WORKS.values():
    blocks = defaultdict(list)
    for p in paras:
        if p["work"] == title:
            blocks[p["block"]].append(p)
    bl = sorted(blocks); rng.shuffle(bl)
    n_total = sum(len(v) for v in blocks.values())
    n_ev = n_det = 0
    for b in bl:
        if n_ev < N_EVAL_PER_WORK:
            s_ = "eval"; n_ev += len(blocks[b])
        elif n_det < det_frac * (n_total - N_EVAL_PER_WORK):
            s_ = "det"; n_det += len(blocks[b])
        else:
            s_ = "rl"
        for p in blocks[b]:
            p["split"] = s_
    ev = [p for p in paras if p.get("split") == "eval" and p["work"] == title]
    for p in rng.sample(ev, len(ev))[N_EVAL_PER_WORK:]:  # ровно 20 на произведение
        p["split"] = "unused"
rng.shuffle(paras)
for i, p in enumerate(paras):
    p["id"] = i
os.makedirs("data", exist_ok=True)
# готовый корпус из репозитория не затираем: id абзацев связаны с data/situations.jsonl
OUT = "data/paragraphs.jsonl"
if os.path.exists(OUT):
    OUT = "data/paragraphs_rebuilt.jsonl"
with open(OUT, "w", encoding="utf-8") as f:
    for p in paras:
        f.write(json.dumps(p, ensure_ascii=False) + "\n")
if OUT != "data/paragraphs.jsonl":
    same = open(OUT, encoding="utf-8").read() == open("data/paragraphs.jsonl", encoding="utf-8").read()
    print(f"корпус собран в {OUT}: " + ("совпадает с готовым data/paragraphs.jsonl" if same else
          "ОТЛИЧАЕТСЯ от готового (тексты на сайте могли измениться); чтобы работать с ним, "
          "переименуйте его в data/paragraphs.jsonl и заново составьте ситуации (situations.py)"), flush=True)

# что убрал фильтр: старая нарезка пробного прогона (300–800, без отсечения) на отброшенной
# части страниц (после «Комментарии»/«Примечания») — эти абзацы были в старом paragraphs.jsonl
def old_clean(s):
    s = re.sub(r"<sup>.*?</sup>", "", s); s = re.sub(r"<[^>]+>", "", s)
    s = html.unescape(s).replace("\xa0", " "); s = re.sub(r"\s+--\s+", " — ", s)
    s = re.sub(r"^--\s*", "— ", s.strip()); s = re.sub(r'"(\S[^"]*?)"', r"«\1»", s)
    return re.sub(r"\s+", " ", s).strip()
OLD = "../data/paragraphs.jsonl"  # корпус пробного прогона; у студентов его нет — сверка пропускается
old_texts = {json.loads(l)["text"] for l in open(OLD, encoding="utf-8")} if os.path.exists(OLD) else set()
removed = []
for wid, title in WORKS.items():
    text = open(f"{RAW}/text_{wid}.utf8.html", encoding="utf-8").read()
    tail = text[text.index("<dd>"):]
    tail = tail[len(tail) - stats[title]["dropped_chars"]:]
    buf = ""
    for c in (old_clean(x) for x in tail.split("<dd>")):
        if not c or c.startswith("Источник") or re.match(r"^[IVXLC\d]+\.?$", c) or not re.search(r"[а-яё]", c):
            buf = ""; continue
        buf = (buf + " " + c).strip() if buf else c
        if len(buf) >= 300:
            if len(buf) <= 800 and buf in old_texts:
                removed.append({"work": title, "text": buf})
            buf = ""
with open("data/removed_old_paragraphs.jsonl", "w", encoding="utf-8") as f:
    for r in removed:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
stats["_old_paragraphs_from_dropped_part"] = Counter(r["work"] for r in removed)
stats["_splits"] = Counter(p["split"] for p in paras)
stats["_lengths"] = {"min": min(len(p["text"]) for p in paras), "median": sorted(len(p["text"]) for p in paras)[len(paras)//2], "max": max(len(p["text"]) for p in paras)}
stats["_splits_by_work"] = {s: Counter(p["work"] for p in paras if p["split"] == s) for s in ["det", "rl", "eval"]}
json.dump(stats, open("data/prep_stats.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps(stats, ensure_ascii=False, indent=1))
