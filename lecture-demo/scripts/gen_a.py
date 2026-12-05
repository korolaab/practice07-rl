"""Генератор A — ruGPT-3 small: продолжает начало каждого настоящего абзаца (prefix, ~150 символов).
Выход: data/fake_a.jsonl (id абзаца-человека, continuation, text_raw = prefix + продолжение).
Запуск (GPU, ollama остановлена): ./run.sh scripts/gen_a.py [LIMIT]"""
import re, sys, time, torch
DEV = "cuda" if torch.cuda.is_available() else "cpu"
from transformers import AutoTokenizer, AutoModelForCausalLM
from common_l07 import GEN_A, load_jsonl, save_jsonl, join, clean_cont

LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else None
rows = load_jsonl("data/human.jsonl")[:LIMIT]
t0 = time.time()
tok = AutoTokenizer.from_pretrained(GEN_A)
tok.padding_side = "left"; tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(GEN_A, dtype=torch.float16).to(DEV).eval()
torch.manual_seed(0)
out, B = [], 64
for i in range(0, len(rows), B):
    chunk = rows[i:i + B]
    enc = tok([r["prefix"] for r in chunk], return_tensors="pt", padding=True).to(DEV)
    with torch.no_grad():
        g = model.generate(**enc, max_new_tokens=200, do_sample=True, temperature=0.9, top_p=0.95,
                           top_k=50, repetition_penalty=1.15, pad_token_id=tok.eos_token_id)
    new = g[:, enc["input_ids"].shape[1]:]
    for r, full_ids, ids in zip(chunk, g, new):
        # декодируем целиком (начало + продолжение), чтобы не ломать слово на стыке
        full = re.sub(r"\s+", " ", tok.decode(full_ids, skip_special_tokens=True)).strip()
        p = re.sub(r"\s+", " ", r["prefix"]).strip()
        if full.startswith(p):
            c = full[len(p):]; text = full
        else:
            c = clean_cont(r["prefix"], tok.decode(ids, skip_special_tokens=True)); text = join(r["prefix"], c)
        out.append({"id": r["id"], "gen": "A", "continuation": c.strip(), "text_raw": text,
                    "n_new_tokens": int((ids != tok.eos_token_id).sum())})
    print(f"A {i + len(chunk)}/{len(rows)}  {time.time() - t0:.0f}s", flush=True)
    if i == 0:
        for o in out[:3]:
            print("  >>", o["text_raw"][:400], flush=True)
save_jsonl("data/fake_a.jsonl", out)
print(f"gen A done: {len(out)} texts, {time.time() - t0:.0f}s, peak {(torch.cuda.max_memory_allocated() / 2**30 if DEV == 'cuda' else 0):.2f} GiB", flush=True)
