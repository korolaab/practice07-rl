"""Генератор B — Gemma 4 E4B (instruct): продолжает начало абзаца «в стиле автора» по промпту.
Выход: data/fake_b.jsonl. Запуск (GPU, ollama остановлена): ./run.sh scripts/gen_b.py [LIMIT]"""
import sys, time, torch
DEV = "cuda" if torch.cuda.is_available() else "cpu"
from transformers import AutoTokenizer, AutoModelForImageTextToText
from common_l07 import GEN_B, load_jsonl, save_jsonl, join, clean_cont, prompt_b

LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else None
rows = load_jsonl("data/human.jsonl")[:LIMIT]
t0 = time.time()
tok = AutoTokenizer.from_pretrained(GEN_B)
tok.padding_side = "left"
try:
    model = AutoModelForImageTextToText.from_pretrained(GEN_B, dtype=torch.bfloat16, device_map=DEV).eval()
except Exception as e:  # запасной путь: текстовая часть
    print("ImageTextToText failed:", e, flush=True)
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(GEN_B, dtype=torch.bfloat16, device_map=DEV).eval()
print(f"loaded {time.time() - t0:.0f}s, {(torch.cuda.memory_allocated() / 2**30 if DEV == 'cuda' else 0):.2f} GiB", flush=True)
torch.manual_seed(0)
out, B = [], 48
for i in range(0, len(rows), B):
    chunk = rows[i:i + B]
    texts = [tok.apply_chat_template([{"role": "user", "content": prompt_b(r)}], tokenize=False,
                                     add_generation_prompt=True) for r in chunk]
    if i == 0:
        print("PROMPT >>", texts[0], flush=True)
    enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(DEV)
    with torch.no_grad():
        g = model.generate(**enc, max_new_tokens=256, do_sample=True, temperature=1.0, top_p=0.95, top_k=64)
    new = g[:, enc["input_ids"].shape[1]:]
    for r, ids in zip(chunk, new):
        rawc = tok.decode(ids, skip_special_tokens=True)
        c = clean_cont(r["prefix"], rawc)
        out.append({"id": r["id"], "gen": "B", "continuation": c, "text_raw": join(r["prefix"], c),
                    "n_new_tokens": int((ids != tok.pad_token_id).sum()), "raw_output": rawc})
    print(f"B {i + len(chunk)}/{len(rows)}  {time.time() - t0:.0f}s  peak {(torch.cuda.max_memory_allocated() / 2**30 if DEV == 'cuda' else 0):.2f} GiB", flush=True)
    if i == 0:
        for o in out[:3]:
            print("  >>", repr(o["raw_output"][:300]), flush=True)
    save_jsonl("data/fake_b.jsonl", out)
print(f"gen B done: {len(out)} texts, {time.time() - t0:.0f}s", flush=True)
