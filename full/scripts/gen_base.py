"""Обычная Gemma 4 E2B (без LoRA) пишет абзацы по ситуациям.
  det  -> data/ai_det.jsonl     (1 текст на ситуацию: класс «нейросеть» для детектора)
  eval -> data/eval_base.jsonl  (8 текстов на ситуацию: «как есть» = первый, «лучший из 8»)
Запуск (ollama остановлена): ./run.sh scripts/gen_base.py"""
import time, torch
from common import load_jsonl, save_jsonl, load_model, generate

sit = load_jsonl("data/situations.jsonl")
det = [s for s in sit if s["split"] == "det"]
ev = sorted([s for s in sit if s["split"] == "eval"], key=lambda s: s["id"])
t0 = time.time()
model, tok = load_model(peft=False)
t1 = time.time()
outs = generate(model, tok, [s["situation"] for s in det], n=1)
save_jsonl("data/ai_det.jsonl", [{"id": s["id"], "situation": s["situation"], "text": o[0]} for s, o in zip(det, outs)])
t2 = time.time()
outs = generate(model, tok, [s["situation"] for s in ev], n=8)
save_jsonl("data/eval_base.jsonl", [{"id": s["id"], "work": s["work"], "situation": s["situation"], "texts": o}
                                    for s, o in zip(ev, outs)])
t3 = time.time()
print(f"load {t1 - t0:.0f}s, det gen {len(det)} texts {t2 - t1:.0f}s, eval gen {8 * len(ev)} texts {t3 - t2:.0f}s, "
      f"peak alloc {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB, "
      f"peak reserved {torch.cuda.max_memory_reserved() / 2**30:.2f} GiB", flush=True)
