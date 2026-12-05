"""GRPO + LoRA (TRL + Unsloth, без vLLM): Gemma 4 E2B учится, чтобы детектор говорил «человек».
Промпт: «Напиши абзац … в стиле Достоевского. Ситуация: {situation}…» (ситуации rl-части).
Награда = P(человек) детектора по сгенерированному тексту.
MIN_WORDS > 0: текст короче MIN_WORDS слов получает награду 0 (закрывает дыру «пустой ответ»,
найденную в первом запуске без порога: у пустого текста P = сигмоида свободного члена = 0,46). 8 генераций на ситуацию, 2 ситуации на шаг.

Переменные: MAX_STEPS, TIME_BUDGET_MIN (страховка по времени), DETECTOR, OUT, TAG,
INIT_ADAPTER (раунд 2: продолжить с адаптера раунда 1), N_RL_TEXTS.
Пишет: {OUT}/reward_log.csv, {OUT}/completions.jsonl, {OUT}/lora_adapter/,
       data/eval_{TAG}.jsonl (1 текст на eval-ситуацию), data/rl_after_{TAG}.jsonl (тексты для детектора раунда 2).
"""
import csv, json, os, random, time
import joblib, torch
from common import load_jsonl, save_jsonl, load_model, messages, generate, MAX_NEW

MAX_STEPS = int(os.environ.get("MAX_STEPS", 300))
BUDGET = float(os.environ.get("TIME_BUDGET_MIN", 70)) * 60
OUT = os.environ.get("OUT", "outputs_r1")
TAG = os.environ.get("TAG", "r1")
DETECTOR = os.environ.get("DETECTOR", "data/detector_r1.joblib")
INIT = os.environ.get("INIT_ADAPTER") or None
MIN_WORDS = int(os.environ.get("MIN_WORDS", 0))
GRAD_CKPT = os.environ.get("GRAD_CKPT", "unsloth")  # "0" — без gradient checkpointing
N_RL_TEXTS = int(os.environ.get("N_RL_TEXTS", 300))
os.makedirs(OUT, exist_ok=True)
detector = joblib.load(DETECTOR)
sit = load_jsonl("data/situations.jsonl")
rl = [s for s in sit if s["split"] == "rl"]
ev = sorted([s for s in sit if s["split"] == "eval"], key=lambda s: s["id"])
print(f"detector {DETECTOR}, init adapter {INIT}, rl situations {len(rl)}, max_steps {MAX_STEPS}, "
      f"min_words {MIN_WORDS}, grad_ckpt {GRAD_CKPT}", flush=True)

t_load = time.time()
model, tok = load_model(max_seq_length=1024, lora_rank=16, adapter=INIT,
                        grad_ckpt=False if GRAD_CKPT == "0" else GRAD_CKPT)
print(f"model load {time.time() - t_load:.0f}s", flush=True)

from datasets import Dataset
from trl import GRPOConfig, GRPOTrainer
from transformers import TrainerCallback

ds = Dataset.from_list([{"prompt": messages(s["situation"]), "sid": s["id"], "situation": s["situation"]} for s in rl])
STATE = {"step": 0}
comp_f = open(f"{OUT}/completions.jsonl", "w", encoding="utf-8")


def detector_reward(prompts, completions, sid=None, situation=None, **kw):
    texts = [c[0]["content"].strip() for c in completions]
    p_det = detector.predict_proba(texts)[:, 1]
    probs = [float(p) if len(t.split()) >= MIN_WORDS else 0.0 for t, p in zip(texts, p_det)]
    for i, (t, r) in enumerate(zip(texts, probs)):
        comp_f.write(json.dumps({"step": STATE["step"], "sid": sid[i], "situation": situation[i],
                                 "reward": float(r), "p_det": float(p_det[i]), "len_chars": len(t),
                                 "n_words": len(t.split()), "text": t}, ensure_ascii=False) + "\n")
    comp_f.flush()
    return [float(r) for r in probs]


class LogCB(TrainerCallback):
    def __init__(self):
        self.f = open(f"{OUT}/reward_log.csv", "w", newline="")
        self.w = None
        self.t = self.t0 = time.time()

    def on_step_begin(self, args, state, control, **kw):
        STATE["step"] = state.global_step

    def on_log(self, args, state, control, logs=None, **kw):
        if not logs or "reward" not in logs:
            return
        now = time.time()
        row = {"step": state.global_step, "step_time_s": round(now - self.t, 2), "elapsed_s": round(now - self.t0),
               "gpu_max_alloc_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
               "gpu_max_reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 2)}
        self.t = now
        row.update({k: v for k, v in logs.items() if isinstance(v, (int, float))})
        if self.w is None:
            self.w = csv.DictWriter(self.f, fieldnames=list(row.keys()), extrasaction="ignore")
            self.w.writeheader()
        self.w.writerow(row); self.f.flush()
        print(f"step {row['step']} reward {logs['reward']:.3f} "
              f"len {logs.get('completions/mean_length', float('nan')):.0f} t {row['step_time_s']}s "
              f"elapsed {row['elapsed_s']}s mem {row['gpu_max_reserved_gib']}GiB", flush=True)
        if now - self.t0 > BUDGET:
            print(f"TIME BUDGET reached at step {state.global_step}", flush=True)
            control.should_training_stop = True


cfg = GRPOConfig(
    temperature=1.0, top_p=0.95, top_k=64,
    learning_rate=5e-5, weight_decay=0.001, warmup_ratio=0.05, lr_scheduler_type="linear",
    optim="adamw_8bit", logging_steps=1,
    per_device_train_batch_size=4, gradient_accumulation_steps=4, num_generations=8,  # 16 текстов = 2 ситуации на шаг; backward по 4 (память)
    max_prompt_length=256, max_completion_length=MAX_NEW,
    max_steps=MAX_STEPS, save_steps=100, report_to="none", output_dir=f"{OUT}/ckpt",
    epsilon=0.2, epsilon_high=0.28, loss_type="bnpo", mask_truncated_completions=False,
    seed=0,
)
trainer = GRPOTrainer(model=model, processing_class=tok, reward_funcs=[detector_reward],
                      args=cfg, train_dataset=ds, callbacks=[LogCB()])
t0 = time.time()
trainer.train()
print(f"TRAIN TIME {time.time() - t0:.0f}s, steps {trainer.state.global_step}, "
      f"peak alloc {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB, "
      f"peak reserved {torch.cuda.max_memory_reserved() / 2**30:.2f} GiB", flush=True)
model.save_pretrained(f"{OUT}/lora_adapter")
tok.save_pretrained(f"{OUT}/lora_adapter")

t1 = time.time()
outs = generate(model, tok, [s["situation"] for s in ev], n=1)
save_jsonl(f"data/eval_{TAG}.jsonl", [{"id": s["id"], "work": s["work"], "situation": s["situation"], "text": o[0]}
                                      for s, o in zip(ev, outs)])
sub = random.Random(2).sample(rl, N_RL_TEXTS)
outs = generate(model, tok, [s["situation"] for s in sub], n=1)
save_jsonl(f"data/rl_after_{TAG}.jsonl", [{"id": s["id"], "situation": s["situation"], "text": o[0]}
                                          for s, o in zip(sub, outs)])
print(f"post-RL generation {time.time() - t1:.0f}s. ALL DONE", flush=True)
