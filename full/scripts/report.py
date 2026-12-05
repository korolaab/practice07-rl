"""График награды и длины + примеры текстов по шагам из {OUT}/."""
import os, random
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import load_jsonl

OUT = os.environ.get("OUT", "outputs_r1")
log = pd.read_csv(f"{OUT}/reward_log.csv")
lencol = "completions/mean_length"
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(log["step"], log["reward"], color="#9aa6b2", lw=1, label="за шаг")
ax[0].plot(log["step"], log["reward"].rolling(10, min_periods=1).mean(), color="#2a6fdb", lw=2, label="скользящее среднее (10)")
ax[0].set_xlabel("шаг GRPO"); ax[0].set_ylabel("средняя награда = P(«человек»)"); ax[0].set_ylim(0, 1)
ax[0].legend(frameon=False); ax[0].set_title(f"Награда ({OUT})")
if lencol in log:
    ax[1].plot(log["step"], log[lencol], color="#d9822b", lw=1.5)
    ax[1].set_xlabel("шаг GRPO"); ax[1].set_ylabel("средняя длина ответа, токенов"); ax[1].set_title("Длина ответа")
for a in ax:
    a.spines[["top", "right"]].set_visible(False); a.grid(alpha=.25)
fig.tight_layout(); fig.savefig(f"{OUT}/reward.png", dpi=130)

comps = load_jsonl(f"{OUT}/completions.jsonl")
steps = sorted({c["step"] for c in comps})
want = sorted({s for s in [0, 10, 25, 50, 75, 100, 150, 200, 250] if s in steps} | {steps[-1]})
random.seed(1)
lines = ["# Примеры текстов по шагам GRPO\n",
         "Награда = P(«человек») от детектора. Для каждого шага — 4 случайных текста из батча (16 текстов = 2 ситуации × 8).\n"]
for s in want:
    cs = [c for c in comps if c["step"] == s]
    m = sum(c["reward"] for c in cs) / len(cs)
    ml = sum(c["len_chars"] for c in cs) / len(cs)
    lines.append(f"\n## Шаг {s} (средняя награда {m:.3f}, средняя длина {ml:.0f} симв.)\n")
    for c in random.sample(cs, min(4, len(cs))):
        t = c["text"].replace("\n", " / ")
        lines.append(f"- **{c['reward']:.3f}**, {c['len_chars']} симв. Ситуация: _{c['situation']}_\n  {t[:900]}\n")
open(f"{OUT}/examples_by_step.md", "w", encoding="utf-8").write("".join(lines))
print("ok", want)
