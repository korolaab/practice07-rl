"""Общее: промпт «абзац по ситуации», нормализация текста для детектора, модель, генерация."""
import json, re

MODEL = "unsloth/gemma-4-E2B-it"  # копия google/gemma-4-E2B-it от Unsloth
PROMPT = ("Напиши абзац (5–7 предложений) художественной прозы в стиле Достоевского. "
          "Ситуация: {situation}. Выведи только текст.")
MAX_NEW = 400  # токенов на ответ; при 320 обрезалось 31 % абзацев (5–7 предложений ~ 700–1000 символов)


def load_jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]


def save_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def norm(s):
    """Перед детектором — одинаково для человека и нейросети: нижний регистр, ё->е, пробелы.
    (Пунктуацию TF-IDF и так не видит: токены — слова из 2+ букв.)"""
    s = s.lower().replace("ё", "е")
    return re.sub(r"\s+", " ", s).strip()


def messages(situation):
    return [{"role": "user", "content": PROMPT.format(situation=situation)}]


def load_model(max_seq_length=1024, lora_rank=16, peft=True, adapter=None, grad_ckpt="unsloth"):
    from unsloth import FastVisionModel
    model, tok = FastVisionModel.from_pretrained(
        model_name=MODEL, max_seq_length=max_seq_length,
        load_in_4bit=False, fast_inference=False,
    )
    if peft or adapter:
        model = FastVisionModel.get_peft_model(
            model, r=lora_rank,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            lora_alpha=lora_rank * 2, use_gradient_checkpointing=grad_ckpt, random_state=3407,
        )
    if adapter:  # продолжить с готового адаптера (раунд 2 / оценка)
        from safetensors.torch import load_file
        from peft import set_peft_model_state_dict
        sd = load_file(f"{adapter}/adapter_model.safetensors")
        res = set_peft_model_state_dict(model, sd)
        unexp = getattr(res, "unexpected_keys", [])
        lora_missing = [k for k in getattr(res, "missing_keys", []) if "lora_" in k]
        print(f"adapter {adapter}: {len(sd)} tensors, unexpected {len(unexp)}, missing lora {len(lora_missing)}", flush=True)
        assert not unexp and not lora_missing, (unexp[:5], lora_missing[:5])
    return model, tok


def generate(model, tok, situations, n=1, max_new_tokens=MAX_NEW, batch=32, temperature=1.0):
    """Возвращает список списков: n текстов на каждую ситуацию, и долю обрезанных по max_new_tokens."""
    import torch
    from unsloth import FastVisionModel
    FastVisionModel.for_inference(model)
    t = getattr(tok, "tokenizer", tok)
    t.padding_side = "left"
    flat = [s for s in situations for _ in range(n)]
    outs, trunc = [], 0
    for i in range(0, len(flat), batch):
        texts = [tok.apply_chat_template(messages(s), tokenize=False, add_generation_prompt=True)
                 for s in flat[i:i + batch]]
        enc = t(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        with torch.no_grad():
            g = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=True,
                               temperature=temperature, top_p=0.95, top_k=64, use_cache=True)
        g = g[:, enc["input_ids"].shape[1]:]
        pad = t.pad_token_id
        trunc += int(((g != pad).sum(1) >= max_new_tokens).sum())
        outs += [s.strip() for s in t.batch_decode(g, skip_special_tokens=True)]
        print(f"gen {i + len(texts)}/{len(flat)}", flush=True)
    print(f"truncated at {max_new_tokens} tokens: {trunc}/{len(flat)}", flush=True)
    return [outs[j * n:(j + 1) * n] for j in range(len(situations))]
