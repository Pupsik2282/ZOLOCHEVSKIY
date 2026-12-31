#!/usr/bin/env python3
"""Генерация текста обученной моделью с нуля."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
from tokenizers import Tokenizer

from C_model import GPT, GPTConfig

OUT_DIR = Path(__file__).resolve().parent / "tiny_gpt"
CHECKPOINT = OUT_DIR / "best.pt"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print("Загружаю модель...")
ckpt = torch.load(CHECKPOINT, map_location=DEVICE, weights_only=True)
cfg = GPTConfig(**ckpt["config"])
model = GPT(cfg).to(DEVICE)
model.load_state_dict(ckpt["model_state"])
model.eval()

tok = Tokenizer.from_file(str(OUT_DIR / "tokenizer.json"))
print(f"Загружено: шаг {ckpt['step']}, val loss {ckpt['val_loss']:.4f}\n")


def generate(prompt: str, max_new_tokens=80, temperature=0.9, top_k=50, seed=None):
    if seed is not None:
        torch.manual_seed(seed)
    ids = tok.encode(prompt).ids
    if not ids:
        ids = [tok.token_to_id("<bos>")]
    x = torch.tensor([ids], dtype=torch.long, device=DEVICE)
    out = model.generate(x, max_new_tokens=max_new_tokens, temperature=temperature, top_k=top_k)
    return tok.decode(out[0].tolist())


prompts = [
    "Сегодня стрим",
    "Ребят,",
    "Всем привет!",
    "Срочно!",
    "Скрипт для",
    "Новый моб",
    "В майнкрафт",
    "",
]

print("=" * 70)
print("ГЕНЕРАЦИИ (temperature=0.9, top_k=50, seed=42)")
print("=" * 70)
for p in prompts:
    out = generate(p, max_new_tokens=80, temperature=0.9, top_k=50, seed=42)
    print(f"\n>>> {p!r}")
    print(out.replace("\n", " "))

print("\n" + "=" * 70)
print("ЭФФЕКТ ТЕМПЕРАТУРЫ (один и тот же промпт)")
print("=" * 70)
prompt = "Сегодня стрим"
for temp in (0.3, 0.7, 1.0, 1.5):
    out = generate(prompt, max_new_tokens=60, temperature=temp, top_k=50, seed=42)
    print(f"\n[T={temp}] {out[:200].replace(chr(10), ' ')}")
