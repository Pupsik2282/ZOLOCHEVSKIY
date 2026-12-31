#!/usr/bin/env python3
"""Обучение GPT с нуля на нашем корпусе."""
import json
import sys
import time
from pathlib import Path

# ← фикс: добавляем папку скрипта в sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch
from tokenizers import Tokenizer

from C_model import GPT, GPTConfig

# ---------- Конфиг ----------
SCRIPT_DIR = Path(__file__).resolve().parent
DATA_FILE = SCRIPT_DIR / "1.txt"
TOKENIZER_FILE = SCRIPT_DIR / "tiny_gpt" / "tokenizer.json"
OUT_DIR = SCRIPT_DIR / "tiny_gpt"
OUT_DIR.mkdir(exist_ok=True)

BLOCK_SIZE = 256            # длина контекста
BATCH_SIZE = 8             # батчей за шаг
MAX_STEPS = 5000            # сколько шагов обучать
LR = 2e-4                   # learning rate
WARMUP = 200                # warmup шагов
EVAL_EVERY = 250
EVAL_STEPS = 20
SEED = 42

torch.manual_seed(SEED)
np.random.seed(SEED)
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Устройство: {device}")

# ---------- Данные ----------
print("Загружаю токенизатор...")
tok = Tokenizer.from_file(str(TOKENIZER_FILE))
vocab_size = tok.get_vocab_size()
print(f"Словарь: {vocab_size}")

print("Токенизирую корпус...")
text = DATA_FILE.read_text(encoding="utf-8")
ids = tok.encode(text).ids
data = np.array(ids, dtype=np.int32)
print(f"Токенов всего: {len(data):,}")

# ---------- 🆕 Маскирование loss для диалогов ----------
USER_ID = tok.token_to_id("<|user|>")
ASSIST_ID = tok.token_to_id("<|assistant|>")
if USER_ID is None or ASSIST_ID is None:
    print("⚠️  В токенизаторе нет <|user|>/<|assistant|> — маскирование ОТКЛЮЧЕНО")
    print("    Переучи токенизатор: py C_train_tokenizer.py (с добавленными спецтокенами)")
    mask = np.ones(len(data), dtype=np.int32)  # учим всё подряд
else:
    print(f"✅ Спецтокены найдены: user={USER_ID}, assistant={ASSIST_ID}")
    # 1 если токен относится к ответу (или <|assistant|>), 0 — к user
    mask = np.zeros(len(data), dtype=np.int32)
    in_assistant = False
    for i, token in enumerate(data):
        if token == USER_ID:
            in_assistant = False
        elif token == ASSIST_ID:
            in_assistant = True
        if in_assistant:
            mask[i] = 1
    print(f"   Assistant-токенов: {int(mask.sum()):,} ({100*mask.mean():.1f}%)")
    print(f"   User-токенов:      {len(data) - int(mask.sum()):,} ({100*(1-mask.mean()):.1f}%)")

# Целевой массив: там где user → -100 (пропустить loss)
target = data.copy().astype(np.int32)
target[mask == 0] = -100

# Разбиваем на train/val (90/10) — синхронно data и target
n = int(0.9 * len(data))
train_data, val_data = data[:n], data[n:]
train_target, val_target = target[:n], target[n:]
print(f"Train: {len(train_data):,}, Val: {len(val_data):,}")

def get_batch(split: str, block_size: int, batch_size: int):
    """Берёт случайный батч (x, y) из данных. y уже с маской (-100 на user-токенах)."""
    if split == "train":
        d, t = train_data, train_target
    else:
        d, t = val_data, val_target
    ix = np.random.randint(0, len(d) - block_size - 1, size=batch_size)
    x = np.stack([d[i:i + block_size] for i in ix])
    y = np.stack([t[i + 1:i + 1 + block_size] for i in ix])   # ← target, а не data!
    return torch.from_numpy(x).long().to(device), torch.from_numpy(y).long().to(device)

# ---------- Модель ----------
cfg = GPTConfig(
    vocab_size=vocab_size,
    block_size=BLOCK_SIZE,
    n_embd=128,
    n_layer=4,
    n_head=4,
    dropout=0.1,
)
model = GPT(cfg).to(device)
print(f"Параметров: {model.num_params():,}")

# ---------- Оптимизатор + scheduler ----------
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, betas=(0.9, 0.95), weight_decay=0.01)

def lr_lambda(step):
    if step < WARMUP:
        return step / max(1, WARMUP)
    # cosine decay до 10% от LR
    progress = (step - WARMUP) / max(1, MAX_STEPS - WARMUP)
    return 0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * progress))

scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

@torch.no_grad()
def estimate_loss():
    model.eval()
    out = {}
    for split in ("train", "val"):
        losses = []
        for _ in range(EVAL_STEPS):
            x, y = get_batch(split, BLOCK_SIZE, BATCH_SIZE)
            _, loss = model(x, y)
            losses.append(loss.item())
        out[split] = float(np.mean(losses))
    model.train()
    return out

# ---------- Обучение ----------
print(f"\nНачинаю обучение: {MAX_STEPS} шагов, batch={BATCH_SIZE}, block={BLOCK_SIZE}")
print(f"Ожидаемое время на CPU: {MAX_STEPS * 0.05 / 60:.0f}–{MAX_STEPS * 0.2 / 60:.0f} мин\n")

t0 = time.time()
best_val = float("inf")
losses_log = []

for step in range(MAX_STEPS):
    if step % EVAL_EVERY == 0 or step == MAX_STEPS - 1:
        losses = estimate_loss()
        elapsed = time.time() - t0
        log = {
            "step": step,
            "train": round(losses["train"], 4),
            "val": round(losses["val"], 4),
            "lr": round(optimizer.param_groups[0]["lr"], 6),
            "elapsed_s": round(elapsed, 1),
        }
        losses_log.append(log)
        print(f"step {step:4d} | train {log['train']:.4f} | val {log['val']:.4f} | "
              f"lr {log['lr']:.6f} | {log['elapsed_s']:.0f}s")
        if losses["val"] < best_val:
            best_val = losses["val"]
            torch.save({
                "model_state": model.state_dict(),
                "config": vars(cfg),
                "step": step,
                "val_loss": best_val,
            }, OUT_DIR / "best.pt")

    # --- шаг обучения ---
    x, y = get_batch("train", BLOCK_SIZE, BATCH_SIZE)
    _, loss = model(x, y)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    scheduler.step()

# Финальное сохранение
torch.save({
    "model_state": model.state_dict(),
    "config": vars(cfg),
    "step": MAX_STEPS,
}, OUT_DIR / "final.pt")

# Сохранить лог
(OUT_DIR / "loss_log.json").write_text(
    json.dumps(losses_log, ensure_ascii=False, indent=2), encoding="utf-8"
)

print(f"\n✅ Обучение завершено за {time.time() - t0:.0f}с")
print(f"   Лучший val loss: {best_val:.4f}")
print(f"   Модели: {OUT_DIR / 'best.pt'}, {OUT_DIR / 'final.pt'}")
print(f"   Лог:    {OUT_DIR / 'loss_log.json'}")
