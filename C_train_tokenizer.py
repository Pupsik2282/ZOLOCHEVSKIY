#!/usr/bin/env python3
"""Обучает BPE-токенизатор с правильным decoder (маркер конца слова)."""
import sys
from pathlib import Path

from tokenizers import Tokenizer, decoders
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.trainers import BpeTrainer

# Путь к скрипту (чтобы работало из любой папки)
SCRIPT_DIR = Path(__file__).resolve().parent
INPUT = SCRIPT_DIR  / "1.txt"
OUT_DIR = SCRIPT_DIR / "tiny_gpt"
OUT_DIR.mkdir(exist_ok=True)
OUT_FILE = OUT_DIR / "tokenizer.json"

if not INPUT.exists():
    raise SystemExit(f"❌ Не найден {INPUT}. Сначала собери датасет.")

VOCAB_SIZE = 3000

# 🔑 Ключевое отличие: end_of_word_suffix + BPEDecoder
tokenizer = Tokenizer(BPE(unk_token="<unk>"))
tokenizer.pre_tokenizer = Whitespace()
tokenizer.decoder = decoders.BPEDecoder(suffix="</w>")   # ← вот это

trainer = BpeTrainer(
    vocab_size=VOCAB_SIZE,
    special_tokens=["<pad>", "<unk>", "<bos>", "<eos>",
                    "<|user|>", "<|assistant|>", "<|end|>"],     # ← все три спецтокена!
    min_frequency=2,
    end_of_word_suffix="</w>",
    show_progress=True,
)

print(f"Обучаю BPE на {INPUT} ...")
tokenizer.train([str(INPUT)], trainer)
tokenizer.save(str(OUT_FILE))

# Статистика
vocab = tokenizer.get_vocab()
print(f"\n✅ Сохранено: {OUT_FILE}")
print(f"   Словарь: {len(vocab)} токенов")

# Проверка: как теперь кодируется и декодируется
sample = "Сегодня стрим в 20:00, не пропустите!"
enc = tokenizer.encode(sample)
print(f"\nПример:")
print(f"   Текст:   {sample!r}")
print(f"   Токены:  {enc.tokens}")
print(f"   IDs:     {enc.ids}")
print(f"   Decode:  {tokenizer.decode(enc.ids)!r}")

# Проверка, что decode == оригинал
ok = tokenizer.decode(enc.ids) == sample
print(f"\n{'✅' if ok else '❌'} Decode совпадает с оригиналом: {ok}")
