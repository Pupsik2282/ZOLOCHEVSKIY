import discord
from discord.ext import commands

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

def generate(prompt: str, max_new_tokens=80, temperature=0.9, top_k=50,
             repetition_penalty=1.3, no_repeat_ngram_size=3, seed=None,
             stop_tokens=None):
    if seed is not None:
        torch.manual_seed(seed)
    if stop_tokens is None:
        stop_tokens = [tok.token_to_id("<|end|>"), tok.token_to_id("<|user|>")]

    ids = tok.encode(prompt).ids
    if not ids:
        ids = [tok.token_to_id("<bos>")]
    x = torch.tensor([ids], dtype=torch.long, device=DEVICE)
    out = model.generate(x, max_new_tokens=max_new_tokens, temperature=temperature,
                         top_k=top_k, repetition_penalty=repetition_penalty,
                         no_repeat_ngram_size=no_repeat_ngram_size)
    # 🆕 Обрезать по стоп-токену
    tokens = out[0].tolist()
    for stop_id in stop_tokens:
        if stop_id is not None and stop_id in tokens[len(ids):]:
            idx = tokens.index(stop_id, len(ids))
            tokens = tokens[:idx + 1]
            break
    return tok.decode(tokens, skip_special_tokens=False)



intents = discord.Intents.default()
intents.message_content = True

bot = commands.Bot(command_prefix='!', intents=intents)

@bot.event
async def on_message(message):
    out = generate(message.content, max_new_tokens=80, temperature=0.5, top_k=20,
               repetition_penalty=1.3, no_repeat_ngram_size=3, seed=42)
    
    if message.author == bot.user:
        return

    await message.channel.send(out.replace("\n", " "))

bot.run('MTU4NzU2NTkyMzEzMTQ2MTkxNw.Gcae7R.qP0tO22bNOTE_mjr0LOc4Gl61mZxJOGDaDoxNs')
