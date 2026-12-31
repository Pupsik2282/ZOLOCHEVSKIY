#!/usr/bin/env python3
"""
Скачивает литературу с Wikisource и извлекает диалоги.
v1.3 — вежливая версия: контактный User-Agent, обработка 429, maxlag, джиттер.
"""
import argparse
import html as html_module
import json
import os
import random
import re
import sys
import time
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from requests.exceptions import HTTPError, ConnectionError as ReqConnectionError, Timeout
from urllib3.util.retry import Retry

API_URL = "https://ru.wikisource.org/w/api.php"

# ⚠️ ВАЖНО: замени email на свой реальный — этого требует политика Wikimedia
CONTACT_EMAIL = "pupsiii867@gmail.com"
CONTACT_URL = "https://discord.com/oauth2/authorize?client_id=1587565923131461917&permissions=8&integration_type=0&scope=bot"

HEADERS = {
    "User-Agent": (
        f"LiteratureToDialogues/1.3 "
        f"({CONTACT_URL}; {CONTACT_EMAIL}) "
        f"python-requests/2.31.0"
    ),
    "Accept": "application/json",
    "Accept-Language": "ru-RU,ru;q=0.9,en;q=0.8",
}

OUT_DIR = Path("literature_dialogues")
OUT_DIR.mkdir(exist_ok=True)

META_MARKERS = [
    "az.lib.ru", "Источник:", "комедия",
    "Действие первое", "Действие второе", "Действие третье",
    "Явление", "1836", "1842",
]


# ---------- Сессия ----------

def make_session(retries: int = 3) -> requests.Session:
    """Сессия с повторами. Retries небольшие — 429 обрабатываем вручную."""
    session = requests.Session()
    strategy = Retry(
        total=retries,
        backoff_factor=2,          # 2с, 4с, 8с
        status_forcelist=[500, 502, 503, 504],  # 429 — НЕ здесь, обрабатываем сами
        allowed_methods=["GET"],
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=strategy)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update(HEADERS)
    return session


# ---------- HTTP с обработкой 429 ----------

def polite_get(session: requests.Session, params: dict,
               max_429_retries: int = 5, base_wait: float = 10.0):
    """
    Вежливый GET:
      - maxlag=5 (MediaWiki API)
      - при 429 читает Retry-After и ждёт
      - при повторных 429 — экспоненциальный backoff
    Возвращает response или None.
    """
    params = dict(params)
    params.setdefault("maxlag", 5)     # 🆕 вежливый параметр

    for attempt in range(max_429_retries):
        try:
            r = session.get(API_URL, params=params, timeout=30)
        except (ReqConnectionError, Timeout) as e:
            wait = base_wait * (2 ** attempt) + random.uniform(0, 3)
            print(f"   ⚠️  {type(e).__name__}: ждём {wait:.0f}с (попытка {attempt + 1}/{max_429_retries})")
            time.sleep(wait)
            continue

        if r.status_code == 429:
            # Читаем Retry-After (секунды или HTTP-дата)
            ra = r.headers.get("Retry-After")
            if ra and ra.isdigit():
                wait = int(ra) + random.uniform(1, 3)
            else:
                wait = base_wait * (2 ** attempt) + random.uniform(2, 5)
            print(f"   ⏳ 429 Too Many Requests: ждём {wait:.0f}с (попытка {attempt + 1}/{max_429_retries})")
            time.sleep(wait)
            continue

        if r.status_code == 503:
            ra = r.headers.get("Retry-After")
            wait = int(ra) if (ra and ra.isdigit()) else base_wait
            print(f"   ⏳ 503 Service Unavailable: ждём {wait:.0f}с")
            time.sleep(wait + random.uniform(0, 2))
            continue

        return r

    print(f"   ❌ Не удалось после {max_429_retries} попыток")
    return None


# ---------- HTML → текст ----------

def html_to_text(html: str) -> str:
    """HTML → plain text."""
    html = re.sub(r"<script.*?</script>", "", html, flags=re.DOTALL | re.IGNORECASE)
    html = re.sub(r"<style.*?</style>", "", html, flags=re.DOTALL | re.IGNORECASE)

    block_tags = r"p|div|dd|dt|li|ul|ol|dl|h[1-6]|tr|td|th|blockquote|pre|poem|section|article"
    html = re.sub(rf"</(?:{block_tags})>", "\n", html, flags=re.IGNORECASE)
    html = re.sub(rf"<(?:{block_tags})[^>]*>", "\n", html, flags=re.IGNORECASE)
    html = re.sub(r"<br\s*/?>", "\n", html, flags=re.IGNORECASE)

    html = re.sub(r"<[^>]+>", "", html)
    text = html_module.unescape(html)
    text = text.replace("\u00a0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# ---------- Загрузка ----------

def fetch_page_text(session: requests.Session, title: str, delay: float = 3.0) -> str | None:
    """Скачивает одну страницу. Возвращает текст или None."""
    time.sleep(delay + random.uniform(0, 2))  # 🆕 джиттер

    params = {
        "action": "parse", "page": title, "prop": "text",
        "format": "json", "formatversion": 2, "redirects": 1,
        "disablelimitreport": 1, "disableeditsection": 1,
    }
    r = polite_get(session, params)
    if r is None:
        return None
    try:
        r.raise_for_status()
        data = r.json()
    except HTTPError as e:
        print(f"   ⚠️  {title}: HTTP {r.status_code} ({e})")
        return None
    except Exception as e:
        print(f"   ⚠️  {title}: {e}")
        return None

    if "error" in data:
        code = data["error"].get("code", "?")
        info = data["error"].get("info", "unknown")
        # maxlag error — подождать и повторить
        if code == "maxlag":
            print(f"   ⏳ maxlag: сервер перегружен, ждём 10с и пробуем снова")
            time.sleep(10)
            return fetch_page_text(session, title, delay=delay)
        print(f"   ⚠️  {title}: [{code}] {info}")
        return None

    html = data.get("parse", {}).get("text", "")
    return html_to_text(html)


def list_subpages(session: requests.Session, title: str, delay: float = 3.0) -> list[str]:
    """Возвращает список подстраниц."""
    time.sleep(delay + random.uniform(0, 2))
    params = {
        "action": "query", "list": "allpages",
        "apprefix": title + "/", "apnamespace": 0,
        "aplimit": 500, "format": "json", "formatversion": 2,
    }
    r = polite_get(session, params)
    if r is None:
        return []
    try:
        data = r.json()
    except Exception:
        return []
    return [p["title"] for p in data.get("query", {}).get("allpages", [])]


def download_wikisource(session: requests.Session, title: str,
                         delay: float = 3.0, debug: bool = False) -> str | None:
    """Скачивает произведение: главную страницу + ВСЕ подстраницы."""
    text = fetch_page_text(session, title, delay=delay)
    if text is None:
        return None

    # 🆕 ВСЕГДА проверяем подстраницы (пьесы разбиты по действиям/главам)
    subpages = list_subpages(session, title, delay=delay)
    if subpages:
        print(f"   ↳ подстраниц: {len(subpages)}")
        for i, sp in enumerate(subpages, 1):
            sp_text = fetch_page_text(session, sp, delay=delay)
            if sp_text:
                text += "\n\n" + sp_text
            if i % 3 == 0 or i == len(subpages):
                print(f"      ... {i}/{len(subpages)}")

    print(f"✅ {title}: {len(text):,} символов, {text.count(chr(10)) + 1:,} строк")

    # 🆕 Если текст всё ещё подозрительно мал — предупреждаем
    if len(text) < 5000:
        print(f"   ⚠️  Текст очень короткий ({len(text)} симв.) — возможно, неверное название")
        print(f"      Проверь: py Lit.py --debug \"{title}\"")

    if debug:
        print("\n--- DEBUG: первые 2000 символов ---")
        print(repr(text[:2000]))
        print("--- /DEBUG ---\n")
        lines = text.splitlines()
        dash_lines = sum(1 for l in lines if re.match(r"^\s*[—–-]", l))
        print(f"   строк с тире в начале: {dash_lines}")
        speaker_lines = sum(1 for l in lines if re.match(r"^\s*[А-ЯЁ][а-яё]+\s*[.:]", l))
        print(f"   строк типа 'Speaker.' в начале: {speaker_lines}")

    return text


# ---------- Извлечение диалогов ----------

def is_metadata(line: str) -> bool:
    low = line.lower()
    return any(m.lower() in low for m in META_MARKERS)


def extract_dialogues(text: str) -> list[tuple[str, str]]:
    lines = text.splitlines()
    dialogues = []

    dash = re.compile(r"^\s*[—–-]\s*(.+)$")
    speaker = re.compile(r"^\s*([А-ЯЁ][а-яё]+(?:\s+[А-ЯЁ][а-яё]+)?)\s*[.:]\s*(.+)$")
    quote = re.compile(r'^\s*[«"](.+?)[»"]\s*$')

    for line in lines:
        line = line.strip()
        if not line or is_metadata(line):
            continue

        m = dash.match(line)
        if m:
            content = m.group(1).strip()
            if len(content) >= 3 and not is_metadata(content):
                dialogues.append(("", content))
            continue

        m = speaker.match(line)
        if m:
            who, content = m.group(1).strip(), m.group(2).strip()
            content = content.lstrip("—–-: ").strip()
            if len(content) >= 3 and not is_metadata(content):
                dialogues.append((who, content))
            continue

        m = quote.match(line)
        if m:
            content = m.group(1).strip()
            if len(content) >= 3 and not is_metadata(content):
                dialogues.append(("", content))
            continue

    return dialogues


def dialogues_to_pairs(dialogues):
    """Чередуем: 1-я → user, 2-я → assistant. Одинаковые реплики пропускаем."""
    pairs = []
    i = 0
    while i + 1 < len(dialogues):
        _, user_line = dialogues[i]
        _, assistant_line = dialogues[i + 1]

        if user_line.strip().lower() == assistant_line.strip().lower():
            i += 1
            continue

        pairs.append({
            "messages": [
                {"role": "user", "content": user_line},
                {"role": "assistant", "content": assistant_line},
            ]
        })
        i += 2
    return pairs


def pair_to_line(p: dict) -> str:
    msgs = p["messages"]
    return f"<|user|>{msgs[0]['content']}<|assistant|>{msgs[1]['content']}<|end|>"


# ---------- main ----------

def main():
    parser = argparse.ArgumentParser(description="Скачивает литературу с Wikisource → диалоги")
    parser.add_argument("titles", nargs="*")
    parser.add_argument("--file", help="файл со списком названий")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--append", action="store_true",
                        help="ДОБАВИТЬ к существующему файлу (по умолчанию — перезапись)")
    parser.add_argument("--delay", type=float, default=3.0,
                        help="пауза между запросами в секундах (по умолчанию 3.0)")
    parser.add_argument("--book-delay", type=float, default=10.0,
                        help="пауза между произведениями (по умолчанию 10.0)")
    parser.add_argument("--retries", type=int, default=3,
                        help="повторы HTTP-ошибок (по умолчанию 3)")
    args = parser.parse_args()

    titles = list(args.titles)
    if args.file:
        titles += [l.strip() for l in Path(args.file).read_text(encoding="utf-8").splitlines() if l.strip()]
    if not titles:
        print("❌ Укажи название или --file")
        sys.exit(1)

    # Проверка контакта
    if "example.com" in CONTACT_EMAIL:
        print("⚠️  ВНИМАНИЕ: замени CONTACT_EMAIL в начале скрипта на свой реальный email!")
        print("    Wikimedia требует контактные данные в User-Agent.")
        print()

    session = make_session(retries=args.retries)
    mode = "a" if args.append else "w"

    print(f"Режим:       {'APPEND (добавить)' if args.append else 'OVERWRITE (перезапись)'}")
    print(f"Пауза:       {args.delay}–{args.delay + 2}с между запросами")
    print(f"Между книгами: {args.book_delay}с")
    print(f"Контакт:     {CONTACT_EMAIL}")
    print(f"Файлов:      {len(titles)}\n")

    out_jsonl = OUT_DIR / "dialogues.jsonl"
    out_txt = OUT_DIR / "dialogue_text.txt"

    existing_lines = set()
    if args.append and out_txt.exists():
        existing_lines = {l.strip() for l in out_txt.read_text(encoding="utf-8").splitlines() if l.strip()}
        print(f"📥 В существующем файле: {len(existing_lines)} строк\n")

    all_pairs = []
    skipped_dupes = 0

    for idx, title in enumerate(titles, 1):
        print(f"[{idx}/{len(titles)}] {title}")
        try:
            text = download_wikisource(session, title, delay=args.delay, debug=args.debug)
        except KeyboardInterrupt:
            print("\n⏹  Прервано пользователем")
            break
        except Exception as e:
            print(f"   ❌ Непредвиденная ошибка: {type(e).__name__}: {e}")
            continue

        if not text:
            continue

        dialogues = extract_dialogues(text)
        pairs = dialogues_to_pairs(dialogues)

        new_pairs = []
        for p in pairs:
            line = pair_to_line(p)
            if line in existing_lines:
                skipped_dupes += 1
                continue
            existing_lines.add(line)
            new_pairs.append(p)

        print(f"   реплик: {len(dialogues)}, пар: {len(pairs)}, новых: {len(new_pairs)}")
        all_pairs.extend(new_pairs)

        # 🆕 Пауза между произведениями
        if idx < len(titles):
            print(f"   ⏸  Пауза {args.book_delay}с перед следующим...")
            time.sleep(args.book_delay)

    # Запись
    if all_pairs or not args.append:
        with open(out_jsonl, mode, encoding="utf-8") as f:
            for p in all_pairs:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")

        if args.append:
            with open(out_txt, "a", encoding="utf-8") as f:
                for p in all_pairs:
                    f.write(pair_to_line(p) + "\n")
        else:
            tmp = Path(str(out_txt) + ".tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                for p in all_pairs:
                    f.write(pair_to_line(p) + "\n")
            os.replace(tmp, out_txt)

    # Итог
    print()
    print("=" * 60)
    if all_pairs:
        print(f"✅ Добавлено пар: {len(all_pairs)}")
    if skipped_dupes:
        print(f"⏭  Пропущено дублей: {skipped_dupes}")
    if out_txt.exists():
        total_lines = out_txt.read_text(encoding="utf-8").count("\n")
        total_bytes = out_txt.stat().st_size
        print(f"📊 Итого в {out_txt}:")
        print(f"   строк:     {total_lines}")
        print(f"   размер:    {total_bytes:,} байт")
        print(f"   ~токенов:  {total_bytes // 4:,}")
    else:
        print("⚠️  dialogue_text.txt не создан (0 пар)")
    print("=" * 60)


if __name__ == "__main__":
    main()