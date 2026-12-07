"""Проверка: ключи берутся из глобального окружения (реестр), без .env."""
import os
import sys
from pathlib import Path

APP = Path(__file__).resolve().parents[2] / "app"
sys.path.insert(0, str(APP))

import secrets_utils as su
import fish_tts as ft
import openrouter_tts as ot

ok = True

def check(name, cond, extra=""):
    global ok
    print(("OK   " if cond else "FAIL ") + name + (f"  {extra}" if extra else ""))
    if not cond:
        ok = False

# Имитируем процесс, запущенный ДО задания переменных окружения:
# в os.environ их нет, но они есть в реестре пользователя.
os.environ.pop("FISH_API_KEY", None)
os.environ.pop("OPENROUTER_API_KEY", None)

dot = su.read_dotenv()
check(".env в сборке не содержит ключей",
      "FISH_API_KEY" not in dot and "OPENROUTER_API_KEY" not in dot,
      f"ключей в .env: {sorted(dot) or 'нет'}")

fish = ft.get_fish_api_key("")
orr = ot.get_api_key("")
check("FISH_API_KEY найден через окружение пользователя", bool(fish),
      f"длина {len(fish)}" if fish else "не найден")
check("OPENROUTER_API_KEY найден через окружение пользователя", bool(orr),
      f"длина {len(orr)}" if orr else "не найден")

src_fish, _ = su.secret_source("FISH_API_KEY")
src_orr, _ = su.secret_source("OPENROUTER_API_KEY")
check("источник FISH — переменная окружения", src_fish == "env", src_fish)
check("источник OPENROUTER — переменная окружения", src_orr == "env", src_orr)

check("ключи не пересекаются", fish and orr and fish != orr)
check("формат ключей корректен",
      fish.startswith("sk-fish-") and orr.startswith("sk-or-v1-"))

# Процесс, у которого переменная есть в os.environ, тоже работает
os.environ["FISH_API_KEY"] = "sk-fish-fromprocess000000000000000000"
check("приоритет: процесс важнее реестра", ft.get_fish_api_key("").startswith("sk-fish-fromprocess"))

print("\nИТОГ:", "ключи живут в глобальном окружении" if ok else "ЕСТЬ ОШИБКИ")
sys.exit(0 if ok else 1)
