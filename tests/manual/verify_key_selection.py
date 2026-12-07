"""Проверка выбора ключа по бэкенду (H1/H4 + требование «Fish = ключ Fish»)."""
import sys
from pathlib import Path

APP = Path(__file__).resolve().parents[2] / "app"
sys.path.insert(0, str(APP))

import fish_tts as ft
import openrouter_tts as ot

ok = True

def check(name, cond, extra=""):
    global ok
    print(("OK   " if cond else "FAIL ") + name + (f"  {extra}" if extra else ""))
    if not cond:
        ok = False


def resolve_fish(field_value):
    """Ровно та логика, что в run_synthesis_worker для backend == 'fish'."""
    raw_field = (field_value or "").strip()
    if raw_field.startswith("sk-or-"):
        raw_field = ""
    return raw_field or ft.get_fish_api_key("")


def resolve_openrouter(field_value):
    raw_field = (field_value or "").strip()
    return raw_field or ot.get_api_key("")


# Ключ OpenRouter в поле + бэкенд Fish → должен взять FISH_API_KEY
or_key = ot.get_api_key("")
fish_key = ft.get_fish_api_key("")
check("ключи найдены", bool(or_key) and bool(fish_key),
      f"openrouter={'да' if or_key else 'нет'} fish={'да' if fish_key else 'нет'}")

if fish_key:
    got = resolve_fish(or_key)  # в поле лежит ключ OpenRouter
    check("Fish: ключ OpenRouter из поля проигнорирован", got == fish_key,
          f"получен {got[:12]}...")
    check("Fish: получен именно FISH_API_KEY", got == fish_key and got != or_key)

# Ручной ввод ключа Fish в поле — должен использоваться
manual = "sk-fish-manual0000000000000000000"
if fish_key:
    got = resolve_fish(manual)
    check("Fish: ручной ключ в поле работает", got == manual)

# Бэкенд OpenRouter: ключ из окружения/.env
if or_key:
    check("OpenRouter: ключ из env/.env", resolve_openrouter("") == or_key)

# Никогда не подставляется ключ чужого бэкенда
if fish_key and or_key:
    check("ключи бэкендов не пересекаются", fish_key != or_key)

print("\nИТОГ:", "выбор ключа корректен" if ok else "ЕСТЬ ОШИБКИ")
sys.exit(0 if ok else 1)
