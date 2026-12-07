"""Проверка после фиксов: кодировка словаря ударений и автоударения."""
import sys
from pathlib import Path

APP = Path(__file__).resolve().parents[2] / "app"
sys.path.insert(0, str(APP))

from teratts_ruaccent import RUAccent

root = APP / "ruaccent"
acc = RUAccent(root, model_size="turbo3.1", device="CPU", mode="full")

# 1) словарь читается как UTF-8 (кириллица не превратилась в mojibake)
vocab = root / "nn" / "nn_accent" / "vocab.txt"
raw = vocab.read_text(encoding="utf-8")
cyr = [t for t in raw.splitlines() if any("\u0400" <= c <= "\u04ff" for c in t)]
print(f"[vocab] строк с кириллицей: {len(cyr)} (ожидается 33)")
print(f"[vocab] пример: {cyr[0]!r}")

# 2) автоударения работают
for text in ["Это тестовое предложение для проверки.", "Мы идём в магазин сегодня."]:
    out = acc.process_all(text)
    print(f"[accent] {text!r} -> {out!r}")
    assert "+" in out, "ударение не расставлено"

# 3) длинный текст без пунктуации не роняет модель (бывший out-of-bounds)
long_text = "Которая сначала была тонкой и длинной " * 300
out = acc.process_all(long_text)
print(f"[long] символов на входе: {len(long_text)}, на выходе: {len(out)}")
# "+" — это метки ударения, их добавляет модель; сам текст не должен меняться
assert out.replace("+", "") == long_text, "текст изменился при разбиении"
assert out.count("+") == 300 * 5, f"неожиданное число ударений: {out.count('+')}"
print("OK: все проверки пройдены")
