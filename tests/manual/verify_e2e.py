"""Сквозная проверка локального синтеза после рефакторинга (H1/H2/M2)."""
import sys
import time
from pathlib import Path

APP = Path(__file__).resolve().parents[2] / "app"
sys.path.insert(0, str(APP))

from teratts import load_model, generate_speech, write_wav, SAMPLE_RATE

out = Path(__file__).resolve().parents[2] / "tmp" / "e2e_check.wav"
out.parent.mkdir(parents=True, exist_ok=True)

t0 = time.time()
model = load_model(APP, model="distilled", provider="CPUExecutionProvider",
                    threads=4, russian_stress=True)
print(f"[load] модель загружена за {time.time() - t0:.1f} с")

# Короткий русский текст с автоударением
text = "<ru>Это проверка синтеза после рефакторинга.</ru>"
t0 = time.time()
audio = generate_speech(model, text, "ru_f1", duration_scale=1.0, guidance=3.0, seed=1234)
dur = len(audio) / SAMPLE_RATE
print(f"[synth] {len(audio)} сэмплов ({dur:.2f} с) за {time.time() - t0:.1f} с")

assert len(audio) > SAMPLE_RATE * 0.5, "аудио подозрительно короткое"
assert abs(audio).max() > 0.01, "аудио тихое (возможно, только шум)"
write_wav(out, audio)
print(f"[write] {out} — {out.stat().st_size} байт")

# Защита от слишком длинного текста (M2)
from teratts import MAX_TEXT_CHARS
try:
    generate_speech(model, "<ru>" + "а" * (MAX_TEXT_CHARS + 10) + "</ru>", "ru_f1")
    print("[guard] ОШИБКА: слишком длинный текст НЕ отклонён")
    sys.exit(1)
except ValueError as e:
    print(f"[guard] длинный текст отклонён: {str(e)[:80]}")

print("OK: сквозной синтез работает")
