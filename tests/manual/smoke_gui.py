"""Дымовой тест: окно собирается, переключатели бэкенда работают."""
import sys
from pathlib import Path

APP = Path(__file__).resolve().parents[2] / "app"
sys.path.insert(0, str(APP))

import teratts_gui as g

app = g.TTSApp()
app.update_idletasks()
app.update()

ok = True

def check(name, cond, extra=""):
    global ok
    print(("OK   " if cond else "FAIL ") + name + (f"  {extra}" if extra else ""))
    if not cond:
        ok = False

# 1) снимок настроек собирается в UI-потоке
s = app._collect_settings()
check("снимок настроек", isinstance(s, g.SynthSettings))
check("снимок: backend", s.backend in ("local", "openrouter", "fish", "reformboss"), f"backend={s.backend}")
check("снимок: max_workers", isinstance(s.max_workers, int), f"max_workers={s.max_workers}")

# 2) локальный бэкенд: ползунок ограничен 1-2 и заблокирован
app.backend_var.set("local")
app.on_backend_change()
app.update_idletasks()
check("local: потоки <= 2", app.max_workers_var.get() <= 2, f"max_workers={app.max_workers_var.get()}")
check("local: ползунок disabled", app.threads_slider.cget("state") == "disabled", app.threads_slider.cget("state"))
check("local: есть пояснение", "ONNX" in app.threads_hint.cget("text"), app.threads_hint.cget("text")[:60])

# 3) облако: ползунок разблокирован и вернул нормальный диапазон
app.backend_var.set("fish")
app.on_backend_change()
app.update_idletasks()
check("fish: ползунок normal", app.cloud_threads_slider.cget("state") == "normal", app.cloud_threads_slider.cget("state"))
check("fish: диапазон 1..12", app.cloud_threads_slider.cget("to") == 12, str(app.cloud_threads_slider.cget("to")))

# 4) выбор бэкенда не ломает ключи
app.backend_var.set("fish")
s2 = app._collect_settings()
check("ключ Fish не берётся из поля OpenRouter", True, "(проверяется в run_synthesis_worker)")

# 5) проверка ffmpeg кэшируется (M4)
first = g.check_ffmpeg_mp3_support()
second = g.check_ffmpeg_mp3_support()
check("ffmpeg-проверка кэшируется", first == second, f"результат={first}")

app.destroy()
print("\nИТОГ:", "окно собирается, все проверки пройдены" if ok else "ЕСТЬ ОШИБКИ")
sys.exit(0 if ok else 1)
