"""Скриншоты нового интерфейса TerraTTS Studio — для сверки с макетом."""
import sys
import time
from pathlib import Path

APP = Path(__file__).resolve().parents[2] / "app"
sys.path.insert(0, str(APP))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import teratts_gui as g
from grab import grab_window

REPORTS = Path(__file__).resolve().parents[2] / "reports"

app = g.TTSApp()
app.update_idletasks()
app.update()
time.sleep(0.4)
app.update()

print("размер окна:", app.winfo_width(), "x", app.winfo_height())
out = REPORTS / "terra-tts-studio.png"
print("сохранено:", out, grab_window(app, out, settle=0.8))

# Второй снимок — облачный бэкенд (чтобы видеть активные контролы)
app.backend_var.set("fish")
app.on_backend_change()
app.update_idletasks()
app.update()
out2 = REPORTS / "terra-tts-studio-fish.png"
print("сохранено:", out2, grab_window(app, out2, settle=0.6))

app.destroy()
