"""Скриншот узкого окна — проверка адаптивной (одноколоночной) раскладки
и прокрутки до нижних карточек."""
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
app.geometry("1120x900+0+0")
app.update_idletasks()
app.update()
time.sleep(0.4)
app.update()
print("размер окна:", app.winfo_width(), "x", app.winfo_height())
print("сложено в один столбец:", app._layout_stacked)
out = REPORTS / "terra-tts-studio-narrow.png"
print("сохранено:", out, grab_window(app, out, settle=0.6))

# И тот же узкий макет, прокрученный донизу: кнопки и лог должны быть видны.
app._content._canvas.yview_moveto(1.0)
app.update_idletasks()
app.update()
time.sleep(0.3)
app.update()
out2 = REPORTS / "terra-tts-studio-narrow-bottom.png"
print("сохранено:", out2, grab_window(app, out2, settle=0.5))

app.destroy()
