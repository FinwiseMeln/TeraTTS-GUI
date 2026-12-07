"""Замер стоимости изменения размера окна.

Запуск:
    venv\\Scripts\\python.exe tests\\manual\\bench_resize.py

Имитирует перетаскивание границы окна: серия событий изменения размера
с обработкой событий, затем «затишье» — применяется один финальный размер.

Полезно после любых правок интерфейса: если стоимость события снова
вырастет до сотен миллисекунд, значит интерфейс снова рисуется слишком тяжело.
"""
import sys
import time
from pathlib import Path

APP = Path(__file__).resolve().parents[2] / "app"
sys.path.insert(0, str(APP))

import teratts_gui as g

STEPS = 12
DX = 7


def drag(app, dx=DX, steps=STEPS):
    """Серия событий изменения размера, как при перетаскивании границы."""
    width = app.winfo_width()
    height = app.winfo_height()
    times = []
    for i in range(steps):
        t0 = time.perf_counter()
        app.geometry(f"{width + dx * (i + 1)}x{height}")
        app.update_idletasks()
        app.update()
        times.append((time.perf_counter() - t0) * 1000)
    return times


def settle(app, timeout=5.0):
    """Дождаться отложенного применения размера; вернуть его стоимость."""
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout:
        app.update_idletasks()
        app.update()
        if not app._resize_active and app._resize_job is None:
            return (time.perf_counter() - t0) * 1000
        time.sleep(0.005)
    return (time.perf_counter() - t0) * 1000


def main():
    app = g.TTSApp()
    app.update_idletasks()
    app.update()
    app.attributes("-topmost", True)
    app.lift()
    app.focus_force()
    app.update_idletasks()
    app.update()
    time.sleep(0.3)

    print("Перетаскивание границы окна")
    times = drag(app)
    print(f"   событий: {len(times)}")
    print(f"   всего: {sum(times):8.0f} мс")
    print(f"   в среднем: {sum(times) / len(times):6.1f} мс на событие")
    print(f"   худшее:    {max(times):6.1f} мс")
    print(f"   живое дерево снято с экрана: {not app._content.winfo_ismapped()}")
    commit = settle(app)
    print(f"   применение финального размера: {commit:.0f} мс (один раз за перетаскивание)")
    print(f"   содержимое вернулось на экран: {bool(app._content.winfo_ismapped())}")
    print(f"   итоговый размер: {app.winfo_width()}x{app.winfo_height()}")
    app.destroy()


if __name__ == "__main__":
    main()
