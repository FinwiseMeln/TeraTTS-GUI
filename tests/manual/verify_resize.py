"""Проверка отложенного ресайза окна.

Что проверяем:
1) при перетаскивании границы живое дерево снимается с экрана (нет
   перерисовки ~350 виджетов на каждое событие) и возвращается в конце;
2) итоговый размер окна применяется, раскладка переключается
   «две колонки» <-> «одна колонка» по ширине окна;
3) содержимое не теряется: все карточки на месте, лог-текстбокс виден;
4) стоимость события изменения размера остаётся в разумных рамках.
"""
import sys
import time
from pathlib import Path

APP = Path(__file__).resolve().parents[2] / "app"
sys.path.insert(0, str(APP))

import teratts_gui as g

FAILURES = []


def check(name, condition, detail=""):
    status = "OK  " if condition else "ОШИБКА"
    print(f"{status} {name}" + (f"  ({detail})" if detail else ""))
    if not condition:
        FAILURES.append(name)


def settle(app, timeout=3.0):
    """Дождаться отложенного применения размера."""
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout:
        app.update_idletasks()
        app.update()
        if not app._resize_active and app._resize_job is None:
            time.sleep(0.05)
            app.update()
            return True
        time.sleep(0.01)
    return False


def drag_to(app, width, steps=8, dx=9):
    """Серия событий изменения размера, как при перетаскивании границы."""
    start = app.winfo_width()
    times = []
    for i in range(steps):
        target = int(start + (width - start) * (i + 1) / steps)
        t0 = time.perf_counter()
        app.geometry(f"{target}x{app.winfo_height()}")
        app.update_idletasks()
        app.update()
        times.append((time.perf_counter() - t0) * 1000)
    return times


def main():
    app = g.TTSApp()
    app.update_idletasks()
    app.update()
    # Окно поднимаем на передний план: снимок экрана берётся только с
    # переднего окна (иначе в снимок попало бы чужое окно).
    app.attributes("-topmost", True)
    app.lift()
    app.focus_force()
    app.update_idletasks()
    app.update()
    time.sleep(0.3)

    print("=" * 74)
    print("1) ПЕРЕТАСКИВАНИЕ ГРАНИЦЫ")
    check("содержимое не спрятано при старте (нет ложного ресайза)",
          app._content.winfo_ismapped())
    times = drag_to(app, 1500)
    check("живое дерево снято с экрана во время перетаскивания",
          not app._content.winfo_ismapped())
    check("показан снимок интерфейса вместо живого дерева",
          app._snapshot_view is not None)
    worst = max(times)
    check("стоимость события изменения размера не взрывается",
          worst < 400, f"худшее событие {worst:.0f} мс, среднее {sum(times)/len(times):.0f} мс")
    check("применение размера завершилось", settle(app))
    check("содержимое вернулось на экран", app._content.winfo_ismapped())
    check("снимок удалён", app._snapshot_view is None)
    check("размер окна применён",
          abs(app.winfo_width() - 1500) <= 12, f"{app.winfo_width()}x{app.winfo_height()}")
    check("контейнер занимает всё окно",
          abs(app._content.winfo_width() - app.winfo_width()) <= 2,
          f"контейнер {app._content.winfo_width()}x{app._content.winfo_height()}, "
          f"окно {app.winfo_width()}x{app.winfo_height()}")

    print("=" * 74)
    print("1b) КНОПКА МЫШИ ЗАЖАТА — ЗАМОРОЗКА ДЕРЖИТСЯ")
    # Пока левая кнопка зажата, размер не применяется: иначе каждое
    # применение — полная перерисовка (~0.7 с) и окно дёргается кадрами.
    app._mouse_left_is_down = lambda: True
    try:
        drag_to(app, 1400, steps=4)
        time.sleep(0.5)  # заметно дольше паузы тишины
        for _ in range(30):
            app.update_idletasks()
            app.update()
            time.sleep(0.01)
        check("во время перетаскивания размер не применяется", app._resize_active)
        check("во время перетаскивания снимок на экране", app._snapshot_view is not None)
        check("во время перетаскивания живое дерево не показано",
              not app._content.winfo_ismapped())
        app._mouse_left_is_down = lambda: False
        check("после отпускания размер применён", settle(app))
        check("после отпускания снимок удалён", app._snapshot_view is None)
        check("после отпускания содержимое на экране", app._content.winfo_ismapped())
    finally:
        app._mouse_left_is_down = lambda: False

    print("=" * 74)
    print("2) УЗКОЕ ОКНО -> ОДНА КОЛОНКА")
    drag_to(app, 1000)
    settle(app)
    check("раскладка переключилась в одну колонку", app._layout_stacked is True,
          f"stacked={app._layout_stacked}")
    check("карточки на месте", len(app._layout_items) == 10)
    check("карточка лога размещена в сетке", app._log_card.winfo_manager() == "grid",
          f"manager={app._log_card.winfo_manager()}")

    print("=" * 74)
    print("3) ШИРОКОЕ ОКНО -> ДВЕ КОЛОНКИ")
    drag_to(app, 1600)
    settle(app)
    check("раскладка вернулась в две колонки", app._layout_stacked is False,
          f"stacked={app._layout_stacked}")
    check("лог-текстбокс виден", app.log_textbox.winfo_ismapped())

    print("=" * 74)
    print("4) СОДЕРЖИМОЕ ЦЕЛО")
    visible = 0
    for widget, *_ in app._layout_items:
        if widget.winfo_ismapped():
            visible += 1
    check("все 10 блоков на экране", visible == 10, f"{visible}/10")
    check("кнопка запуска активна", app.start_button.winfo_ismapped())
    check("поле ключа на месте", app.openrouter_key_entry.winfo_ismapped())

    app.destroy()
    print("=" * 74)
    if FAILURES:
        print("ИТОГ: провалено проверок:", len(FAILURES))
        for name in FAILURES:
            print("   -", name)
        sys.exit(1)
    print("ИТОГ: все проверки пройдены")


if __name__ == "__main__":
    main()
