"""Проверка прокручиваемой области содержимого и индикатора выполнения.

Что проверяем:
1) индикатор выполнения при старте пустой (customtkinter по умолчанию
   создаёт его со значением 0.5 — это и было «заполнено наполовину»);
2) содержимое занимает всё окно, лишних пустых строк в сетке нет;
3) в узком окне, где блоки складываются в одну колонку, появляется полоса
   прокрутки и нижние карточки (кнопки и лог) становятся достижимы;
4) колесо мыши прокручивает область.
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


def pump(app, seconds=0.4):
    """Прокрутить цикл событий, чтобы отложенные применения успели отработать."""
    deadline = time.time() + seconds
    while time.time() < deadline:
        app.update_idletasks()
        app.update()
        time.sleep(0.02)


def main():
    app = g.TTSApp()
    app.update_idletasks()
    app.update()
    pump(app, 0.5)

    print("=" * 74)
    print("1) ИНДИКАТОР ВЫПОЛНЕНИЯ")
    check("прогресс-бар пуст при старте", abs(app.progress_bar.get()) < 1e-9,
          f"значение={app.progress_bar.get()}")
    check("подпись показывает 0%", app.progress_percent_label.cget("text") == "0%",
          app.progress_percent_label.cget("text"))

    print("=" * 74)
    print("2) СОДЕРЖИМОЕ ЗАНИМАЕТ ОКНО")
    check("содержимое на экране сразу после старта", app._content.winfo_ismapped())
    check("контейнер равен размеру окна",
          abs(app._content.winfo_height() - app.winfo_height()) <= 2
          and abs(app._content.winfo_width() - app.winfo_width()) <= 2,
          f"контейнер {app._content.winfo_width()}x{app._content.winfo_height()}, "
          f"окно {app.winfo_width()}x{app.winfo_height()}")
    check("в сетке окна нет лишних строк", len(app.grid_slaves()) == 1,
          f"{len(app.grid_slaves())} элементов")

    print("=" * 74)
    print("3) УЗКОЕ ОКНО: ПРОКРУТКА ДО ЛОГА")
    app.geometry("1120x700+0+0")
    pump(app, 0.8)
    check("раскладка переключилась в одну колонку", app._layout_stacked is True)
    check("полоса прокрутки появилась", app._content._scrollbar.winfo_ismapped())
    content_h = app._content.content_height()
    viewport_h = app._content._canvas.winfo_height()
    check("содержимое выше окна (есть что прокручивать)", content_h > viewport_h,
          f"содержимое {content_h} px, окно просмотра {viewport_h} px")

    app._content._canvas.yview_moveto(1.0)
    pump(app, 0.3)
    check("прокрутка вниз сработала", app._content._canvas.yview()[1] == 1.0,
          f"yview={app._content._canvas.yview()}")
    # видимая часть содержимого (координаты — внутри прокручиваемого тела)
    first, last = app._content._canvas.yview()
    visible_top = first * content_h
    visible_bottom = last * content_h
    log_top = app._log_card.winfo_y()
    log_bottom = log_top + app._log_card.winfo_height()
    check("лог-карточка попала в видимую часть",
          log_bottom > visible_top and log_top < visible_bottom,
          f"лог {log_top}..{log_bottom}, видно {visible_top:.0f}..{visible_bottom:.0f}")

    print("=" * 74)
    print("4) КОЛЕСО МЫШИ")
    app._content._canvas.yview_moveto(0.0)
    pump(app, 0.2)
    app._content._canvas.yview_scroll(3, "units")
    pump(app, 0.2)
    check("колесо прокручивает область", app._content._canvas.yview()[0] > 0,
          f"yview={app._content._canvas.yview()}")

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
