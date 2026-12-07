"""Снимок окна Tk поверх остальных окон (для сверки с макетом).

Окно намеренно не перемещается: после перемещения Tk не успевает
перерисовать содержимое, и в снимок попадает чёрная полоса.
"""
import time
from PIL import ImageGrab


def grab_window(widget, path, settle: float = 0.6, at_origin: bool = True):
    """Поднять окно, дождаться отрисовки и сохранить снимок его области.

    Окно прижимается к левому верхнему углу: после перемещения Windows
    перерисовывает клиентскую область целиком, иначе в снимок попадает
    неотрисованная нижняя полоса.
    """
    if at_origin:
        try:
            widget.geometry("+0+0")
            widget.update_idletasks()
            widget.update()
        except Exception:
            pass
    widget.attributes("-topmost", True)
    widget.lift()
    widget.focus_force()
    widget.update_idletasks()
    widget.update()
    time.sleep(settle)
    # Пара проходов цикла событий: окно после смены размера перерисовывает
    # нижнюю полосу не сразу, без этого в снимок попадает чёрная полоса.
    for _ in range(3):
        widget.update_idletasks()
        widget.update()
        time.sleep(0.15)
    x = widget.winfo_rootx()
    y = widget.winfo_rooty()
    w = widget.winfo_width()
    h = widget.winfo_height()
    image = ImageGrab.grab(bbox=(x, y, x + w, y + h))
    image.save(path)
    widget.attributes("-topmost", False)
    return image.size
