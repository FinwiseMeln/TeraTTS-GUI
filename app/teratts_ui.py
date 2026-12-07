"""Оформление TerraTTS Studio на PySide6: токены темы, иконки и виджеты.

Модуль ничего не знает о логике синтеза — только рисует интерфейс.
Цветовые токены и метрики взяты из спецификации
``teratts_studio_light_ui_spec.json``.
"""

from __future__ import annotations

import io
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

from PIL import Image, ImageDraw, ImageFont
from PySide6.QtCore import QObject, QSize, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QFont,
    QIcon,
    QPainter,
    QPen,
    QPixmap,
    QTextCharFormat,
    QTextCursor,
)
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QCompleter,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)

# --------------------------------------------------------------------------
# Токены темы (spec.theme.colors)
# --------------------------------------------------------------------------
CANVAS = "#EEF5FC"
SURFACE = "#FFFFFF"
SURFACE_SUBTLE = "#F6FAFF"
SURFACE_SELECTED = "#EAF4FF"
PRIMARY = "#1687F8"
PRIMARY_HOVER = "#0875E5"
PRIMARY_PRESSED = "#0867CB"
PRIMARY_SOFT = "#D9ECFF"
TEXT_PRIMARY = "#132B50"
TEXT_SECONDARY = "#526B8D"
TEXT_MUTED = "#8295AF"
BORDER = "#D3E1F2"
BORDER_STRONG = "#AFC9E9"
TRACK = "#D7E2EF"
SUCCESS = "#168A63"
WARNING = "#E2A039"
DANGER = "#E95460"
DANGER_HOVER = "#D94450"
LOG_BACKGROUND = "#F8FBFF"
WHITE = "#FFFFFF"

# Метрики (spec.theme.typography / spacing_px / radius_px)
FONT_FAMILY = "Segoe UI"
BASE_SIZE = 10
RADIUS_SMALL = 7
RADIUS_CONTROL = 9
RADIUS_CARD = 14
RADIUS_PILL = 999
SPACE_XS = 8
SPACE_SM = 12
SPACE_MD = 16
SPACE_LG = 20
SPACE_XL = 24

CONTROL_HEIGHT = 38
BUTTON_PRIMARY_HEIGHT = 42
CARD_BORDER = "#E2ECF7"


def font(size: int = 13, weight: str = "normal") -> QFont:
    """Шрифт интерфейса (spec: Segoe UI). size задаётся в px для совпадения с макетом."""
    qfont = QFont(FONT_FAMILY)
    qfont.setPixelSize(size)
    if weight == "bold":
        qfont.setWeight(QFont.Weight.DemiBold)
    else:
        qfont.setWeight(QFont.Weight.Normal)
    return qfont


def app_icon() -> QIcon:
    """Иконка приложения для окна и панели задач Windows."""
    base = Path(__file__).resolve().parent
    for name in ("app_icon.ico", "app_icon.png"):
        path = base / name
        if path.is_file():
            return QIcon(str(path))
    return QIcon()


def make_transparent(widget: QWidget) -> QWidget:
    """Помечает контейнер прозрачным через objectName (без перебивки стилей детей)."""
    widget.setObjectName("TransparentBox")
    return widget


def ensure_qapp() -> QApplication:
    """Возвращает существующий QApplication или создаёт новый со светлой темой."""
    app = QApplication.instance()
    if app is None:
        if sys.platform == "win32":
            try:
                import ctypes
                ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("TerraTTS.Studio.App")
            except Exception:
                pass
        app = QApplication(sys.argv if sys.argv else ["teratts"])
        app.setStyle("Fusion")
        app.setFont(font(13))
        app.setStyleSheet(build_stylesheet())
        ic = app_icon()
        if not ic.isNull():
            app.setWindowIcon(ic)
    return app  # type: ignore[return-value]


def build_stylesheet() -> str:
    """Единая таблица стилей QSS для всего приложения."""
    return f"""
    QMainWindow, QWidget#CanvasRoot, QWidget#ScrollBody {{
        background-color: {CANVAS};
        color: {TEXT_PRIMARY};
        font-family: "{FONT_FAMILY}";
        font-size: 13px;
    }}
    QMenuBar {{
        background-color: {SURFACE};
        color: {TEXT_PRIMARY};
        border-bottom: 1px solid {CARD_BORDER};
        padding: 2px 10px;
        font-family: "{FONT_FAMILY}";
        font-size: 13px;
    }}
    QMenuBar::item {{
        background-color: transparent;
        color: {TEXT_PRIMARY};
        padding: 5px 10px;
        border-radius: 6px;
    }}
    QMenuBar::item:selected {{
        background-color: {SURFACE_SELECTED};
        color: {PRIMARY};
    }}
    QMenu {{
        background-color: {SURFACE};
        color: {TEXT_PRIMARY};
        border: 1px solid {BORDER_STRONG};
        border-radius: 8px;
        padding: 4px;
    }}
    QMenu::item {{
        padding: 6px 24px 6px 12px;
        border-radius: 5px;
    }}
    QMenu::item:selected {{
        background-color: {PRIMARY_SOFT};
        color: {TEXT_PRIMARY};
    }}
    QMenu::item:disabled {{
        color: {TEXT_MUTED};
    }}
    QMenu::separator {{
        height: 1px;
        background: {CARD_BORDER};
        margin: 4px 8px;
    }}

    QWidget#TransparentBox {{
        background-color: transparent;
    }}
    QScrollArea {{
        background-color: {CANVAS};
        border: none;
    }}
    QScrollBar:vertical {{
        background: {CANVAS};
        width: 10px;
        margin: 4px 2px 4px 0px;
        border-radius: 5px;
    }}
    QScrollBar::handle:vertical {{
        background: {TRACK};
        min-height: 36px;
        border-radius: 5px;
    }}
    QScrollBar::handle:vertical:hover {{
        background: {BORDER_STRONG};
    }}
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
    QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
        background: none;
        height: 0px;
    }}
    QScrollBar:horizontal {{
        background: {CANVAS};
        height: 10px;
        margin: 0px 4px 2px 4px;
        border-radius: 5px;
    }}
    QScrollBar::handle:horizontal {{
        background: {TRACK};
        min-width: 36px;
        border-radius: 5px;
    }}
    QScrollBar::handle:horizontal:hover {{
        background: {BORDER_STRONG};
    }}
    QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal,
    QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {{
        background: none;
        width: 0px;
    }}

    QFrame#Card {{
        background-color: {SURFACE};
        border: 1px solid {CARD_BORDER};
        border-radius: {RADIUS_CARD}px;
    }}
    QFrame#Card[dragActive="true"] {{
        border: 2px dashed {PRIMARY};
        background-color: {SURFACE_SELECTED};
    }}

    QLabel {{
        background-color: transparent;
        color: {TEXT_PRIMARY};
    }}
    QLabel#ValueBox {{
        background-color: {SURFACE};
        border: 1px solid {BORDER};
        border-radius: {RADIUS_CONTROL}px;
        color: {TEXT_PRIMARY};
        padding: 0px 8px;
    }}

    QLineEdit {{
        background-color: {SURFACE};
        color: {TEXT_PRIMARY};
        border: 1px solid {BORDER};
        border-radius: {RADIUS_CONTROL}px;
        padding: 0px 10px;
        min-height: {CONTROL_HEIGHT - 2}px;
        max-height: {CONTROL_HEIGHT - 2}px;
        selection-background-color: {PRIMARY_SOFT};
        selection-color: {TEXT_PRIMARY};
    }}
    QLineEdit:focus {{
        border: 1px solid {PRIMARY};
    }}
    QLineEdit:disabled {{
        background-color: {SURFACE_SUBTLE};
        color: {TEXT_MUTED};
        border-color: {CARD_BORDER};
    }}

    QComboBox {{
        background-color: {SURFACE};
        color: {TEXT_PRIMARY};
        border: 1px solid {BORDER};
        border-radius: {RADIUS_CONTROL}px;
        padding: 0px 34px 0px 10px;
        min-height: {CONTROL_HEIGHT - 2}px;
        max-height: {CONTROL_HEIGHT - 2}px;
    }}
    QComboBox:hover:!disabled {{
        border-color: {BORDER_STRONG};
    }}
    QComboBox:focus {{
        border-color: {PRIMARY};
    }}
    QComboBox:disabled {{
        background-color: {SURFACE_SUBTLE};
        color: {TEXT_MUTED};
        border-color: {CARD_BORDER};
    }}
    QComboBox::drop-down {{
        subcontrol-origin: padding;
        subcontrol-position: top right;
        width: 28px;
        border: none;
        background-color: {PRIMARY_SOFT};
        border-top-right-radius: {RADIUS_CONTROL - 1}px;
        border-bottom-right-radius: {RADIUS_CONTROL - 1}px;
    }}
    QComboBox::down-arrow {{
        width: 0px;
        height: 0px;
        border-left: 5px solid transparent;
        border-right: 5px solid transparent;
        border-top: 6px solid {PRIMARY};
    }}
    QComboBox QAbstractItemView {{
        background-color: {SURFACE};
        color: {TEXT_PRIMARY};
        border: 1px solid {BORDER_STRONG};
        selection-background-color: {PRIMARY_SOFT};
        selection-color: {TEXT_PRIMARY};
        outline: 0;
        padding: 4px;
    }}

    QPushButton#PrimaryButton {{
        background-color: {PRIMARY};
        color: {WHITE};
        border: none;
        border-radius: {RADIUS_CONTROL}px;
        font-weight: 600;
        font-size: 14px;
        padding: 0px 14px;
    }}
    QPushButton#PrimaryButton:hover:!disabled {{
        background-color: {PRIMARY_HOVER};
    }}
    QPushButton#PrimaryButton:pressed:!disabled {{
        background-color: {PRIMARY_PRESSED};
    }}
    QPushButton#PrimaryButton:disabled {{
        background-color: {BORDER_STRONG};
        color: {WHITE};
    }}

    QPushButton#SecondaryButton {{
        background-color: {SURFACE_SELECTED};
        color: {PRIMARY};
        border: 1px solid {BORDER_STRONG};
        border-radius: {RADIUS_CONTROL}px;
        font-weight: 600;
        font-size: 13px;
        padding: 0px 10px;
    }}
    QPushButton#SecondaryButton:hover:!disabled {{
        background-color: {PRIMARY_SOFT};
    }}
    QPushButton#SecondaryButton:disabled {{
        background-color: {SURFACE_SUBTLE};
        color: {TEXT_MUTED};
        border-color: {CARD_BORDER};
    }}

    QPushButton#DangerButton {{
        background-color: {DANGER};
        color: {WHITE};
        border: none;
        border-radius: {RADIUS_CONTROL}px;
        font-weight: 600;
        font-size: 14px;
        padding: 0px 14px;
    }}
    QPushButton#DangerButton:hover:!disabled {{
        background-color: {DANGER_HOVER};
    }}
    QPushButton#DangerButton:disabled {{
        background-color: #F3B3B8;
        color: {WHITE};
    }}

    QSlider::groove:horizontal {{
        background: {TRACK};
        height: 6px;
        border-radius: 3px;
    }}
    QSlider::sub-page:horizontal {{
        background: {PRIMARY};
        height: 6px;
        border-radius: 3px;
    }}
    QSlider::sub-page:horizontal:disabled {{
        background: {BORDER_STRONG};
    }}
    QSlider::handle:horizontal {{
        background: {PRIMARY};
        border: 2px solid {WHITE};
        width: 16px;
        height: 16px;
        margin: -6px 0px;
        border-radius: 9px;
    }}
    QSlider::handle:horizontal:hover:!disabled {{
        background: {PRIMARY_HOVER};
    }}
    QSlider::handle:horizontal:disabled {{
        background: {TEXT_MUTED};
    }}

    QCheckBox {{
        color: {TEXT_PRIMARY};
        spacing: 8px;
        background: transparent;
    }}
    QCheckBox::indicator {{
        width: 18px;
        height: 18px;
        border-radius: 5px;
        border: 1px solid {BORDER_STRONG};
        background-color: {SURFACE};
    }}
    QCheckBox::indicator:hover {{
        border-color: {PRIMARY};
    }}
    QCheckBox::indicator:checked {{
        background-color: {PRIMARY};
        border-color: {PRIMARY};
    }}

    QProgressBar {{
        background-color: {TRACK};
        border: none;
        border-radius: 4px;
        max-height: 8px;
        min-height: 8px;
        text-align: center;
    }}
    QProgressBar::chunk {{
        background-color: {PRIMARY};
        border-radius: 4px;
    }}

    QPlainTextEdit#LogBox {{
        background-color: {LOG_BACKGROUND};
        color: {TEXT_PRIMARY};
        border: 1px solid {CARD_BORDER};
        border-radius: {RADIUS_CONTROL}px;
        padding: 6px 8px;
        font-family: "Consolas";
        font-size: 12px;
    }}

    QFrame#RadioCardOutline {{
        background-color: {SURFACE};
        border: 1px solid {BORDER};
        border-radius: {RADIUS_CONTROL}px;
    }}
    QFrame#RadioCardOutline[hovered="true"] {{
        border-color: {BORDER_STRONG};
    }}
    QFrame#RadioCardOutline[selected="true"] {{
        background-color: {SURFACE_SELECTED};
        border: 1.5px solid {PRIMARY};
    }}

    QFrame#RadioCardFilled {{
        background-color: {SURFACE};
        border: 1px solid {BORDER};
        border-radius: {RADIUS_CONTROL}px;
    }}
    QFrame#RadioCardFilled[hovered="true"] {{
        background-color: {SURFACE_SELECTED};
        border-color: {BORDER_STRONG};
    }}
    QFrame#RadioCardFilled[selected="true"] {{
        background-color: {PRIMARY};
        border: 1px solid {PRIMARY};
    }}

    QRadioButton {{
        background: transparent;
    }}
    QRadioButton::indicator {{
        width: 14px;
        height: 14px;
        border-radius: 9px;
        border: 2px solid {BORDER_STRONG};
        background-color: {SURFACE};
    }}
    QRadioButton::indicator:checked {{
        width: 8px;
        height: 8px;
        border-radius: 9px;
        border: 5px solid {PRIMARY};
        background-color: {WHITE};
    }}
    QSplitter::handle:vertical {{
        height: 6px;
        background: transparent;
        margin: 1px 40px;
        border-radius: 3px;
    }}
    QSplitter::handle:vertical:hover {{
        background: {BORDER_STRONG};
    }}
    QSplitter::handle:vertical {{
        height: 6px;
        background: transparent;
        margin: 1px 40px;
        border-radius: 3px;
    }}
    QSplitter::handle:vertical:hover {{
        background: {BORDER_STRONG};
    }}
    """


# --------------------------------------------------------------------------
# Совместимые реактивные переменные (замена tk.StringVar / IntVar / ...)
# --------------------------------------------------------------------------
class ObservableVar(QObject):
    """Реактивная переменная с API как у tk.Variable (.get/.set/.trace_add)."""

    changed = Signal(object)

    def __init__(self, value: Any = "", cast: Callable[[Any], Any] = str):
        super().__init__()
        self._cast = cast
        self._value = self._coerce(value)
        self._callbacks: list[Callable[..., Any]] = []

    def _coerce(self, value: Any) -> Any:
        try:
            return self._cast(value)
        except (TypeError, ValueError):
            return value

    def get(self) -> Any:
        return self._value

    def set(self, value: Any) -> None:
        new_val = self._coerce(value)
        if new_val == self._value and type(new_val) is type(self._value):
            return
        self._value = new_val
        self.changed.emit(new_val)
        for cb in list(self._callbacks):
            cb(new_val)

    def trace_add(self, _mode: str, callback: Callable[..., Any]) -> Callable[..., Any]:
        self._callbacks.append(callback)
        return callback


def StringVar(value: str = "") -> ObservableVar:
    return ObservableVar("" if value is None else value, str)


def IntVar(value: int = 0) -> ObservableVar:
    return ObservableVar(value, int)


def DoubleVar(value: float = 0.0) -> ObservableVar:
    return ObservableVar(value, float)


def BooleanVar(value: bool = False) -> ObservableVar:
    return ObservableVar(bool(value), bool)


# --------------------------------------------------------------------------
# Иконки: глифы Segoe Fluent Icons -> PNG -> QPixmap / QIcon (кэшируются)
# --------------------------------------------------------------------------
_ICON_FONT_FILE = Path(r"C:\Windows\Fonts\SegoeIcons.ttf")
_ICON_FALLBACK = Path(r"C:\Windows\Fonts\segmdl2.ttf")

ICON_CODES: dict[str, int] = {
    "waveform": 0xE8F1,
    "database": 0xE81E,
    "settings": 0xE713,
    "monitor": 0xE7F4,
    "cloud": 0xE753,
    "file_text": 0xE7C3,
    "folder": 0xE8B7,
    "folder_open": 0xE838,
    "user": 0xE77B,
    "sliders": 0xE71D,
    "audio": 0xE8F3,
    "play": 0xE768,
    "stop": 0xE71A,
    "save": 0xE74E,
    "shield": 0xEA18,
    "refresh": 0xE72C,
    "external_link": 0xE8AD,
    "headphones": 0xE95B,
    "info": 0xE946,
    "eye": 0xE890,
    "eye_off": 0xED1A,
    "help": 0xE897,
    "book": 0xE82D,
    "clear": 0xE711,
    "speaker": 0xE767,
}


def _icon_font_path() -> Optional[Path]:
    for candidate in (_ICON_FONT_FILE, _ICON_FALLBACK):
        if candidate.is_file():
            return candidate
    return None


@lru_cache(maxsize=256)
def _render_icon_png(name: str, px: int, color: str) -> Optional[bytes]:
    """Отрисовка глифа иконки в байты RGBA-PNG нужного размера."""
    code = ICON_CODES.get(name)
    font_path = _icon_font_path()
    if code is None or font_path is None:
        return None
    scale = 4
    big = max(8, px * scale)
    image = Image.new("RGBA", (big, big), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    try:
        icon_font = ImageFont.truetype(str(font_path), int(big * 0.80))
    except OSError:
        return None
    glyph = chr(code)
    bbox = draw.textbbox((0, 0), glyph, font=icon_font)
    width, height = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.text(
        ((big - width) / 2 - bbox[0], (big - height) / 2 - bbox[1]),
        glyph,
        font=icon_font,
        fill=color,
    )
    resized = image.resize((px, px), Image.LANCZOS)
    buf = io.BytesIO()
    resized.save(buf, format="PNG")
    return buf.getvalue()


@lru_cache(maxsize=256)
def icon_pixmap(name: str, px: int = 20, color: str = PRIMARY) -> Optional[QPixmap]:
    """QPixmap с иконкой (None, если шрифт иконок недоступен)."""
    data = _render_icon_png(name, px, color)
    if data is None:
        return None
    pixmap = QPixmap()
    pixmap.loadFromData(data, "PNG")
    return pixmap


def icon(name: str, px: int = 20, color: str = PRIMARY) -> QIcon:
    """QIcon с иконкой."""
    pm = icon_pixmap(name, px, color)
    return QIcon(pm) if pm is not None else QIcon()


class Label(QLabel):
    """QLabel с поддержкой configure()/cget() и адаптеров видимости."""

    def __init__(
        self,
        master: Optional[QWidget] = None,
        text: str = "",
        textvariable: Optional[ObservableVar] = None,
        text_font: Optional[QFont] = None,
        text_color: str = TEXT_PRIMARY,
        anchor: str = "w",
        wraplength: int = 0,
        width: int = 0,
        height: int = 0,
        object_name: str = "",
    ):
        super().__init__(text, master)
        if object_name:
            self.setObjectName(object_name)
        if text_font is not None:
            self.setFont(text_font)
        self._text_color = text_color
        self.setStyleSheet(f"color: {text_color};")
        align_map = {
            "w": Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            "e": Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
            "center": Qt.AlignmentFlag.AlignCenter,
        }
        self.setAlignment(align_map.get(anchor, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter))
        if wraplength > 0:
            self.setWordWrap(True)
        if width > 0:
            self.setMinimumWidth(width)
        if height > 0:
            self.setFixedHeight(height)

        self._icon_name = ""
        self._icon_px = 20
        self._var = textvariable
        if textvariable is not None:
            self.setText(str(textvariable.get()))
            textvariable.changed.connect(lambda v: self.setText(str(v)))

    def configure(self, **kwargs) -> None:
        if "text" in kwargs:
            self.setText(str(kwargs["text"]))
        if "text_color" in kwargs:
            self._text_color = kwargs["text_color"]
            self.setStyleSheet(f"color: {self._text_color};")

    def cget(self, key: str) -> Any:
        if key == "text":
            return self.text()
        if key == "text_color":
            return self._text_color
        return None

    def grid(self) -> None:
        self.show()

    def grid_remove(self) -> None:
        self.hide()

    def winfo_manager(self) -> str:
        return "" if self.isHidden() else "grid"

    def winfo_ismapped(self) -> bool:
        return not self.isHidden()


def icon_label(
    master: Optional[QWidget],
    name: str,
    px: int = 20,
    color: str = PRIMARY,
) -> Label:
    """Метка с иконкой."""
    lbl = Label(master, text="")
    lbl._icon_name = name
    lbl._icon_px = px
    lbl.setFixedSize(px, px)
    pm = icon_pixmap(name, px, color)
    if pm is not None:
        lbl.setPixmap(pm)
    return lbl


def recolor_icon(label: Label, color: str) -> None:
    """Перерисовка иконки в другой цвет (для выбранных карточек)."""
    name = getattr(label, "_icon_name", "")
    px = getattr(label, "_icon_px", 20)
    if not name:
        return
    pm = icon_pixmap(name, px, color)
    if pm is not None:
        label.setPixmap(pm)


# --------------------------------------------------------------------------
# Карточки и прокрутка
# --------------------------------------------------------------------------
class Card(QFrame):
    """Карточка-контейнер: белый фон, рамка, заголовок с иконкой."""

    def __init__(
        self,
        master: Optional[QWidget],
        title: str,
        icon_name: str = "",
        header_extra: Optional[Callable[[QHBoxLayout], None]] = None,
    ):
        super().__init__(master)
        self.setObjectName("Card")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        root = QVBoxLayout(self)
        root.setContentsMargins(SPACE_MD, 9, SPACE_MD, 9)
        root.setSpacing(6)

        if title:
            header = QHBoxLayout()
            header.setContentsMargins(0, 0, 0, 0)
            header.setSpacing(SPACE_XS)
            if icon_name:
                header.addWidget(icon_label(self, icon_name, 18, PRIMARY))
            title_lbl = Label(self, text=title, text_font=font(14, "bold"), text_color=TEXT_PRIMARY)
            header.addWidget(title_lbl)
            header.addStretch(1)
            if header_extra is not None:
                header_extra(header)
            root.addLayout(header)

        self.body = make_transparent(QWidget(self))
        root.addWidget(self.body, 1)


def inline_card(master: Optional[QWidget], title: str, icon_name: str) -> tuple[QFrame, QGridLayout]:
    """Карточка, у которой заголовок стоит в одну строку с содержимым (как «Источник»)."""
    card = QFrame(master)
    card.setObjectName("Card")
    card.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
    layout = QGridLayout(card)
    layout.setContentsMargins(SPACE_MD, 8, SPACE_MD, 8)
    layout.setHorizontalSpacing(8)
    layout.setColumnStretch(2, 1)

    if icon_name:
        layout.addWidget(icon_label(card, icon_name, 18, PRIMARY), 0, 0)
    layout.addWidget(
        Label(card, text=title, text_font=font(14, "bold"), text_color=TEXT_PRIMARY),
        0,
        1,
    )
    return card, layout


class ScrollArea(QScrollArea):
    """Нативная прокручиваемая область содержимого на базе QScrollArea."""

    def __init__(self, master: Optional[QWidget] = None):
        super().__init__(master)
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        # При очень узком окне включается горизонтальный скролл вместо обрезания кнопок справа
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)

        self.body = QWidget()
        self.body.setObjectName("ScrollBody")
        self.setWidget(self.body)

    def scroll_to_top(self) -> None:
        self.verticalScrollBar().setValue(0)


# --------------------------------------------------------------------------
# Переключатели и поля
# --------------------------------------------------------------------------
class RadioCard(QFrame):
    """Кликабельная карточка-переключатель (outline или filled)."""

    HEIGHT = 48

    def __init__(
        self,
        master: Optional[QWidget],
        text: str,
        icon_name: str,
        variable: ObservableVar,
        value: str,
        command: Optional[Callable[[], None]] = None,
        style: str = "outline",
        height: int = 0,
    ):
        super().__init__(master)
        self._style = style
        self._icon_name = icon_name
        self._variable = variable
        self._value = value
        self._command = command

        self.setObjectName("RadioCardOutline" if style == "outline" else "RadioCardFilled")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setProperty("selected", False)
        self.setProperty("hovered", False)
        self.setFixedHeight(height or self.HEIGHT)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 4, 10, 4)
        layout.setSpacing(6)

        self._icon = icon_label(self, icon_name, 18, PRIMARY)
        layout.addWidget(self._icon)

        self._label = Label(
            self,
            text=text,
            text_font=font(13, "bold"),
            text_color=TEXT_PRIMARY,
            wraplength=140,
        )
        self._label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        layout.addWidget(self._label, 1)

        self._radio: Optional[QRadioButton] = None
        if style == "outline":
            self._radio = QRadioButton(self)
            self._radio.setAutoExclusive(False)
            self._radio.clicked.connect(self._select)
            layout.addWidget(self._radio)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._select()
        super().mousePressEvent(event)

    def enterEvent(self, event) -> None:
        if not self.is_selected():
            self._set_prop("hovered", True)
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._set_prop("hovered", False)
        super().leaveEvent(event)

    def _set_prop(self, name: str, val: bool) -> None:
        if self.property(name) == val:
            return
        self.setProperty(name, val)
        self.style().unpolish(self)
        self.style().polish(self)

    def _select(self) -> None:
        self._variable.set(self._value)
        if self._command is not None:
            self._command()

    def is_selected(self) -> bool:
        return str(self._variable.get()) == str(self._value)

    def apply_state(self, selected: bool) -> None:
        self._set_prop("selected", selected)
        if selected:
            self._set_prop("hovered", False)
        if self._radio is not None:
            self._radio.blockSignals(True)
            self._radio.setChecked(selected)
            self._radio.blockSignals(False)

        if self._style == "filled":
            self._label.configure(text_color=WHITE if selected else TEXT_PRIMARY)
            recolor_icon(self._icon, WHITE if selected else PRIMARY)
        else:
            self._label.configure(text_color=TEXT_PRIMARY)
            recolor_icon(self._icon, PRIMARY)


class ToggleSwitch(QCheckBox):
    """Современный переключатель-тумблер (44x24) с нативной отрисовкой."""

    def __init__(
        self,
        master: Optional[QWidget],
        text: str,
        variable: ObservableVar,
        command: Optional[Callable[[], None]] = None,
    ):
        super().__init__(text, master)
        self._var = variable
        self._command = command
        self.setFont(font(13))
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setChecked(bool(variable.get()))

        variable.changed.connect(self._on_var_changed)
        self.toggled.connect(self._on_toggled)

    def sizeHint(self) -> QSize:
        fm = self.fontMetrics()
        text_w = fm.horizontalAdvance(self.text())
        return QSize(44 + 10 + text_w + 6, 26)

    def _on_var_changed(self, value: Any) -> None:
        checked = bool(value)
        if self.isChecked() != checked:
            self.blockSignals(True)
            self.setChecked(checked)
            self.blockSignals(False)
            self.update()

    def _on_toggled(self, checked: bool) -> None:
        self._var.set(bool(checked))
        if self._command is not None:
            self._command()

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        track_w, track_h = 44, 24
        y = (self.height() - track_h) // 2
        if not self.isEnabled():
            track_color = QColor(CARD_BORDER)
        elif self.isChecked():
            track_color = QColor(PRIMARY)
        else:
            track_color = QColor(TRACK)

        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(track_color)
        painter.drawRoundedRect(0, y, track_w, track_h, track_h / 2, track_h / 2)

        knob_d = 18
        knob_x = track_w - knob_d - 3 if self.isChecked() else 3
        knob_y = y + (track_h - knob_d) // 2
        painter.setBrush(QColor(WHITE))
        painter.drawEllipse(knob_x, knob_y, knob_d, knob_d)

        painter.setPen(QPen(QColor(TEXT_PRIMARY if self.isEnabled() else TEXT_MUTED)))
        painter.setFont(self.font())
        painter.drawText(
            track_w + 10,
            0,
            self.width() - track_w - 10,
            self.height(),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            self.text(),
        )

    def configure(self, **kwargs) -> None:
        if "state" in kwargs:
            self.setEnabled(kwargs["state"] != "disabled")

    def cget(self, key: str) -> Any:
        if key == "state":
            return "normal" if self.isEnabled() else "disabled"
        if key == "text":
            return self.text()
        return None


class CheckBox(QCheckBox):
    """Флажок с привязкой к ObservableVar."""

    def __init__(
        self,
        master: Optional[QWidget],
        text: str,
        variable: ObservableVar,
        command: Optional[Callable[[], None]] = None,
    ):
        super().__init__(text, master)
        self._var = variable
        self._command = command
        self.setFont(font(13))
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setChecked(bool(variable.get()))

        variable.changed.connect(self._on_var_changed)
        self.toggled.connect(self._on_toggled)

    def _on_var_changed(self, value: Any) -> None:
        checked = bool(value)
        if self.isChecked() != checked:
            self.blockSignals(True)
            self.setChecked(checked)
            self.blockSignals(False)

    def _on_toggled(self, checked: bool) -> None:
        self._var.set(bool(checked))
        if self._command is not None:
            self._command()

    def configure(self, **kwargs) -> None:
        if "state" in kwargs:
            self.setEnabled(kwargs["state"] != "disabled")

    def cget(self, key: str) -> Any:
        if key == "state":
            return "normal" if self.isEnabled() else "disabled"
        if key == "text":
            return self.text()
        return None


class LineEdit(QLineEdit):
    """Поле ввода с привязкой к ObservableVar и совместимым API."""

    def __init__(
        self,
        master: Optional[QWidget],
        textvariable: Optional[ObservableVar] = None,
        placeholder_text: str = "",
        show: str = "",
        width: int = 0,
    ):
        super().__init__(master)
        self._var = textvariable
        self.setFont(font(13))
        self.setFixedHeight(CONTROL_HEIGHT)
        if placeholder_text:
            self.setPlaceholderText(placeholder_text)
        if show:
            self.setEchoMode(QLineEdit.EchoMode.Password)
        if width > 0:
            self.setFixedWidth(width)

        if textvariable is not None:
            self.setText(str(textvariable.get()))
            textvariable.changed.connect(self._on_var_changed)
            self.textChanged.connect(self._on_text_changed)

    def _on_var_changed(self, value: Any) -> None:
        text = str(value)
        if self.text() != text:
            self.blockSignals(True)
            self.setText(text)
            self.blockSignals(False)

    def _on_text_changed(self, text: str) -> None:
        if self._var is not None:
            self._var.set(text)

    def focus_set(self) -> None:
        self.setFocus()

    def configure(self, **kwargs) -> None:
        if "state" in kwargs:
            self.setEnabled(kwargs["state"] != "disabled")
        if "placeholder_text" in kwargs:
            self.setPlaceholderText(kwargs["placeholder_text"])
        if "show" in kwargs:
            self.setEchoMode(
                QLineEdit.EchoMode.Password if kwargs["show"] else QLineEdit.EchoMode.Normal
            )

    def cget(self, key: str) -> Any:
        if key == "show":
            return "•" if self.echoMode() == QLineEdit.EchoMode.Password else ""
        if key == "state":
            return "normal" if self.isEnabled() else "disabled"
        return None

    def grid(self) -> None:
        self.show()

    def grid_remove(self) -> None:
        self.hide()

    def winfo_manager(self) -> str:
        return "" if self.isHidden() else "grid"

    def winfo_ismapped(self) -> bool:
        return not self.isHidden()


class ComboBox(QComboBox):
    """Выпадающий список с привязкой к ObservableVar и поддержкой readonly/editable."""

    def __init__(
        self,
        master: Optional[QWidget],
        variable: ObservableVar,
        values: Iterable[str],
        width: int = 120,
        state: str = "normal",
        command: Optional[Callable[[str], None]] = None,
    ):
        super().__init__(master)
        self._var = variable
        self._command = command
        self.setFont(font(13))
        self.setFixedHeight(CONTROL_HEIGHT)
        self.setMinimumWidth(width)
        self.setMaxVisibleItems(20)
        self.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)

        self._apply_state(state)
        self.set_values(list(values))
        self._sync_from_var(variable.get())

        variable.changed.connect(self._sync_from_var)
        self.currentTextChanged.connect(self._on_text_changed)

    def _ensure_completer(self) -> None:
        if not self.isEditable():
            return
        completer = self.completer()
        if completer is None:
            completer = QCompleter(self.model(), self)
            self.setCompleter(completer)
        else:
            completer.setModel(self.model())
        completer.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        completer.setFilterMode(Qt.MatchFlag.MatchContains)
        completer.setCompletionMode(QCompleter.CompletionMode.PopupCompletion)

    def _apply_state(self, state: str) -> None:
        if state == "disabled":
            self.setEnabled(False)
        else:
            self.setEnabled(True)
            editable = state == "normal"
            if self.isEditable() != editable:
                cur = str(self._var.get())
                if not editable:
                    self.setCompleter(None)
                self.setEditable(editable)
                if editable:
                    if self.lineEdit() is not None:
                        self.lineEdit().setFont(font(13))
                    self._ensure_completer()
                self._sync_from_var(cur)
            elif editable:
                self._ensure_completer()

    def set_values(self, values: list[str]) -> None:
        cur = str(self._var.get())
        self.blockSignals(True)
        self.clear()
        self.addItems(values)
        idx = self.findText(cur)
        if idx >= 0:
            self.setCurrentIndex(idx)
        elif self.isEditable():
            self.setEditText(cur)
        self.blockSignals(False)

    def _sync_from_var(self, value: Any) -> None:
        text = str(value)
        if self.currentText() == text:
            return
        self.blockSignals(True)
        idx = self.findText(text)
        if idx >= 0:
            self.setCurrentIndex(idx)
        elif self.isEditable():
            self.setEditText(text)
        self.blockSignals(False)

    def _on_text_changed(self, text: str) -> None:
        self._var.set(text)
        if self._command is not None:
            self._command(text)

    def configure(self, **kwargs) -> None:
        if "values" in kwargs:
            self.set_values(list(kwargs["values"]))
        if "state" in kwargs:
            self._apply_state(kwargs["state"])

    def cget(self, key: str) -> Any:
        if key == "values":
            return [self.itemText(i) for i in range(self.count())]
        if key == "state":
            if not self.isEnabled():
                return "disabled"
            return "normal" if self.isEditable() else "readonly"
        return None

    def grid(self) -> None:
        self.show()

    def grid_remove(self) -> None:
        self.hide()

    def winfo_manager(self) -> str:
        return "" if self.isHidden() else "grid"

    def winfo_ismapped(self) -> bool:
        return not self.isHidden()


class Slider(QSlider):
    """Горизонтальный слайдер с поддержкой float/int шагов и ObservableVar."""

    def __init__(
        self,
        master: Optional[QWidget],
        from_: float,
        to: float,
        number_of_steps: int,
        variable: ObservableVar,
        command: Optional[Callable[[float], None]] = None,
        width: int = 0,
    ):
        super().__init__(Qt.Orientation.Horizontal, master)
        self._from = float(from_)
        self._to = float(to)
        self._steps = max(1, int(number_of_steps))
        self._var = variable
        self._command = command
        self._is_int = isinstance(variable.get(), int) and not isinstance(variable.get(), bool)

        self.setRange(0, self._steps)
        self.setFixedHeight(26)
        if width > 0:
            self.setFixedWidth(width)

        self._sync_from_var(variable.get())
        variable.changed.connect(self._sync_from_var)
        self.valueChanged.connect(self._on_slider_moved)

    def _val_to_step(self, value: float) -> int:
        span = self._to - self._from
        if span <= 0:
            return 0
        ratio = max(0.0, min(1.0, (float(value) - self._from) / span))
        return int(round(ratio * self._steps))

    def _step_to_val(self, step: int) -> float:
        span = self._to - self._from
        val = self._from + (step / self._steps) * span
        return int(round(val)) if self._is_int else val

    def _sync_from_var(self, value: Any) -> None:
        try:
            num = float(value)
        except (TypeError, ValueError):
            return
        target_step = self._val_to_step(num)
        if self.value() != target_step:
            self.blockSignals(True)
            self.setValue(target_step)
            self.blockSignals(False)

    def _on_slider_moved(self, step: int) -> None:
        val = self._step_to_val(step)
        self._var.set(val)
        if self._command is not None:
            self._command(val)

    def set(self, value: float) -> None:
        clamped = max(self._from, min(self._to, float(value)))
        final = int(round(clamped)) if self._is_int else clamped
        self._var.set(final)
        self._sync_from_var(final)

    def configure(self, **kwargs) -> None:
        reconfigure = False
        if "from_" in kwargs:
            self._from = float(kwargs["from_"])
            reconfigure = True
        if "to" in kwargs:
            self._to = float(kwargs["to"])
            reconfigure = True
        if "number_of_steps" in kwargs:
            self._steps = max(1, int(kwargs["number_of_steps"]))
            reconfigure = True
        if reconfigure:
            self.blockSignals(True)
            self.setRange(0, self._steps)
            self.blockSignals(False)
            self._sync_from_var(self._var.get())
        if "state" in kwargs:
            self.setEnabled(kwargs["state"] != "disabled")

    def cget(self, key: str) -> Any:
        if key == "to":
            return int(self._to) if self._is_int else self._to
        if key == "from_":
            return int(self._from) if self._is_int else self._from
        if key == "number_of_steps":
            return self._steps
        if key == "state":
            return "normal" if self.isEnabled() else "disabled"
        return None


class Button(QPushButton):
    """Кнопка с совместимым configure(state=...) и адаптерами видимости."""

    def __init__(
        self,
        master: Optional[QWidget],
        text: str,
        command: Optional[Callable[[], None]] = None,
        width: int = 0,
        height: int = CONTROL_HEIGHT,
        icon_name: str = "",
        icon_color: str = WHITE,
        icon_px: int = 18,
        object_name: str = "SecondaryButton",
    ):
        super().__init__(text, master)
        self.setObjectName(object_name)
        self.setFixedHeight(height)
        if width > 0:
            self.setFixedWidth(width)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._icon_color = icon_color
        self._icon_px = icon_px
        if icon_name:
            self.setIcon(icon(icon_name, icon_px, icon_color))
            self.setIconSize(QSize(icon_px, icon_px))
        if command is not None:
            self.clicked.connect(command)

    def configure(self, **kwargs) -> None:
        if "state" in kwargs:
            self.setEnabled(kwargs["state"] != "disabled")
        if "text" in kwargs:
            self.setText(str(kwargs["text"]))
        if "icon_name" in kwargs:
            ic_name = str(kwargs["icon_name"])
            self.setIcon(icon(ic_name, self._icon_px, self._icon_color) if ic_name else QIcon())

    def cget(self, key: str) -> Any:
        if key == "text":
            return self.text()
        if key == "state":
            return "normal" if self.isEnabled() else "disabled"
        return None

    def grid(self) -> None:
        self.show()

    def grid_remove(self) -> None:
        self.hide()

    def winfo_manager(self) -> str:
        return "" if self.isHidden() else "grid"

    def winfo_ismapped(self) -> bool:
        return not self.isHidden()


class ProgressBar(QProgressBar):
    """Полоса прогресса с диапазоном [0.0, 1.0]."""

    SCALE = 1000

    def __init__(self, master: Optional[QWidget] = None):
        super().__init__(master)
        self.setRange(0, self.SCALE)
        self.setValue(0)
        self.setTextVisible(False)
        self.setFixedHeight(8)

    def set(self, value: float) -> None:
        clamped = max(0.0, min(1.0, float(value)))
        self.setValue(int(round(clamped * self.SCALE)))

    def get(self) -> float:
        return self.value() / self.SCALE


class LogTextEdit(QPlainTextEdit):
    """Быстрый виджет лога с поддержкой stdout/stderr-тегов и контекстного меню."""

    MAX_BLOCKS = 8000

    def __init__(self, master: Optional[QWidget] = None):
        super().__init__(master)
        self.setObjectName("LogBox")
        self.setReadOnly(True)
        self.setMaximumBlockCount(self.MAX_BLOCKS)
        self.setMinimumHeight(130)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.customContextMenuRequested.connect(self._show_context_menu)

        self._fmt_stdout = QTextCharFormat()
        self._fmt_stdout.setForeground(QColor(TEXT_PRIMARY))
        self._fmt_stderr = QTextCharFormat()
        self._fmt_stderr.setForeground(QColor(DANGER))

    def append_batch(self, items: list[tuple[str, str]]) -> None:
        if not items:
            return
        cursor = self.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        for message, tag in items:
            fmt = self._fmt_stderr if tag == "stderr" else self._fmt_stdout
            cursor.insertText(message, fmt)
        self.setTextCursor(cursor)
        self.ensureCursorVisible()

    def _show_context_menu(self, pos) -> None:
        menu = QMenu(self)
        copy_act = menu.addAction("Копировать")
        copy_act.setEnabled(self.textCursor().hasSelection())
        copy_act.triggered.connect(self.copy)
        clear_act = menu.addAction("Очистить лог")
        clear_act.triggered.connect(self.clear)
        menu.exec(self.mapToGlobal(pos))


# --------------------------------------------------------------------------
# Фабрики элементов управления
# --------------------------------------------------------------------------
def primary_button(
    master: Optional[QWidget],
    text: str,
    command: Optional[Callable[[], None]] = None,
    width: int = 0,
    height: int = BUTTON_PRIMARY_HEIGHT,
    icon_name: str = "",
) -> Button:
    return Button(
        master,
        text=text,
        command=command,
        width=width,
        height=height,
        icon_name=icon_name,
        icon_color=WHITE,
        icon_px=18,
        object_name="PrimaryButton",
    )


def secondary_button(
    master: Optional[QWidget],
    text: str,
    command: Optional[Callable[[], None]] = None,
    width: int = 0,
    height: int = CONTROL_HEIGHT,
    icon_name: str = "",
) -> Button:
    return Button(
        master,
        text=text,
        command=command,
        width=width,
        height=height,
        icon_name=icon_name,
        icon_color=PRIMARY,
        icon_px=18,
        object_name="SecondaryButton",
    )


def danger_button(
    master: Optional[QWidget],
    text: str,
    command: Optional[Callable[[], None]] = None,
    width: int = 0,
) -> Button:
    return Button(
        master,
        text=text,
        command=command,
        width=width,
        height=BUTTON_PRIMARY_HEIGHT,
        icon_name="stop",
        icon_color=WHITE,
        icon_px=18,
        object_name="DangerButton",
    )


def value_box(
    master: Optional[QWidget],
    text: str = "",
    textvariable: Optional[ObservableVar] = None,
    width: int = 70,
) -> Label:
    return Label(
        master,
        text=text,
        textvariable=textvariable,
        text_font=font(13),
        text_color=TEXT_PRIMARY,
        anchor="center",
        width=width,
        height=CONTROL_HEIGHT,
        object_name="ValueBox",
    )


def toggle(
    master: Optional[QWidget],
    text: str,
    variable: ObservableVar,
    command: Optional[Callable[[], None]] = None,
) -> ToggleSwitch:
    return ToggleSwitch(master, text=text, variable=variable, command=command)


def checkbox(
    master: Optional[QWidget],
    text: str,
    variable: ObservableVar,
    command: Optional[Callable[[], None]] = None,
) -> CheckBox:
    return CheckBox(master, text=text, variable=variable, command=command)


def combo(
    master: Optional[QWidget],
    variable: ObservableVar,
    values: Iterable[str],
    width: int = 0,
    state: str = "normal",
    command: Optional[Callable[[str], None]] = None,
) -> ComboBox:
    return ComboBox(
        master,
        variable=variable,
        values=values,
        width=width or 120,
        state=state,
        command=command,
    )
