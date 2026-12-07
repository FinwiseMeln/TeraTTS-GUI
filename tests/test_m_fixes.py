"""Тесты для дефектов, найденных по ходу (раунд 3): M-находки и линт-находки.

Покрыто:
* `check_queue` больше не теряет финальные статусы, если поток завершился,
  пока в очереди ещё лежали сообщения;
* `SynthWorker` действительно учитывает флаг `report_progress`;
* `annotator` пишет причину отказа блока в отчёт (`*.report.json`);
* регресс-проверки на линт-правки (`zip(..., strict=True)`, отсутствие мёртвого
  кода, чистый `ruff --select F,E9,B`).
"""

from __future__ import annotations

import ast
import pathlib
import queue
import subprocess
import sys

import pytest

BASE = pathlib.Path(__file__).resolve().parent
APP_DIR = BASE / ".." / "app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

GUI_PATH = APP_DIR / "teratts_gui.py"


# ---------------------------------------------------------------------------
# check_queue: финальные статусы не теряются
# ---------------------------------------------------------------------------

class _FakeTimer:
    def __init__(self) -> None:
        self.stopped = False

    def stop(self) -> None:
        self.stopped = True


class _FakeWidget:
    def __init__(self) -> None:
        self.state = None
        self.text = None

    def configure(self, **kwargs) -> None:
        if "state" in kwargs:
            self.state = kwargs["state"]
        if "text" in kwargs:
            self.text = kwargs["text"]


class _FakeThread:
    def __init__(self, alive: bool) -> None:
        self._alive = alive

    def is_alive(self) -> bool:
        return self._alive


class _QueueHost:
    """Минимальный носитель метода check_queue — без наследования QWidget.

    Копировать метод из класса виджета приходится потому, что создать настоящий
    TTSApp без дисплея нельзя (`object.__new__` для PySide6-классов запрещён).
    """
    check_queue = None  # подставляется в _make_queue_host


def _make_queue_host(gui_module, *, alive: bool, messages):
    """Собирает минимальный объект с нужными check_queue атрибутами."""
    host = _QueueHost()
    host.check_queue = gui_module.TTSApp.check_queue.__get__(host, _QueueHost)
    host._finish_queue_if_worker_done = (
        gui_module.TTSApp._finish_queue_if_worker_done.__get__(host, _QueueHost)
    )
    host.progress_queue = queue.Queue()
    for item in messages:
        host.progress_queue.put(item)
    host.processing_thread = _FakeThread(alive)
    host._queue_timer = _FakeTimer()
    host.start_button = _FakeWidget()
    host.stop_button = _FakeWidget()
    host.status_label = _FakeWidget()
    host._status_base = "Файл 1 из 1"
    host._eta_total = 0
    host._eta_done = 0
    host._eta_times = []
    host._queue_idle_ticks = 0
    return host


@pytest.fixture(scope="module")
def gui_module():
    """Импорт teratts_gui без создания окна (offscreen, без QApplication)."""
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    if str(APP_DIR) not in sys.path:
        sys.path.insert(0, str(APP_DIR))
    import teratts_gui  # noqa: PLC0415

    return teratts_gui


def test_final_status_consumed_after_thread_death(gui_module):
    """Поток уже мёртв, но в очереди лежит 'success' — сообщение должно быть прочитано."""
    host = _make_queue_host(gui_module, alive=False, messages=[("success", 3)])
    shown = []
    host._set_progress = lambda value: None
    host._update_progress_percent = lambda: None
    # подменяем модальные окна, чтобы тест не требовал дисплея
    host.processing_mode = type("M", (), {"get": lambda self: "batch"})()
    host._status_base = "Файл 1 из 1"

    class _Box:
        @staticmethod
        def information(*args, **kwargs):
            shown.append(args[1:])

        @staticmethod
        def warning(*args, **kwargs):
            shown.append(args[1:])

        @staticmethod
        def critical(*args, **kwargs):
            shown.append(args[1:])

    gui_module.QMessageBox = _Box
    host.check_queue()

    assert host.progress_queue.empty(), "очередь должна быть дочитана до конца"
    assert shown, "финальный статус success должен быть показан пользователю"


def test_queue_timer_not_stopped_while_messages_pending(gui_module):
    """Пока в очереди есть сообщения, таймер опроса не останавливается."""
    host = _make_queue_host(gui_module, alive=False, messages=[("progress", 0.1)])
    host._set_progress = lambda value: None
    host._update_progress_percent = lambda: None

    gui_module.QMessageBox = type(
        "B", (), {"information": staticmethod(lambda *a, **k: None),
                  "warning": staticmethod(lambda *a, **k: None),
                  "critical": staticmethod(lambda *a, **k: None)}
    )
    host.check_queue()
    assert host._queue_timer.stopped is False


def test_queue_timer_stopped_when_idle_twice(gui_module):
    """Очередь пуста два тика подряд — опрос останавливается, кнопки вернулись."""
    host = _make_queue_host(gui_module, alive=False, messages=[])
    host._set_progress = lambda value: None
    host._update_progress_percent = lambda: None

    host.check_queue()
    assert host._queue_timer.stopped is False, "первый пустой тик — ещё ждём"
    host.check_queue()
    assert host._queue_timer.stopped is True
    assert host.start_button.state == "normal"
    assert host.stop_button.state == "disabled"


def test_check_queue_survives_bad_message(gui_module):
    """Неизвестный тип сообщения не должен ломать цикл разбора очереди."""
    host = _make_queue_host(gui_module, alive=True, messages=[("неизвестный", None)])
    host._set_progress = lambda value: None
    host._update_progress_percent = lambda: None
    host.check_queue()  # не должно бросить исключение
    assert host.progress_queue.empty()


# ---------------------------------------------------------------------------
# SynthWorker.report_progress
# ---------------------------------------------------------------------------

def test_report_progress_flag_is_used(gui_module):
    """Флаг report_progress должен влиять на отправку прогресса, а не быть мёртвым."""
    source = GUI_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source)
    worker = next(
        n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == "SynthWorker"
    )
    func = None
    for node in ast.walk(worker):
        if not isinstance(node, ast.FunctionDef):
            continue
        names = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
        if "report_progress" in names:
            func = node
            break
    assert func is not None, "в SynthWorker нет метода, использующего report_progress"
    # внутри функции есть проверка `if report_progress:`
    guards = [
        n for n in ast.walk(func)
        if isinstance(n, ast.If) and isinstance(n.test, ast.Name) and n.test.id == "report_progress"
    ]
    assert guards, "report_progress принимается, но нигде не проверяется"


# ---------------------------------------------------------------------------
# annotator: причина отказа блока попадает в отчёт
# ---------------------------------------------------------------------------

def test_block_error_reaches_report(monkeypatch):
    import sys as _sys

    # annotator тянет openrouter_tts; на Windows это требует полного набора
    # модулей приложения, поэтому подменяем его заглушкой ДО импорта annotator
    try:
        import openrouter_tts  # noqa: F401
    except Exception:  # noqa: BLE001 — нет окружения приложения
        import types

        fake_ort = types.ModuleType("openrouter_tts")
        fake_ort.get_api_key = lambda key="": "test-key"
        monkeypatch.setitem(_sys.modules, "openrouter_tts", fake_ort)

    import annotator as ann

    monkeypatch.setattr(ann.o, "get_api_key", lambda key="": "test-key", raising=False)

    paragraphs = ["Первый абзац целиком.", "Второй абзац целиком."]
    text = "\n\n".join(paragraphs)

    monkeypatch.setattr(ann, "split_paragraphs", lambda t: list(paragraphs))
    monkeypatch.setattr(ann, "make_blocks", lambda p: [[0, 1]])
    monkeypatch.setattr(ann, "is_faithful", lambda original, annotated: True)

    calls = {"n": 0}

    def fake_ask(model, prompt, key):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("модель недоступна")   # падает весь блок
        return prompt  # поштучный повтор «успешен»

    monkeypatch.setattr(ann, "_ask", fake_ask)

    final, report = ann.annotate_text(text, api_key="test-key")

    assert len(report.results) == 2
    # сбой блока не должен исчезнуть из отчёта даже при удачном поштучном повторе
    assert report.block_errors, "причина отказа блока потерялась из отчёта"
    assert "модель недоступна" in " ".join(report.block_errors)
    import json as _json

    payload = _json.loads(report.to_json())
    assert payload["block_errors"], "block_errors не попадает в *.report.json"
    # при этом итоговый текст собран из удачных поштучных ответов
    assert "Первый абзац целиком." in final


# ---------------------------------------------------------------------------
# Линт: код остаётся чистым по F/E9/B
# ---------------------------------------------------------------------------

def test_ruff_clean():
    """`ruff --select F,E9,B` по модулям приложения не находит ошибок."""
    try:
        result = subprocess.run(
            ["ruff", "check", ".", "--select", "F,E9,B", "--output-format", "concise"],
            cwd=str(APP_DIR.resolve()),
            capture_output=True,
            text=True,
            timeout=120,
        )
    except FileNotFoundError:
        pytest.skip("ruff не установлен")
    assert result.returncode == 0, result.stdout + result.stderr


def test_no_bare_et_parseerror():
    """H6: в коде не осталось непокрытого `except ET.ParseError`."""
    source = (APP_DIR / "book_converter.py").read_text(encoding="utf-8")
    assert "except ET.ParseError" not in source


def test_dead_crash_hint_removed():
    """Мёртвый `_log_crash_hint` удалён (не вызывался ни разу)."""
    source = GUI_PATH.read_text(encoding="utf-8")
    assert "_log_crash_hint" not in source
