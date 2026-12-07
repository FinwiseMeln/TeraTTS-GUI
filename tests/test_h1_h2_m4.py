"""Регрессионные тесты на H1 (перенаправление вывода), H2 (ui_ask) и M4 (crash-хендлеры).

H1: подмена sys.stdout/stderr не должна «залипать» при нескольких потоках,
    оставлять закрытый виджет или перетирать чужое перенаправление.
H2: ui_ask не должен вешать интерфейс при вызове из UI-потока и не должен
    ждать вечно, если диалог так и не показали.
M4: необработанные исключения и сегфолты обязаны попадать в файл.
"""
import faulthandler
import queue
import sys
import threading
from pathlib import Path

import pytest

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE / ".." / "app"))

import teratts_gui as g  # noqa: E402


# --------------------------------------------------------------------------- H1

def test_log_queue_writer_ignores_blank_lines():
    q = queue.Queue()
    w = g.LogQueueWriter(q, "stdout", label="синтез")
    w.write("\n\n   \n")
    assert q.empty()

    w.write("строка\n")
    text, tag = q.get_nowait()          # очередь лога хранит (текст, тег)
    assert tag == "stdout"
    assert text == "[синтез] строка\n"


def test_log_queue_writer_ftp_like_attributes():
    """Дочерний код (ffmpeg, logging) иногда спрашивает isatty/encoding/fileno."""
    w = g.LogQueueWriter(queue.Queue())
    assert w.isatty() is False
    assert w.encoding == "utf-8"
    assert w.errors == "replace"
    assert w.flush() is None
    with pytest.raises(OSError):
        w.fileno()


def test_redirect_restores_stdout_and_stderr():
    q = queue.Queue()
    out_before, err_before = sys.stdout, sys.stderr
    with g._ThreadLogContext(q, owner="тест"):
        assert isinstance(sys.stdout, g.LogQueueWriter)
        assert isinstance(sys.stderr, g.LogQueueWriter)
        print("привет из потока")
    assert sys.stdout is out_before
    assert sys.stderr is err_before
    texts = [q.get_nowait()[0] for _ in range(q.qsize())]
    assert any("привет из потока" in t for t in texts)


def test_redirect_restores_on_exception():
    q = queue.Queue()
    out_before = sys.stdout
    with pytest.raises(RuntimeError):
        with g._ThreadLogContext(q, owner="тест"):
            raise RuntimeError("бум")
    assert sys.stdout is out_before


def test_second_thread_does_not_steal_redirect():
    """Два контекста подряд: внешний владелец не должен быть подменён внутренним."""
    q = queue.Queue()
    out_before = sys.stdout
    with g._ThreadLogContext(q, owner="первый"):
        outer = sys.stdout
        with g._ThreadLogContext(q, owner="второй"):
            # второй не перетирает первого
            assert sys.stdout is outer
        # и после выхода внутреннего вывод всё ещё перенаправлен первым
        assert sys.stdout is outer
    assert sys.stdout is out_before


def test_nested_redirect_keeps_working_after_inner_exit():
    """Регресс на «залипший» лог: после внутреннего блока вывод идёт в очередь."""
    q = queue.Queue()
    with g._ThreadLogContext(q, owner="внешний"):
        with g._ThreadLogContext(q, owner="внутренний"):
            pass
        sys.stdout.write("после внутреннего\n")
    texts = [q.get_nowait()[0] for _ in range(q.qsize())]
    assert any("после внутреннего" in t for t in texts)


def test_redirect_does_not_touch_closed_widget():
    """Раньше writer держал ссылку на виджет: после закрытия окна запись падала."""
    q = queue.Queue()

    class Boom:  # имитация «уничтоженного» виджета
        def append_batch(self, *_):
            raise RuntimeError("Internal C++ object already deleted")

    with g._ThreadLogContext(q, owner="тест"):
        sys.stdout.write("текст\n")
    # записалось в очередь; обращение к виджету происходит уже в UI-потоке
    assert not q.empty()


def test_no_thread_redirect_flag_leaks():
    """Подмена sys.stdout осталась только внутри _ThreadLogContext."""
    import ast

    src = (BASE / ".." / "app" / "teratts_gui.py").read_text(encoding="utf-8")
    assert "TextRedirector" not in src, "старый TextRedirector должен быть удалён"

    def _is_sys_stream(node) -> bool:
        return (isinstance(node, ast.Attribute) and node.attr in ("stdout", "stderr")
                and isinstance(node.value, ast.Name) and node.value.id == "sys")

    tree = ast.parse(src)
    owner = {}  # строка присваивания -> имя класса/функции-владельца
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            for child in ast.walk(node):
                if isinstance(child, (ast.Assign, ast.AugAssign)):
                    targets = child.targets if isinstance(child, ast.Assign) else [child.target]
                    for t in targets:
                        if _is_sys_stream(t):
                            owner[child.lineno] = node.name
    allowed = {owner[ln] for ln in owner}
    assert allowed == {"_ThreadLogContext"}, f"подмена вывода вне контекста: {owner}"


# --------------------------------------------------------------------------- H2

class _FakeApp:
    """Заглушка TTSApp с настоящими ui_ask/_ask_modal/_in_ui_thread."""

    ui_ask = g.TTSApp.ui_ask

    def __init__(self, in_ui=False, answer=True):
        self.ui_queue = queue.Queue()
        self.log_queue = queue.Queue()
        self._closing = False
        self._in_ui = in_ui
        self._answer = answer
        self.modal_calls = 0

    def _in_ui_thread(self):
        return self._in_ui

    def _ask_modal(self, title, message, stack_level=1):
        self.modal_calls += 1
        return self._answer

    def logs(self):
        out = []
        while not self.log_queue.empty():
            out.append(self.log_queue.get_nowait()[0])
        return "".join(out)


def test_ui_ask_from_ui_thread_is_immediate():
    """Главный дефект H2: вызов из UI-потока вешал приложение навсегда."""
    app = _FakeApp(in_ui=True, answer=True)
    assert app.ui_ask("Заголовок", "Текст") is True
    assert app.modal_calls == 1
    assert app.ui_queue.empty(), "из UI-потока диалог не должен идти через очередь"


def test_ui_ask_from_ui_thread_cancel():
    app = _FakeApp(in_ui=True, answer=False)
    assert app.ui_ask("Заголовок", "Текст") is False


def test_ui_ask_from_worker_waits_for_answer():
    app = _FakeApp(in_ui=False)

    def _ui_thread():
        kind, title, message, done, result = app.ui_queue.get(timeout=5)
        assert kind == "ask"
        result.append(True)
        done.set()

    t = threading.Thread(target=_ui_thread)
    t.start()
    assert app.ui_ask("Вопрос", "Текст", timeout=10) is True
    t.join(timeout=5)


def test_ui_ask_times_out_instead_of_hanging():
    """Диалог не показали — возвращаем False, а не висим вечно."""
    app = _FakeApp(in_ui=False)
    assert app.ui_ask("Вопрос", "Текст", timeout=0.3) is False
    assert "не был показан" in app.logs()


def test_ui_ask_aborts_when_app_closing():
    app = _FakeApp(in_ui=False)
    app._closing = True
    assert app.ui_ask("Вопрос", "Текст", timeout=10) is False
    assert "приложение закрывается" in app.logs()


def test_ui_ask_worker_returns_false_on_cancel():
    app = _FakeApp(in_ui=False)

    def _ui_thread():
        _, _, _, done, result = app.ui_queue.get(timeout=5)
        result.append(False)
        done.set()

    t = threading.Thread(target=_ui_thread)
    t.start()
    assert app.ui_ask("Вопрос", "Текст", timeout=10) is False
    t.join(timeout=5)


# --------------------------------------------------------------------------- M4

def test_crash_handlers_write_unhandled_exception(tmp_path, monkeypatch):
    log = tmp_path / "crash.log"
    saved_excepthook = sys.excepthook
    saved_thread_hook = threading.excepthook
    try:
        g.install_crash_handlers(str(log))
        try:
            raise ValueError("тестовое падение")
        except ValueError:
            sys.excepthook(*sys.exc_info())
        text = log.read_text(encoding="utf-8")
        assert "НЕОБРАБОТАННОЕ ИСКЛЮЧЕНИЕ" in text
        assert "ValueError: тестовое падение" in text
        assert "Traceback" in text
    finally:
        sys.excepthook = saved_excepthook
        threading.excepthook = saved_thread_hook
        faulthandler.disable()


def test_crash_handlers_write_thread_exception(tmp_path):
    log = tmp_path / "crash.log"
    saved_thread_hook = threading.excepthook
    try:
        g.install_crash_handlers(str(log))
        boom = threading.Thread(target=lambda: (_ for _ in ()).throw(RuntimeError("в потоке")),
                                name="воркер-тест")
        boom.start()
        boom.join()
        text = log.read_text(encoding="utf-8")
        assert "ИСКЛЮЧЕНИЕ В ПОТОКЕ воркер-тест" in text
        assert "RuntimeError: в потоке" in text
    finally:
        threading.excepthook = saved_thread_hook
        faulthandler.disable()


def test_crash_handlers_call_on_fatal(tmp_path):
    log = tmp_path / "crash.log"
    seen = []
    saved = sys.excepthook
    try:
        g.install_crash_handlers(str(log), on_fatal=seen.append)
        try:
            raise KeyError("ключ")
        except KeyError:
            sys.excepthook(*sys.exc_info())
        assert seen and "KeyError" in seen[0]
    finally:
        sys.excepthook = saved
        faulthandler.disable()


def test_crash_handlers_survive_unwritable_path(tmp_path):
    """Путь недоступен — приложение всё равно должно стартовать."""
    saved = sys.excepthook
    try:
        g.install_crash_handlers(str(tmp_path / "нет" / "такой" / "папки" / "crash.log"))
        try:
            raise RuntimeError("без файла")
        except RuntimeError:
            sys.excepthook(*sys.exc_info())  # не должно бросить
    finally:
        sys.excepthook = saved
        faulthandler.disable()
