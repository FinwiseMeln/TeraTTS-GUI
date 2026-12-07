"""Регрессионные тесты на правки C1 (запрет перезаписи) и C2 (секреты в env).

C1: результат многочасового синтеза не должен исчезать из-за совпадения имён.
C2: дочерние процессы не наследуют API-ключи и токены из окружения пользователя.
"""
import os
import sys
from pathlib import Path

import pytest

BASE = Path(__file__).resolve().parent
GUI_DIR = BASE / ".." / "app"
sys.path.insert(0, str(GUI_DIR))

import secrets_utils as su  # noqa: E402
import teratts_gui as g  # noqa: E402


# --------------------------------------------------------------------------- C2

@pytest.mark.parametrize(
    "name",
    [
        "OPENROUTER_API_KEY", "FISH_API_KEY", "REFORMBOSS_API_KEY",
        "GH_TOKEN", "AUTH_TOKEN", "ANTHROPIC_AUTH_TOKEN",
        "AWS_SECRET_ACCESS_KEY", "DB_PASSWORD", "HF_PRIVATE_KEY",
        "openrouter_api_key",  # регистр не важен
    ],
)
def test_secret_env_names_are_recognised(name):
    assert su.is_secret_env_name(name), f"{name} должен считаться секретом"


@pytest.mark.parametrize(
    "name",
    [
        "PATH", "TEMP", "SYSTEMROOT", "USERPROFILE", "PYTHONUTF8",
        "CUDA_PATH_V12_4", "TRANSFORMERS_VERBOSITY",
        # не секреты, хотя содержат «TOKEN» как подстроку
        "TOKENIZERS_PARALLELISM", "HINDSIGHT_API_RETAIN_MAX_COMPLETION_TOKENS",
    ],
)
def test_system_env_names_survive(name):
    assert not su.is_secret_env_name(name), f"{name} нельзя вырезать — сломается запуск"


def test_subprocess_env_strips_secrets_keeps_system(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-v1-deadbeef")
    monkeypatch.setenv("FISH_API_KEY", "sk-fish-deadbeef")
    monkeypatch.setenv("GH_TOKEN", "ghp_deadbeef")
    monkeypatch.setenv("PATH", r"C:\Windows\system32")
    monkeypatch.setenv("PYTHONUTF8", "1")

    env = su.subprocess_env()

    assert "OPENROUTER_API_KEY" not in env
    assert "FISH_API_KEY" not in env
    assert "GH_TOKEN" not in env
    assert env["PATH"] == r"C:\Windows\system32"
    assert env["PYTHONUTF8"] == "1"


def test_subprocess_env_explicit_extra(monkeypatch):
    """Аннотатору ключ нужен: передаём его явно, остальные секреты — не передаём."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-v1-aaaa")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-bbbb")

    env = su.subprocess_env({"OPENROUTER_API_KEY": "sk-or-v1-aaaa", "EMPTY": ""})

    assert env["OPENROUTER_API_KEY"] == "sk-or-v1-aaaa"
    assert "ANTHROPIC_API_KEY" not in env
    assert "EMPTY" not in env  # пустые значения не добавляются


def test_no_leak_into_os_environ(monkeypatch):
    """subprocess_env не должен мутировать окружение самого приложения."""
    monkeypatch.setenv("FISH_API_KEY", "sk-fish-zzz")
    before = dict(os.environ)
    su.subprocess_env({"OPENROUTER_API_KEY": "x"})
    assert dict(os.environ) == before


# --------------------------------------------------------------------------- C1

class _App:
    """Минимальная заглушка TeraTTSApp: только то, что нужно _safe_move_file/_plan_output_path."""

    _safe_move_file = g.TTSApp._safe_move_file
    _unique_path = staticmethod(g.TTSApp._unique_path)
    _archive_overwrite = staticmethod(g.TTSApp._archive_overwrite)
    _plan_output_path = g.TTSApp._plan_output_path

    def __init__(self):
        import queue
        self.log_queue = queue.Queue()
        self._active_overwrite = False
        self._planned_outputs = set()

    def logs(self):
        out = []
        while not self.log_queue.empty():
            out.append(self.log_queue.get_nowait()[0])
        return "".join(out)


def _make_file(path: Path, content: bytes = b"audio") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def test_existing_output_is_not_overwritten(tmp_path):
    """Главный сценарий C1: файл уже есть → старый цел, новый рядом с суффиксом."""
    app = _App()
    src = _make_file(tmp_path / "src" / "final.mp3", b"NEW-AUDIO")
    dst = _make_file(tmp_path / "out" / "книга.mp3", b"OLD-AUDIO-6-HOURS")

    result = app._safe_move_file(str(src), str(dst))

    assert Path(result) != dst
    assert Path(result).name == "книга__2.mp3"
    assert dst.read_bytes() == b"OLD-AUDIO-6-HOURS", "старый результат обязан остаться"
    assert Path(result).read_bytes() == b"NEW-AUDIO"
    assert "оставляю прежний" in app.logs()
    assert not src.exists()


def test_second_run_gets_third_suffix(tmp_path):
    app = _App()
    dst = _make_file(tmp_path / "out" / "книга.mp3", b"OLD")
    _make_file(tmp_path / "out" / "книга__2.mp3", b"SECOND")
    src = _make_file(tmp_path / "src" / "f.mp3", b"THIRD")

    result = app._safe_move_file(str(src), str(dst))

    assert Path(result).name == "книга__3.mp3"
    assert dst.read_bytes() == b"OLD"
    assert (tmp_path / "out" / "книга__2.mp3").read_bytes() == b"SECOND"


def test_explicit_overwrite_archives_old_version(tmp_path):
    """Явная перезапись разрешена — но старая версия уходит в .overwritten/."""
    app = _App()
    app._active_overwrite = True
    src = _make_file(tmp_path / "src" / "f.mp3", b"NEW")
    dst = _make_file(tmp_path / "out" / "книга.mp3", b"OLD")

    result = app._safe_move_file(str(src), str(dst))

    assert Path(result) == dst
    assert dst.read_bytes() == b"NEW"
    archived = tmp_path / "out" / ".overwritten" / "книга.mp3"
    assert archived.read_bytes() == b"OLD", "перезапись не должна терять старую версию"


def test_fresh_path_moves_normally(tmp_path):
    app = _App()
    src = _make_file(tmp_path / "src" / "f.mp3", b"AUDIO")
    dst = tmp_path / "out" / "новый.mp3"

    result = app._safe_move_file(str(src), str(dst))

    assert Path(result) == dst
    assert dst.read_bytes() == b"AUDIO"


def test_plan_output_path_mirrors_source_tree(tmp_path):
    """Разные подпапки источника → разные папки результата (не склеиваются)."""
    app = _App()
    out = str(tmp_path / "out")

    p1 = app._plan_output_path(out, os.path.join("Глава 1"), "01", "mp3", overwrite=False)
    p2 = app._plan_output_path(out, os.path.join("Глава 2"), "01", "mp3", overwrite=False)

    assert p1 != p2
    assert Path(p1).parent.name == "Глава 1"
    assert Path(p2).parent.name == "Глава 2"
    assert Path(p1).parent.is_dir() and Path(p2).parent.is_dir()


def test_plan_output_path_avoids_collision_without_overwrite(tmp_path):
    app = _App()
    out = str(tmp_path / "out")
    _make_file(Path(out) / "книга.mp3", b"OLD")

    planned = app._plan_output_path(out, "", "книга", "mp3", overwrite=False)

    assert Path(planned).name == "книга__2.mp3"
    assert (Path(out) / "книга.mp3").read_bytes() == b"OLD"
    assert "уже занято" in app.logs()


def test_plan_output_path_keeps_name_when_overwrite_enabled(tmp_path):
    app = _App()
    out = str(tmp_path / "out")
    _make_file(Path(out) / "книга.mp3", b"OLD")

    planned = app._plan_output_path(out, "", "книга", "mp3", overwrite=True)

    assert Path(planned).name == "книга.mp3"


def test_plan_output_path_dedupes_twice_in_one_run(tmp_path):
    """Даже если файла на диске ещё нет, два одинаковых имени в одной пачке не склеятся."""
    app = _App()
    out = str(tmp_path / "out")

    first = app._plan_output_path(out, "", "01", "mp3", overwrite=False)
    second = app._plan_output_path(out, "", "01", "mp3", overwrite=False)

    assert first != second
    assert Path(second).name == "01__2.mp3"


def test_settings_default_is_no_overwrite():
    """Политика по умолчанию — не перезаписывать (осознанное решение, а не случайность)."""
    field = g.SynthSettings.__dataclass_fields__["overwrite_existing"]
    assert field.default is False
