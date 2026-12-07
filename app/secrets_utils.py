"""Единая работа с секретами: чтение .env, приоритет ключей, маскирование токенов.

Раньше эти функции были продублированы в `fish_tts.py`, `openrouter_tts.py`,
`cloud_worker.py` и `teratts_gui.py` — четыре копии одного и того же кода с
разным приоритетом ключей (в fish/openrouter `.env` важнее окружения, в GUI — наоборот),
а `annotator.py` не был прикрыт маскированием вовсе. Теперь источник истины один.

Принципы:
* Значения из `.env` НЕ попадают в `os.environ`: окружение процесса наследуют
  дочерние процессы (ffmpeg) и видят внешние инструменты.
* Приоритет ключа: явное значение → переменная окружения → `.env`.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Callable, Iterable, Optional, Union

# F-04: маскировка токенов в текстах ошибок перед логированием/записью на диск.
# Тела ответов API/прокси могут эхом содержать заголовки запроса (Authorization).
_SECRET_RE = re.compile(
    r"(?i:(?:bearer|basic)\s+)[A-Za-z0-9._~+\-/]+=*"
    r"|(?i:(?:x-api-key|xi-api-key|api[_-]?key|access[_-]?token|auth[_-]?token|secret[_-]?key)\s*[:=]\s*['\"]?)[A-Za-z0-9._~+\-/]{12,}['\"]?"
    r"|sk-or-v1-[0-9a-fA-F]+"
    r"|sk-fish-[A-Za-z0-9_\-]+"
    r"|sk-[A-Za-z0-9_\-]{16,}"
    r"|gh[pousr]_[A-Za-z0-9]{20,}"
    r"|github_pat_[A-Za-z0-9_]{20,}"
)


def sanitize_secrets(text: str, *, extra_secrets: Optional[Iterable[str]] = None) -> str:
    """Заменяет Bearer/Basic, заголовки ключей и sk-/gh- токены на ``***``.

    `extra_secrets` — известные вызывающему коду секреты (например, hex-ключ без префикса),
    которые тоже нужно скрыть перед записью в лог, GUI или на диск.
    """
    if not text:
        return text
    result = _SECRET_RE.sub("***", text)
    if extra_secrets:
        for secret in extra_secrets:
            if secret and len(secret) >= 8 and secret in result:
                result = result.replace(secret, "***")
    return result


def default_env_path() -> Path:
    """Путь к `.env` в корне сборки (или рядом с модулем при автономном запуске)."""
    here = Path(__file__).resolve().parent
    parent = here.parent
    if here.name.lower() == "app" and (
        (parent / ".env").is_file()
        or (parent / "Start.cmd").is_file()
        or (parent / "pyproject.toml").is_file()
    ):
        return parent / ".env"
    return here / ".env"


def _user_env_value(name: str) -> str:
    """Значение переменной окружения уровня пользователя из реестра Windows.

    Нужно потому, что переменная, заданная через «Свойства системы → переменные
    окружения», попадает в новые процессы только после перезапуска оболочки
    (Explorer). Читая реестр напрямую, приложение видит ключ сразу после
    того, как пользователь его задал, — без перезагрузки.
    """
    if os.name != "nt":
        return ""
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as key:
            value, _ = winreg.QueryValueEx(key, name)
        return str(value).strip()
    except (OSError, ImportError):
        return ""


def environment_value(name: str) -> str:
    """Значение переменной окружения: сначала текущий процесс, затем реестр."""
    value = os.environ.get(name, "").strip()
    if value:
        return value
    return _user_env_value(name)


def read_dotenv(path: Optional[Union[Path, str]] = None) -> dict[str, str]:
    """Читает `.env` в словарь, НЕ трогая `os.environ`."""
    env_path = Path(path) if path is not None else default_env_path()
    values: dict[str, str] = {}
    try:
        if not env_path.is_file():
            return values
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            name, value = line.split("=", 1)
            name = name.strip()
            value = value.strip().strip('"').strip("'")
            if name and value:
                values.setdefault(name, value)
    except (OSError, UnicodeDecodeError):
        pass
    return values


def get_secret(
    name: str,
    explicit: Optional[str] = None,
    *,
    env_path: Optional[Union[Path, str]] = None,
    prefer_dotenv: bool = False,
    validator: Optional[Callable[[str], bool]] = None,
) -> str:
    """Возвращает секрет по имени.

    Приоритет: **явное значение → переменная окружения → `.env`**.

    Переменная окружения — основной источник: она одна на весь компьютер
    (задаётся в настройках Windows), и приложение не таскает ключи в своей
    папке. `.env` — запасной вариант для переносимой сборки.

    `prefer_dotenv=True` — обратный порядок (`.env` важнее окружения).
    `validator` — значение берётся только если проходит проверку; если
    переменная окружения не проходит, проверяется `.env`.
    """
    if explicit and explicit.strip():
        return explicit.strip()
    dot = read_dotenv(env_path).get(name, "").strip()
    env = environment_value(name)
    candidates = (dot, env) if prefer_dotenv else (env, dot)
    for value in candidates:
        if not value:
            continue
        if validator is None or validator(value):
            return value
    for value in candidates:
        if value:
            return value
    return ""


def secret_source(
    name: str,
    explicit: Optional[str] = None,
    *,
    env_path: Optional[Union[Path, str]] = None,
    prefer_dotenv: bool = False,
    validator: Optional[Callable[[str], bool]] = None,
) -> tuple[str, str]:
    """Как `get_secret`, но с указанием источника.

    Возвращает пару (источник, значение), где источник — один из:
    ``"явно"`` / ``"env"`` / ``".env"`` / ``""`` (ключ не найден).
    Источник показывается в интерфейсе, чтобы источник ключа был виден всегда.
    """
    if explicit and explicit.strip():
        return "явно", explicit.strip()
    dot = read_dotenv(env_path).get(name, "").strip()
    env = environment_value(name)
    candidates = ((".env", dot), ("env", env)) if prefer_dotenv else (("env", env), (".env", dot))
    for label, value in candidates:
        if not value:
            continue
        if validator is None or validator(value):
            return label, value
    for label, value in candidates:
        if value:
            return label, value
    return "", ""


# C2: имена переменных, которые нельзя отдавать дочерним процессам.
# Раньше фильтр ловил только `*_API_KEY`, а `GH_TOKEN`, `AUTH_TOKEN`,
# `ANTHROPIC_AUTH_TOKEN`, `*_SECRET`, `*_PASSWORD` уходили в ffmpeg/Demagog-RS/аннотатор.
# Последний сегмент имени (`..._TOKEN`, `..._KEY`): сравниваем по нему, а не по
# подстроке — иначе `MAX_COMPLETION_TOKENS` и `TOKENIZERS_PARALLELISM` попали бы
# под фильтр, хотя это обычные настройки, а не секреты.
_SECRET_ENV_LAST_SEGMENT = frozenset(
    {"KEY", "TOKEN", "SECRET", "PASSWORD", "PASSWD", "PWD", "CREDENTIALS", "CREDS", "AUTH"}
)
_SECRET_ENV_SUFFIXES = ("APIKEY", "PASSWD")
_SECRET_ENV_EXACT = frozenset({"AUTH", "BEARER", "OPENAI_KEY", "HF_TOKEN", "GH_TOKEN"})


def is_secret_env_name(name: str) -> bool:
    """True, если переменную окружения нельзя передавать дочернему процессу."""
    upper = (name or "").upper()
    if not upper:
        return False
    if upper in _SECRET_ENV_EXACT:
        return True
    if upper.endswith(_SECRET_ENV_SUFFIXES):
        return True
    return upper.split("_")[-1] in _SECRET_ENV_LAST_SEGMENT


def subprocess_env(extra: Optional[dict] = None) -> dict:
    """Окружение для дочерних процессов: без API-ключей и прочих секретов (F-03, C2).

    Системные переменные (PATH, TEMP, SystemRoot, USERPROFILE, …) сохраняются —
    без них на Windows не запустится ни ffmpeg, ни любой другой бинарник.

    `extra` — именованные секреты, которые конкретному процессу всё-таки нужны
    (например, аннотатору — OPENROUTER_API_KEY). Передавайте их явно, а не
    наследованием всего окружения.
    """
    env = {k: v for k, v in os.environ.items() if not is_secret_env_name(k)}
    if extra:
        env.update({k: v for k, v in extra.items() if v})
    return env
