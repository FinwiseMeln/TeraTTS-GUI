"""Прямой клиент Fish Audio API (нативный, без OpenRouter).

API: POST https://api.fish.audio/v1/tts
- Модель передаётся ЗАГОЛОВКОМ model: s2.1-pro-free | s2.1-pro | s2-pro | drama-3 (s1 устарела)
- Авторизация: Authorization: Bearer <FISH_API_KEY>
- Голос: поле reference_id (тот же hex-ID, что и голоса fish.audio/m/<id> в GUI)
- Форматы: wav | pcm | mp3 | opus; mp3_bitrate 64/128/192
"""
from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from pathlib import Path
from typing import Optional

import httpx

from secrets_utils import get_secret, sanitize_secrets as _sanitize_secrets

try:
    from text_normalizer import prepare_cloud_chunk as _prepare_cloud_chunk
except ImportError:  # pragma: no cover
    def _prepare_cloud_chunk(text: str) -> str:
        return text

FISH_TTS_URL = "https://api.fish.audio/v1/tts"
FISH_MODEL_URL = "https://api.fish.audio/model"
FISH_WALLET_URL = "https://api.fish.audio/wallet/{user_id}/api-credit"

# F-02: жёсткий лимит размера аудио-ответа (DoS через гигантский ответ).
MAX_AUDIO_BYTES = 64 * 1024 * 1024
MAX_ERROR_BODY_BYTES = 64 * 1024


class _RetryableResponseError(RuntimeError):
    """Ответ 200, но содержимое мусорное/слишком большое — имеет смысл повторить."""


def _sleep_interruptible(seconds: float, stop_event: Optional[threading.Event]) -> None:
    if stop_event is not None:
        if stop_event.wait(timeout=max(0.0, seconds)):
            raise RuntimeError("Остановлено пользователем")
    else:
        time.sleep(max(0.0, seconds))


def _looks_like_audio(data: bytes, fmt: str) -> bool:
    """F-05: проверка сигнатуры — JSON/HTML-ошибка шлюза со статусом 200
    не должна записываться на диск как аудио."""
    if fmt == "wav":
        return len(data) > 12 and data[:4] == b"RIFF" and data[8:12] == b"WAVE"
    if fmt == "mp3":
        return data[:3] == b"ID3" or (len(data) > 1 and data[0] == 0xFF and (data[1] & 0xE0) == 0xE0)
    if fmt == "opus":
        return data[:4] == b"OggS"
    return True


def _read_capped(resp: "httpx.Response", limit: int) -> bytes:
    """Читает тело ответа не более limit байт (защита памяти на не-200 ответах)."""
    buf = bytearray()
    for piece in resp.iter_bytes(65536):
        buf.extend(piece)
        if len(buf) > limit:
            del buf[limit:]
            break
    return bytes(buf)


MODEL_DEFAULT = "s2.1-pro-free"
FISH_MODELS: list[str] = [
    "s2.1-pro-free",
    "s2.1-pro",
    "s2-pro",
    "drama-3",
]


from contextlib import contextmanager


class ConcurrencyLimiter:
    """Семафор на N одновременных запросов (лимиты Fish считаются так, не по RPM)."""

    def __init__(self, concurrency: int = 5):
        self._sem = threading.BoundedSemaphore(concurrency)

    def __enter__(self):
        self._sem.acquire()
        return self

    def __exit__(self, *exc):
        self._sem.release()
        return False

    @contextmanager
    def slot(self, stop_event=None):
        while True:
            if stop_event is not None and stop_event.is_set():
                raise RuntimeError("Остановлено пользователем")
            if self._sem.acquire(timeout=0.25):
                break
        try:
            yield
        finally:
            self._sem.release()


_global_concurrency = ConcurrencyLimiter(5)


def get_fish_api_key(explicit: Optional[str] = None) -> str:
    """Приоритет: явный → env → .env. См. secrets_utils.get_secret."""
    return get_secret("FISH_API_KEY", explicit)


def _normalize_reference_id(voice: str) -> Optional[str]:
    """Из строки вида 'Имя (hex32)' извлекает ID голоса Fish; default → None."""
    if not voice:
        return None
    v = voice.strip()
    if "default" in v.lower() or "custom" in v.lower() or not v:
        return None
    m = re.search(r"([0-9a-f]{8}-?[0-9a-f]{4}-?[0-9a-f]{4}-?[0-9a-f]{4}-?[0-9a-f]{12}|[0-9a-f]{32})", v, re.I)
    if m:
        return m.group(1).replace("-", "")
    if re.fullmatch(r"[0-9a-fA-F-]{32,36}", v):
        return v.replace("-", "")
    return v


def synthesize_chunk(
    text: str,
    api_key: Optional[str] = None,
    model: str = MODEL_DEFAULT,
    voice: str = "",
    response_format: str = "mp3",
    mp3_bitrate: int = 192,
    timeout: int = 180,
    max_retries: int = 4,
    stop_event: Optional[threading.Event] = None,
) -> bytes:
    """Синтез одного чанка напрямую через Fish Audio. Возвращает raw audio bytes."""
    if not text or not text.strip():
        raise ValueError("text пустой")
    cleaned_text = _prepare_cloud_chunk(text).strip() or text.strip()
    key = get_fish_api_key(api_key)
    if not key:
        raise ValueError("FISH_API_KEY не задан. Установите переменную окружения или строку FISH_API_KEY в .env")
    if model not in FISH_MODELS and model != "s1":
        raise ValueError(f"Неизвестная модель Fish: {model}. Доступны: {', '.join(FISH_MODELS)}")

    payload: dict = {"text": cleaned_text, "format": response_format}
    if response_format == "mp3":
        payload["mp3_bitrate"] = mp3_bitrate if mp3_bitrate in (64, 128, 192) else 192
    ref_id = _normalize_reference_id(voice)
    if ref_id:
        payload["reference_id"] = ref_id

    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
        "model": model,
    }

    last_err: Optional[Exception] = None
    for attempt in range(max_retries):
        if stop_event is not None and stop_event.is_set():
            raise RuntimeError("Остановлено пользователем")
        backoff = 0.0
        with _global_concurrency.slot(stop_event):
            if stop_event is not None and stop_event.is_set():
                raise RuntimeError("Остановлено пользователем")
            try:
                with httpx.Client(timeout=timeout) as client:
                    with client.stream("POST", FISH_TTS_URL, json=payload, headers=headers) as resp:
                        status = resp.status_code
                        if status == 200:
                            cl = resp.headers.get("content-length", "")
                            if cl.isdigit() and int(cl) > MAX_AUDIO_BYTES:
                                raise _RetryableResponseError(
                                    f"Ответ Fish TTS слишком большой: {cl} байт (лимит {MAX_AUDIO_BYTES})")
                            buf = bytearray()
                            for piece in resp.iter_bytes(65536):
                                if stop_event is not None and stop_event.is_set():
                                    raise RuntimeError("Остановлено пользователем")
                                buf.extend(piece)
                                if len(buf) > MAX_AUDIO_BYTES:
                                    raise _RetryableResponseError(
                                        f"Ответ Fish TTS превысил лимит {MAX_AUDIO_BYTES} байт — чтение прервано")
                            content = bytes(buf)
                            if not content:
                                raise RuntimeError("Пустой ответ от Fish TTS")
                            if not _looks_like_audio(content, response_format):
                                raise _RetryableResponseError(
                                    f"Ответ Fish TTS не похож на аудио ({response_format}), "
                                    f"Content-Type: {resp.headers.get('content-type', '?')}")
                            return content
                        err_text = _sanitize_secrets(
                            _read_capped(resp, MAX_ERROR_BODY_BYTES).decode("utf-8", errors="replace"),
                            extra_secrets=(key,),
                        )
                        if status in (429, 502, 503):
                            backoff = float(min(2 ** attempt * 3, 60))
                            last_err = RuntimeError(f"Fish TTS {status}: {err_text[:300]}")
                        else:
                            raise RuntimeError(f"Fish TTS {status}: {err_text[:800]}")
            except httpx.TimeoutException as e:
                last_err = e
            except httpx.TransportError as e:
                last_err = e
            except _RetryableResponseError as e:
                last_err = e

        if attempt + 1 < max_retries:
            _sleep_interruptible(backoff if backoff else (2 ** attempt * 1.5), stop_event)

    raise RuntimeError(f"Не удалось синтезировать через Fish Audio после {max_retries} попыток. Последняя ошибка: {last_err}")


OFFICIAL_AUTHOR_ID = "d8b0991f96b44e489422ca2ddf0bd31d"
OFFICIAL_VOICE_PREFIX = "[Fish Official] "


def _is_official_voice_item(item: dict) -> bool:
    author = item.get("author") or {}
    if not isinstance(author, dict):
        return False
    author_id = str(author.get("_id") or "").strip()
    nickname = str(author.get("nickname") or "").strip().lower()
    return author_id == OFFICIAL_AUTHOR_ID or nickname == "fish official"


def list_voices(
    api_key: Optional[str] = None,
    page_size: int = 100,
    page_number: int = 1,
    language: Optional[str] = None,
    sort_by: Optional[str] = None,
    author_id: Optional[str] = None,
    timeout: int = 30,
) -> list[dict]:
    """GET /model — голоса каталога Fish."""
    key = get_fish_api_key(api_key)
    if not key:
        raise ValueError("FISH_API_KEY не задан")
    params: dict = {"page_size": page_size, "page_number": page_number}
    if language:
        params["language"] = language
    if sort_by:
        params["sort_by"] = sort_by
    if author_id:
        params["author_id"] = author_id
    with httpx.Client(timeout=timeout) as c:
        r = c.get(FISH_MODEL_URL, params=params,
                  headers={"Authorization": f"Bearer {key}"})
        if r.status_code != 200:
            raise RuntimeError(f"List voices {r.status_code}: {_sanitize_secrets(r.text[:400])}")
        data = r.json()
        items = data.get("items", data if isinstance(data, list) else [])
        return items


def fetch_russian_voices(
    pages: int = 3,
    page_size: int = 100,
    api_key: Optional[str] = None,
    timeout: int = 30,
    include_official: bool = True,
) -> list[str]:
    """Русские голоса каталога Fish: сначала официальные Fish Official, затем топ по task_count."""
    seen: set[str] = set()
    out: list[str] = []

    def _append_items(items: list[dict], force_official: bool = False) -> None:
        for it in items:
            vid = it.get("_id")
            title = (it.get("title") or "без названия").strip()
            if not vid or vid in seen:
                continue
            seen.add(vid)
            prefix = OFFICIAL_VOICE_PREFIX if (force_official or _is_official_voice_item(it)) else ""
            out.append(f"{prefix}{title} ({vid})")

    if include_official:
        for official_page in range(1, 6):
            official_items = list_voices(
                api_key=api_key,
                page_size=100,
                page_number=official_page,
                language="ru",
                author_id=OFFICIAL_AUTHOR_ID,
                timeout=timeout,
            )
            if not official_items:
                break
            _append_items(official_items, force_official=True)
            if len(official_items) < 100:
                break

    for page in range(1, max(1, pages) + 1):
        items = list_voices(api_key=api_key, page_size=page_size, page_number=page,
                            language="ru", sort_by="task_count", timeout=timeout)
        if not items:
            break
        _append_items(items)
    return out


def check_key(api_key: Optional[str] = None, timeout: int = 30) -> dict:
    """Настоящая проверка ключа: мини-синтез на бесплатной s2.1-pro-free."""
    audio = synthesize_chunk(text="тест", api_key=api_key, model="s2.1-pro-free",
                             response_format="mp3", timeout=timeout, max_retries=1)
    return {"ok": True, "bytes": len(audio)}


def get_wallet(api_key: Optional[str] = None, user_id: str = "", timeout: int = 30) -> dict:
    """GET /wallet/{user_id}/api-credit — остаток кредитов."""
    if not user_id:
        raise ValueError("user_id обязателен для запроса кошелька")
    key = get_fish_api_key(api_key)
    if not key:
        raise ValueError("FISH_API_KEY не задан")
    with httpx.Client(timeout=timeout) as c:
        r = c.get(FISH_WALLET_URL.format(user_id=user_id),
                  headers={"Authorization": f"Bearer {key}"})
        if r.status_code != 200:
            raise RuntimeError(f"Wallet {r.status_code}: {_sanitize_secrets(r.text[:400])}")
        return r.json()


def _default_clones_cache_path() -> Path:
    here = Path(__file__).resolve().parent
    parent = here.parent
    if here.name.lower() == "app" and ((parent / "Start.cmd").is_file() or (parent / "pyproject.toml").is_file()):
        return parent / "fish_clones_cache.json"
    return here / "fish_clones_cache.json"


FISH_CLONES_CACHE_PATH = _default_clones_cache_path()


def _load_clones_cache(cache_path: Optional[Path] = None) -> dict:
    path = cache_path or FISH_CLONES_CACHE_PATH
    if path.is_file():
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, dict):
                    return data
        except Exception:
            pass
    return {}


def _save_clones_cache(cache: dict, cache_path: Optional[Path] = None) -> None:
    path = cache_path or FISH_CLONES_CACHE_PATH
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(cache, f, indent=2, ensure_ascii=False)
    except Exception:
        pass


def get_cached_clone_id(audio_path: str | Path, cache_path: Optional[Path] = None) -> Optional[str]:
    try:
        path = Path(audio_path).resolve()
        if path.is_file():
            data = path.read_bytes()
            h = hashlib.sha256(data).hexdigest()
            cache = _load_clones_cache(cache_path)
            item = cache.get(h)
            if isinstance(item, dict):
                return item.get("id")
    except Exception:
        pass
    return None


def clone_voice_from_file(
    audio_path: str | Path,
    api_key: Optional[str] = None,
    title: Optional[str] = None,
    cache_path: Optional[Path] = None,
    timeout: int = 120,
) -> str:
    """Создаёт модель голоса (train_mode: fast) через нативный Fish Audio POST /model."""
    path = Path(audio_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Файл образца голоса не найден: {path}")

    audio_bytes = path.read_bytes()
    if not audio_bytes:
        raise ValueError("Файл образца голоса пуст")
    if len(audio_bytes) > MAX_AUDIO_BYTES:
        raise ValueError(f"Файл образца слишком большой: {len(audio_bytes)} байт (макс. {MAX_AUDIO_BYTES})")

    file_hash = hashlib.sha256(audio_bytes).hexdigest()
    cache = _load_clones_cache(cache_path)
    if file_hash in cache and isinstance(cache[file_hash], dict) and cache[file_hash].get("id"):
        return cache[file_hash]["id"]

    key = get_fish_api_key(api_key)
    if not key:
        raise ValueError("FISH_API_KEY не задан. Установите переменную FISH_API_KEY в .env или в окружении.")

    if not title:
        title = f"Clone_{path.stem}_{file_hash[:8]}"

    ext = path.suffix.lower()
    mime = "audio/wav"
    if ext == ".mp3":
        mime = "audio/mpeg"
    elif ext in (".opus", ".ogg"):
        mime = "audio/ogg"
    elif ext == ".flac":
        mime = "audio/flac"

    files = [("voices", (path.name, audio_bytes, mime))]
    data = {
        "type": "tts",
        "title": title,
        "train_mode": "fast",
        "visibility": "private",
    }
    headers = {
        "Authorization": f"Bearer {key}",
    }

    with httpx.Client(timeout=timeout) as client:
        resp = client.post(FISH_MODEL_URL, data=data, files=files, headers=headers)
        if resp.status_code not in (200, 201):
            err_text = _sanitize_secrets(
                _read_capped(resp, MAX_ERROR_BODY_BYTES).decode("utf-8", errors="replace"),
                extra_secrets=(key,),
            )
            raise RuntimeError(f"Fish Voice Clone {resp.status_code}: {err_text[:800]}")

        resp_data = resp.json()
        model_id = resp_data.get("_id")
        if not model_id:
            safe_resp = _sanitize_secrets(str(resp_data)[:500], extra_secrets=(key,))
            raise RuntimeError(f"Fish API не вернул _id модели: {safe_resp}")

        cache[file_hash] = {
            "id": model_id,
            "title": title,
            "filename": path.name,
            "created_at": int(time.time()),
        }
        _save_clones_cache(cache, cache_path)
        return model_id
