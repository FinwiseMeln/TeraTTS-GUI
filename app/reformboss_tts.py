"""Клиент для ElevenLabs TTS через OpenAI-совместимый API (Reformboss).

API: POST https://api.reformboss.com/v1/audio/speech
"""
from __future__ import annotations

import os
import re
import threading
import time
from typing import Optional

import httpx

from secrets_utils import get_secret, sanitize_secrets as _sanitize_secrets

try:
    from text_normalizer import prepare_cloud_chunk as _prepare_cloud_chunk
except ImportError:  # pragma: no cover
    def _prepare_cloud_chunk(text: str) -> str:
        return text

REFORMBOSS_BASE_URL = os.environ.get("REFORMBOSS_BASE_URL", "https://api.reformboss.com/v1").rstrip("/")
REFORMBOSS_SPEECH_URL = f"{REFORMBOSS_BASE_URL}/audio/speech"
REFORMBOSS_MODELS_URL = f"{REFORMBOSS_BASE_URL}/models"

MODEL_DEFAULT = "eleven-tts"
REFORMBOSS_MODELS: list[str] = [
    "eleven-tts",
]

REFORMBOSS_VOICES_RU: list[str] = [
    "Brian (Брайан — глубокий бархатный мужской бас-баритон)",
    "George (Джордж — солидный мужской голос, повествователь)",
    "Antoni (Антони — выразительный мужской диктор)",
    "Daniel (Дэниел — авторитетный мужской диктор)",
    "Liam (Лиам — выразительный мужской рассказчик)",
    "Charlie (Чарли — естественный мужской голос)",
    "Will (Уилл — спокойный мужской)",
    "Callum (Каллум — характерный мужской)",
    "Rachel (Рэйчел — женский, спокойный рассказчик)",
    "Sarah (Сара — женский, эмоциональный)",
    "Emily (Эмили — женский, мягкий и теплый)",
    "Alice (Алиса — женский, уверенный)",
    "Charlotte (Шарлотта — женский, элегантный)",
    "Lily (Лили — женский, живой)",
    "Вставить свой голос / ID... (custom)",
]
REFORMBOSS_DEFAULT_VOICE = "Brian"

MAX_AUDIO_BYTES = 64 * 1024 * 1024
MAX_ERROR_BODY_BYTES = 64 * 1024


class _RetryableResponseError(RuntimeError):
    """Ответ 200, но содержимое не является корректным аудио — повторить."""


def _sleep_interruptible(seconds: float, stop_event: Optional[threading.Event]) -> None:
    if stop_event is not None:
        if stop_event.wait(timeout=max(0.0, seconds)):
            raise RuntimeError("Остановлено пользователем")
    else:
        time.sleep(max(0.0, seconds))


def _looks_like_audio(data: bytes, fmt: str = "mp3") -> bool:
    if not data:
        return False
    if fmt == "mp3":
        return data[:3] == b"ID3" or (len(data) > 1 and data[0] == 0xFF and (data[1] & 0xE0) == 0xE0)
    if fmt == "wav":
        return len(data) > 12 and data[:4] == b"RIFF" and data[8:12] == b"WAVE"
    return True


def _read_capped(resp: httpx.Response, limit: int) -> bytes:
    buf = bytearray()
    for piece in resp.iter_bytes(65536):
        buf.extend(piece)
        if len(buf) > limit:
            del buf[limit:]
            break
    return bytes(buf)


def extract_voice_id(display: str) -> str:
    if not display:
        return REFORMBOSS_DEFAULT_VOICE
    v = display.strip()
    if "(custom)" in v.lower() or "вставить свой" in v.lower():
        return ""
    m = re.match(r"^([a-zA-Z0-9_\-]+)\s*\(", v)
    if m:
        return m.group(1)
    return v


class ConcurrencyLimiter:
    """Семафор на N одновременных запросов."""

    def __init__(self, max_concurrent: int = 5):
        self._sem = threading.BoundedSemaphore(max_concurrent)

    def acquire(self, stop_event=None) -> None:
        while True:
            if stop_event is not None and stop_event.is_set():
                raise RuntimeError("Остановлено пользователем")
            if self._sem.acquire(timeout=0.25):
                return

    def release(self) -> None:
        self._sem.release()


_global_limiter = ConcurrencyLimiter(max_concurrent=5)


def get_api_key(explicit: Optional[str] = None) -> str:
    return get_secret("REFORMBOSS_API_KEY", explicit)


def check_key(
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    timeout: int = 15,
) -> dict:
    key = get_api_key(api_key)
    if not key:
        raise ValueError("REFORMBOSS_API_KEY не задан (env / .env / поле GUI)")
    url = f"{(base_url or REFORMBOSS_BASE_URL).rstrip('/')}/models"
    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
    }
    with httpx.Client(timeout=timeout) as client:
        resp = client.get(url, headers=headers)
        if resp.status_code != 200:
            err_body = _sanitize_secrets(resp.text[:500], extra_secrets=(key,))
            raise RuntimeError(f"Проверка ключа {resp.status_code}: {err_body}")
        try:
            data = resp.json()
        except Exception as json_err:
            raise RuntimeError(f"Некорректный JSON от /models: {json_err}") from json_err

        items = data.get("data", [])
        models: list[str] = []
        if isinstance(items, list):
            for item in items:
                if isinstance(item, dict) and "id" in item:
                    models.append(str(item["id"]))

        has_eleven = "eleven-tts" in models or any("eleven" in m.lower() for m in models)
        return {
            "status": "ok",
            "models_count": len(models),
            "has_eleven_tts": has_eleven,
            "models": models[:10],
        }


def synthesize_chunk(
    text: str,
    api_key: Optional[str] = None,
    model: str = MODEL_DEFAULT,
    voice: str = REFORMBOSS_DEFAULT_VOICE,
    response_format: str = "mp3",
    base_url: Optional[str] = None,
    timeout: int = 120,
    max_retries: int = 4,
    stop_event: Optional[threading.Event] = None,
    **_kwargs,
) -> bytes:
    """Синтезирует один чанк через Reformboss / ElevenLabs TTS."""
    if not text or not text.strip():
        raise ValueError("text пустой")
    cleaned_text = _prepare_cloud_chunk(text).strip() or text.strip()

    key = get_api_key(api_key)
    if not key:
        raise ValueError("REFORMBOSS_API_KEY не задан. Установите переменную окружения или значение в .env / поле GUI.")

    endpoint = f"{(base_url or REFORMBOSS_BASE_URL).rstrip('/')}/audio/speech"
    clean_voice = extract_voice_id(voice) or REFORMBOSS_DEFAULT_VOICE
    payload = {
        "model": model or MODEL_DEFAULT,
        "input": cleaned_text,
        "voice": clean_voice,
        "response_format": response_format,
    }
    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
    }

    last_err: Optional[Exception] = None
    for attempt in range(max_retries):
        if stop_event is not None and stop_event.is_set():
            raise RuntimeError("Остановлено пользователем")
        wait_sec = 0.0
        _global_limiter.acquire(stop_event)
        try:
            if stop_event is not None and stop_event.is_set():
                raise RuntimeError("Остановлено пользователем")
            with httpx.Client(timeout=timeout) as client:
                with client.stream("POST", endpoint, json=payload, headers=headers) as resp:
                    status = resp.status_code
                    if status == 200:
                        cl = resp.headers.get("content-length", "")
                        if cl.isdigit() and int(cl) > MAX_AUDIO_BYTES:
                            raise _RetryableResponseError(
                                f"Ответ TTS слишком большой: {cl} байт (лимит {MAX_AUDIO_BYTES})"
                            )
                        buf = bytearray()
                        for piece in resp.iter_bytes(65536):
                            if stop_event is not None and stop_event.is_set():
                                raise RuntimeError("Остановлено пользователем")
                            buf.extend(piece)
                            if len(buf) > MAX_AUDIO_BYTES:
                                raise _RetryableResponseError(
                                    f"Ответ TTS превысил лимит {MAX_AUDIO_BYTES} байт во время потока"
                                )
                        audio_data = bytes(buf)
                        if not _looks_like_audio(audio_data, response_format):
                            preview = _sanitize_secrets(audio_data[:200].decode("latin-1", errors="replace"), extra_secrets=(key,))
                            raise _RetryableResponseError(
                                f"Ответ со статусом 200 не похож на {response_format}: '{preview}'"
                            )
                        return audio_data

                    err_bytes = _read_capped(resp, MAX_ERROR_BODY_BYTES)
                    err_msg = _sanitize_secrets(err_bytes.decode("utf-8", errors="replace"), extra_secrets=(key,))
                    if status == 429:
                        wait_sec = min(2.0 * (2 ** attempt), 30.0)
                        last_err = RuntimeError(f"Rate limit 429: {err_msg}")
                    elif status in (500, 502, 503, 504):
                        wait_sec = 1.0 * (2 ** attempt)
                        last_err = RuntimeError(f"Server error {status}: {err_msg}")
                    else:
                        raise RuntimeError(f"HTTP {status}: {err_msg}")
        except (httpx.RequestError, _RetryableResponseError) as e:
            last_err = e
            wait_sec = 1.0 * (2 ** attempt)
        finally:
            _global_limiter.release()

        # Пауза выполняется ВНЕ семафора, чтобы не блокировать параллельные потоки
        if attempt + 1 < max_retries and wait_sec > 0:
            _sleep_interruptible(wait_sec, stop_event)

    raise RuntimeError(f"Не удалось синтезировать чанк после {max_retries} попыток: {last_err}")
