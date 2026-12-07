"""OpenRouter TTS клиент: Fish Audio (mp3) и HeyGen Voice (pcm → wav).

API: POST https://openrouter.ai/api/v1/audio/speech  (OpenAI-совместимый)
"""
from __future__ import annotations

import base64
import io
import os
import re
import threading
import time
import wave
from typing import Optional

import httpx

from secrets_utils import get_secret, sanitize_secrets as _sanitize_secrets

try:
    from text_normalizer import prepare_cloud_chunk as _prepare_cloud_chunk
except ImportError:  # pragma: no cover
    def _prepare_cloud_chunk(text: str) -> str:
        return text

OPENROUTER_URL = "https://openrouter.ai/api/v1/audio/speech"
OPENROUTER_KEY_URL = "https://openrouter.ai/api/v1/key"
MODEL_DEFAULT = "fish-audio/s2.1-pro-free:free"

HEYGEN_VOICES: list[str] = [
    "nadine", "tabitha", "bram", "gareth", "noelle",
    "meredith", "sabrina", "lucian", "weston", "vincent",
]
HEYGEN_DEFAULT_VOICE = "nadine"
HEYGEN_MAX_CHARS = 5000
HEYGEN_SAMPLE_RATE = 44100
MAX_REF_AUDIO_BYTES = 15 * 1024 * 1024


def _sleep_interruptible(seconds: float, stop_event: Optional[threading.Event]) -> None:
    if stop_event is not None:
        if stop_event.wait(timeout=max(0.0, seconds)):
            raise RuntimeError("Остановлено пользователем")
    else:
        time.sleep(max(0.0, seconds))


def is_heygen_model(model: str) -> bool:
    """True для моделей HeyGen — у них другой формат ответа и набор голосов."""
    return (model or "").strip().lower().startswith("heygen/")


def normalize_heygen_voice(voice: str) -> str:
    """'Надин (nadine, ж)' → 'nadine'. Пустая строка, если голос не из списка модели."""
    if not voice:
        return ""
    v = voice.strip()
    m = re.search(r"\(\s*([a-z][a-z0-9_\-]*)", v, re.I)
    candidate = (m.group(1) if m else v).lower()
    return candidate if candidate in HEYGEN_VOICES else ""


def wire_format(model: str, response_format: str = "mp3") -> str:
    """Формат, который реально понимает провайдер ('pcm' для HeyGen)."""
    return "pcm" if is_heygen_model(model) else response_format


def _pcm_params(content_type: str) -> tuple[int, int]:
    """'audio/pcm;rate=44100;channels=1' → (44100, 1)."""
    rate, channels = HEYGEN_SAMPLE_RATE, 1
    ct = (content_type or "").lower()
    m = re.search(r"rate=(\d+)", ct)
    if m:
        try:
            rate = int(m.group(1))
        except ValueError:
            pass
    m = re.search(r"channels=(\d+)", ct)
    if m:
        try:
            channels = int(m.group(1))
        except ValueError:
            pass
    return rate, channels


def _pcm_to_wav(pcm: bytes, rate: int = HEYGEN_SAMPLE_RATE, channels: int = 1,
                sample_width: int = 2) -> bytes:
    """Оборачивает сырые PCM-сэмплы в WAV-контейнер (ffmpeg на этом шаге не нужен)."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(sample_width)
        w.setframerate(rate)
        w.writeframes(pcm)
    return buf.getvalue()


def _audio_data_uri(raw: bytes) -> str:
    """data-URI для входного образца: mp3/wav определяем по сигнатуре."""
    if raw[:4] == b"RIFF":
        subtype = "wav"
    elif raw[:3] == b"ID3" or (len(raw) > 1 and raw[0] == 0xFF and (raw[1] & 0xE0) == 0xE0):
        subtype = "mpeg"
    elif raw[:4] == b"OggS":
        subtype = "ogg"
    else:
        subtype = "wav"
    return f"data:audio/{subtype};base64,{base64.b64encode(raw).decode('ascii')}"


MAX_AUDIO_BYTES = 64 * 1024 * 1024
MAX_ERROR_BODY_BYTES = 64 * 1024


class _RetryableResponseError(RuntimeError):
    """Ответ 200, но содержимое мусорное/слишком большое — имеет смысл повторить."""


def _looks_like_audio(data: bytes, fmt: str) -> bool:
    if fmt == "wav":
        return len(data) > 12 and data[:4] == b"RIFF" and data[8:12] == b"WAVE"
    if fmt == "mp3":
        return data[:3] == b"ID3" or (len(data) > 1 and data[0] == 0xFF and (data[1] & 0xE0) == 0xE0)
    if fmt == "opus":
        return data[:4] == b"OggS"
    return True


def _pcm_response_to_wav(pcm: bytes, content_type: str) -> bytes:
    if len(pcm) < 4 or len(pcm) % 2 != 0 or pcm[:1] in (b"{", b"["):
        raise _RetryableResponseError(
            f"Ответ TTS не похож на PCM ({len(pcm)} байт), Content-Type: {content_type or '?'}")
    rate, channels = _pcm_params(content_type)
    return _pcm_to_wav(pcm, rate, channels)


def _read_capped(resp: "httpx.Response", limit: int) -> bytes:
    buf = bytearray()
    for piece in resp.iter_bytes(65536):
        buf.extend(piece)
        if len(buf) > limit:
            del buf[limit:]
            break
    return bytes(buf)


VOICE_PRESETS: list[str] = [
    "default (Fish авто)",
    "Рената Литвинова (eec2d01e5c85475aa56079b965278532)",
    "Сергей Бурунов (4fc46239da68494c9caf50466b28e320)",
    "Сергей Бурунов alt (70836ee7e4cd4ec4a4d1f3ffc9c98122)",
    "Кирилл Калинин (e28a451d352e452387388995c97897b8)",
    "Властный Рассказчик (741816205d4b4738b15d75f6adeda7d2)",
    "Спокойный наставник (1f51ec48cc0a4f84925b528b0cb3702f)",
    "Мужской Рассказчик (15744b178a9944f6b5a4f7a9f3556309)",
    "Russian Female (8690e141497b46f2a82f5686e9701b97)",
    "Спокойный женский (f14e1f9fb32d4dbd8cd5b40a0fef86a5)",
    "Мон (41d6b093e3014fb097a0b3eb1749247c)",
    "голос путина (f28d669a0eff409bbf07c4d3f12aabb3)",
    "custom...",
]


class RateLimiter:
    """Ограничитель 20 RPM, потокобезопасный с поддержкой мгновенного прерывания stop_event."""

    def __init__(self, rpm: int = 20):
        self.rpm = rpm
        self._cond = threading.Condition()
        self._timestamps: list[float] = []

    def acquire(self, stop_event: Optional[threading.Event] = None):
        with self._cond:
            while True:
                if stop_event is not None and stop_event.is_set():
                    raise RuntimeError("Остановлено пользователем")
                now = time.time()
                self._timestamps = [t for t in self._timestamps if now - t < 60]
                if len(self._timestamps) < self.rpm:
                    self._timestamps.append(time.time())
                    return
                sleep_for = 60 - (now - self._timestamps[0]) + 0.15
                # Дробим ожидание по 0.25 с, если передан stop_event, чтобы остановка была мгновенной
                wait_slice = min(0.25, max(0.01, sleep_for)) if stop_event is not None else max(0.01, sleep_for)
                self._cond.wait(timeout=wait_slice)

    def reset(self):
        with self._cond:
            self._timestamps.clear()
            self._cond.notify_all()


_global_limiter = RateLimiter(rpm=20)


def get_api_key(explicit: Optional[str] = None) -> str:
    return get_secret(
        "OPENROUTER_API_KEY",
        explicit,
        validator=lambda value: value.startswith("sk-or-v1-"),
    )


def check_key(api_key: Optional[str] = None, timeout: int = 10) -> dict:
    key = get_api_key(api_key)
    if not key:
        raise ValueError("OPENROUTER_API_KEY не задан (env / .env / поле GUI)")
    headers = {"Authorization": f"Bearer {key}"}
    with httpx.Client(timeout=timeout) as c:
        r = c.get(OPENROUTER_KEY_URL, headers=headers)
        if r.status_code != 200:
            raise RuntimeError(f"Key check {r.status_code}: {_sanitize_secrets(r.text[:500], extra_secrets=(key,))}")
        return r.json()


def format_limit_display(info: dict) -> str:
    try:
        data = info.get("data", info)
        limit = data.get("limit")
        remaining = data.get("limit_remaining")
        if limit is None:
            key_str = f"ключ ∞ (осталось {remaining})"
        else:
            key_str = f"ключ {remaining}/{limit}"
        free_req = data.get("free_model_daily_requests") or {}
        if isinstance(free_req, dict) and free_req.get("limit"):
            free_str = f"free-запросы {free_req.get('remaining', '?')}/{free_req['limit']}/день"
        else:
            is_free = data.get("is_free_tier")
            free_str = "free 50/день" if is_free else "pro 1000/день"
        return f"{key_str} | {free_str} | 20 RPM"
    except Exception:
        return "лимиты ?"


def free_requests_left(info: dict) -> Optional[int]:
    try:
        data = info.get("data", info)
        free_req = data.get("free_model_daily_requests") or {}
        if isinstance(free_req, dict) and free_req.get("limit") is not None:
            return int(free_req.get("remaining", 0))
    except (TypeError, ValueError, AttributeError):
        pass
    return None


def _normalize_voice(voice: str) -> Optional[str]:
    if not voice:
        return None
    v = voice.strip()
    if "default" in v.lower() or "custom" in v.lower() or v == "":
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
    voice: str = "alloy",
    response_format: str = "mp3",
    timeout: int = 120,
    max_retries: int = 4,
    ref_audio: Optional[bytes] = None,
    ref_transcript: Optional[str] = None,
    stop_event: Optional[threading.Event] = None,
) -> bytes:
    """Синтез одного чанка через OpenRouter. Возвращает raw audio bytes."""
    if not text or not text.strip():
        raise ValueError("text пустой")
    heygen = is_heygen_model(model)
    send_format = wire_format(model, response_format)
    if heygen and len(text) > HEYGEN_MAX_CHARS:
        raise ValueError(
            f"HeyGen принимает не более {HEYGEN_MAX_CHARS} символов за запрос, "
            f"а передано {len(text)}")
    if ref_audio and len(ref_audio) > MAX_REF_AUDIO_BYTES:
        raise ValueError(
            f"Образец голоса слишком большой: {len(ref_audio)} байт "
            f"(предел {MAX_REF_AUDIO_BYTES})")
    cleaned_text = _prepare_cloud_chunk(text).strip() or text.strip()
    if heygen and len(cleaned_text) > HEYGEN_MAX_CHARS:
        raise ValueError(f"После подготовки текст HeyGen превышает лимит {HEYGEN_MAX_CHARS} символов; разделите текст на более короткие части")
    key = get_api_key(api_key)
    if not key:
        raise ValueError("OPENROUTER_API_KEY не задан. Установите env переменную или создайте .env")

    payload: dict = {
        "model": model,
        "input": cleaned_text,
        "response_format": send_format,
    }
    if heygen:
        if ref_audio:
            refs: list[dict] = [
                {"type": "input_audio", "input_audio": {"data": _audio_data_uri(ref_audio)}},
            ]
            transcript = (ref_transcript or "").strip()[:10000]
            if transcript:
                refs.append({"type": "text", "text": transcript})
            payload["input_references"] = refs
        else:
            payload["voice"] = normalize_heygen_voice(voice) or HEYGEN_DEFAULT_VOICE
    else:
        voice_norm = _normalize_voice(voice)
        if voice_norm:
            payload["voice"] = voice_norm

    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
        "HTTP-Referer": os.environ.get("OPENROUTER_REFERER", "https://github.com/FinwiseMeln/TeraTTS-GUI"),
        "X-Title": "TeraTTS-GUI Cloud",
    }

    last_err: Optional[Exception] = None
    for attempt in range(max_retries):
        _global_limiter.acquire(stop_event=stop_event)
        try:
            with httpx.Client(timeout=timeout) as client:
                with client.stream("POST", OPENROUTER_URL, json=payload, headers=headers) as resp:
                    status = resp.status_code
                    if status == 200:
                        cl = resp.headers.get("content-length", "")
                        if cl.isdigit() and int(cl) > MAX_AUDIO_BYTES:
                            raise _RetryableResponseError(
                                f"Ответ TTS слишком большой: {cl} байт (лимит {MAX_AUDIO_BYTES})")
                        buf = bytearray()
                        for piece in resp.iter_bytes(65536):
                            if stop_event is not None and stop_event.is_set():
                                raise RuntimeError("Остановлено пользователем")
                            buf.extend(piece)
                            if len(buf) > MAX_AUDIO_BYTES:
                                raise _RetryableResponseError(
                                    f"Ответ TTS превысил лимит {MAX_AUDIO_BYTES} байт — чтение прервано")
                        content = bytes(buf)
                        if not content:
                            raise RuntimeError("Пустой ответ от TTS")
                        if send_format == "pcm":
                            return _pcm_response_to_wav(
                                content, resp.headers.get("content-type", ""))
                        if not _looks_like_audio(content, send_format):
                            raise _RetryableResponseError(
                                f"Ответ TTS не похож на аудио ({send_format}), "
                                f"Content-Type: {resp.headers.get('content-type', '?')}")
                        return content
                    err_text = _sanitize_secrets(
                        _read_capped(resp, MAX_ERROR_BODY_BYTES).decode("utf-8", errors="replace"),
                        extra_secrets=(key,),
                    )
                    if status in (429, 502, 503, 529):
                        retry_after = resp.headers.get("Retry-After") or resp.headers.get("retry-after")
                        try:
                            wait = float(retry_after) if retry_after else (2 ** attempt * 2)
                        except Exception:
                            wait = 2 ** attempt * 2
                        wait = min(wait, 60)
                        last_err = RuntimeError(f"TTS {status}: {err_text[:300]}")
                        if attempt + 1 < max_retries:
                            _sleep_interruptible(wait, stop_event)
                        continue
                    raise RuntimeError(f"TTS {status}: {err_text[:800]}")
        except httpx.TimeoutException as e:
            last_err = e
            if attempt + 1 < max_retries:
                _sleep_interruptible(2 ** attempt * 1.5, stop_event)
            continue
        except httpx.TransportError as e:
            last_err = e
            if attempt + 1 < max_retries:
                _sleep_interruptible(2 ** attempt * 1.5, stop_event)
            continue
        except _RetryableResponseError as e:
            last_err = e
            if attempt + 1 < max_retries:
                _sleep_interruptible(2 ** attempt * 1.5, stop_event)
            continue

    raise RuntimeError(f"Не удалось синтезировать после {max_retries} попыток. Последняя ошибка: {last_err}")
