import os
import sys
import json
import hashlib
import subprocess
import re
import threading
import queue
import shutil
import time
import uuid
import tempfile
from collections import deque
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Optional

import numpy as np
from PySide6.QtCore import Qt, QTimer, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QInputDialog,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QRadioButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from book_converter import (
    SUPPORTED_BOOK_EXTENSIONS,
    apply_user_dictionary,
    read_book_text,
)
from secrets_utils import get_secret, subprocess_env, read_dotenv, sanitize_secrets, secret_source
import teratts_ui as ui


@dataclass(frozen=True)
class SynthSettings:
    """Снимок настроек GUI, снятый в UI-потоке (H1).

    Tkinter не потокобезопасен: обращение к ``Variable.get()`` из фонового
    потока — источник спорадических падений («Tk application destroyed»).
    Поэтому все значения читаются ОДИН раз в главном потоке и передаются
    воркеру обычным объектом; в фоновом потоке tkinter больше не трогаем.
    """

    processing_mode: str
    source_path: str
    output_dir: str
    temp_dir: str
    backend: str
    max_workers: int
    mp3_preset: str
    use_wav: bool
    openrouter_key: str
    openrouter_model: str
    fish_model: str
    reformboss_model: str
    openrouter_voice: str
    ref_audio: str
    cloud_chars: int
    custom_voice_id: str
    speaker: str
    lang: str
    speed: float
    guidance: float
    seed: int
    model_name: str
    ru_stress: bool
    auto_lang: bool
    footnote_mode: str = "ignore"
    user_dict_rules: tuple[str, ...] = ()
    device: str = "auto"
    loudnorm: bool = False
    demagog_preprocess: bool = False
    # C1: по умолчанию готовые файлы не перезаписываются (результат многочасового
    # синтеза не должен исчезать из-за совпадения имён). True — явный выбор оператора.
    overwrite_existing: bool = False


DEVICE_MODE_TO_LABEL = {
    "auto": "Авто (GPU / CPU)",
    "cuda": "GPU (CUDA)",
    "cpu": "CPU",
}
DEVICE_LABEL_TO_MODE = {v: k for k, v in DEVICE_MODE_TO_LABEL.items()}


FOOTNOTE_LABEL_TO_MODE = {
    "Игнорировать": "ignore",
    "В тексте": "inline",
    "Оставлять": "keep",
}
FOOTNOTE_MODE_TO_LABEL = {v: k for k, v in FOOTNOTE_LABEL_TO_MODE.items()}


def _is_headless_qt() -> bool:
    """True в offscreen/CI/pytest-среде, где модальный QMessageBox некому закрыть."""
    platform = (os.environ.get("QT_QPA_PLATFORM") or "").strip().lower()
    if platform in ("offscreen", "minimal", "minimalegl"):
        return True
    if (os.environ.get("CI") or "").strip().lower() in ("1", "true", "yes"):
        return True
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return True
    return False


def _show_fatal_error(title: str, message: str) -> None:
    """Показ критической ошибки до создания главного окна."""
    if _is_headless_qt():
        sys.stderr.write(f"{title}: {message}\n")
        return
    try:
        ui.ensure_qapp()
        QMessageBox.critical(None, title, message)
    except Exception:
        sys.stderr.write(f"{title}: {message}\n")


# Для отображения иконки на кнопке требуется библиотека Pillow.
try:
    from PIL import Image  # noqa: F401  — импорт-проверка наличия Pillow
except ImportError:
    _show_fatal_error("Ошибка импорта", "Библиотека Pillow не найдена.\nПожалуйста, установите ее:\npip install Pillow")
    sys.exit(1)

# --- Глобальная блокировка ONNX (InferenceSession не потокобезопасен) ---
_ONNX_LOCK = threading.Lock()

# --- Пути и настройка ---
SCRIPT_DIRECTORY = os.path.dirname(os.path.abspath(__file__))


def _detect_root_directory(script_dir: str) -> str:
    """Возвращает корень сборки (родитель `app/`), либо сам `script_dir`."""
    parent = os.path.dirname(script_dir)
    if os.path.basename(script_dir).lower() == "app" and any(
        os.path.exists(os.path.join(parent, marker))
        for marker in ("Start.cmd", "pyproject.toml", "models", "HELP.html")
    ):
        return parent
    return script_dir


ROOT_DIRECTORY = _detect_root_directory(SCRIPT_DIRECTORY)
SETTINGS_FILE = os.path.join(ROOT_DIRECTORY, "settings_teratts.json")
# кэш русских голосов каталога Fish (GET /model?language=ru), заполняется кнопкой в GUI
FISH_VOICES_CACHE = os.path.join(ROOT_DIRECTORY, "fish_voices_ru.json")


def _read_dotenv(path: str) -> dict:
    """Совместимость: чтение .env в словарь (реализация — в secrets_utils)."""
    return read_dotenv(path)


_DOTENV = _read_dotenv(os.path.join(ROOT_DIRECTORY, ".env"))


def _secret_value(name: str) -> str:
    """Секрет по имени: реальный env пользователя → `.env`.

    os.environ при этом НЕ загрязняется значениями из .env.
    """
    return get_secret(name)


def _subprocess_env(extra: dict | None = None) -> dict:
    """Окружение для дочерних процессов: без API-ключей и токенов (F-03, C2).

    `extra` — секреты, которые нужны конкретному процессу; передавайте их явно.
    """
    return subprocess_env(extra)


def _cloud_wire_format(provider: str, use_wav: bool, model: str = "") -> str:
    """Формат аудио, который запрашиваем у облачного провайдера (H3).

    OpenRouter (`/api/v1/audio/speech`) документирует только `mp3` и `pcm`:
    значение `wav` шлюз не понимает, а проверка сигнатуры RIFF затем отвергала бы
    реальный ответ — файл собирался бы «частично». Поэтому для OpenRouter всегда
    просим `mp3`, а WAV получаем перекодировкой на этапе сборки (ffmpeg уже есть
    в дистрибутиве). Прямой Fish Audio API принимает `wav` нативно — там оставляем
    как есть.

    Исключение — модели HeyGen: они отдают ТОЛЬКО `pcm` (на `mp3` шлюз отвечает
    400). Такой ответ оборачивается в WAV-контейнер в openrouter_tts, поэтому
    чанк на диске — `.wav`, и собирается он WAV-ветвью.

    Итоговый контейнер файла определяется флагом `use_wav` при сборке, поэтому
    «формат на проводе» и «формат результата» — разные вещи.
    """
    if provider == "openrouter":
        return "wav" if _is_heygen_model(model) else "mp3"
    return "wav" if use_wav else "mp3"


def _to_storable_path(p: str) -> str:
    """Абсолютный путь -> относительный (от корня сборки) для портативности настроек."""
    if not p:
        return p
    try:
        rel = os.path.relpath(p, ROOT_DIRECTORY)
        return "" if rel == "." else rel.replace("\\", "/")
    except ValueError:
        return p


def _from_storable_path(p: str) -> str:
    """Обратное преобразование относительного пути из настроек."""
    if not p or os.path.isabs(p):
        return p
    return os.path.normpath(os.path.join(ROOT_DIRECTORY, p))


def _validate_mci_path(path: str) -> str:
    """Проверяет путь перед передачей в WinMM MCI (исключает инъекцию кавычек/управляющих символов)."""
    abs_path = os.path.abspath(path)
    if any(ch in abs_path for ch in ('"', "\r", "\n", "\x00")):
        raise ValueError("Недопустимый символ в пути к аудиофайлу предпрослушивания")
    return abs_path


def find_release_dir():
    """Ищет директорию релиза TeraTTS (с models/, styles/, unicode_indexer.json)."""
    candidates = []
    env_path = os.environ.get("TERATTS_RELEASE")
    if env_path:
        candidates.append(env_path)
    candidates.extend([
        ROOT_DIRECTORY,
        os.path.join(ROOT_DIRECTORY, "teratts"),
        os.path.join(SCRIPT_DIRECTORY, "teratts"),
        os.path.join(SCRIPT_DIRECTORY, "..", "assets", "teratts"),
        os.path.join(SCRIPT_DIRECTORY, "..", "release"),
        SCRIPT_DIRECTORY,
    ])
    for candidate in candidates:
        candidate = os.path.abspath(candidate)
        if os.path.isfile(os.path.join(candidate, "models", "text_encoder.onnx")) and \
           os.path.isfile(os.path.join(candidate, "unicode_indexer.json")):
            return candidate
    # Возвращаем путь по умолчанию, чтобы сообщение об ошибке было понятным.
    return os.path.abspath(os.path.join(SCRIPT_DIRECTORY, "teratts"))


RELEASE_DIR = find_release_dir()
if RELEASE_DIR not in sys.path:
    # append а не insert(0) чтобы не затенять пакеты из venv
    sys.path.append(RELEASE_DIR)

# --- Импорт рантайма TeraTTS ---
try:
    from teratts import (
        load_model as teratts_load_model,
        generate_speech as teratts_generate_speech,
        write_wav as teratts_write_wav,
        is_cuda_available as teratts_is_cuda_available,
        SAMPLE_RATE,
    )
except ImportError as e:
    _show_fatal_error(
        "Ошибка импорта",
        f"Не удалось импортировать рантайм TeraTTS (teratts.py).\n"
        f"Пожалуйста, убедитесь, что директория релиза TeraTTS существует,\n"
        f"что в ней находятся teratts.py и teratts_ruaccent.py,\n"
        f"и что установлены зависимости (onnxruntime, numpy, transformers).\n\n"
        f"Ожидаемая директория релиза: {RELEASE_DIR}\n"
        f"(можно переопределить переменной окружения TERATTS_RELEASE)\n\n"
        f"Исключение: {e}"
    )
    sys.exit(1)

# --- Поддерживаемые языки (теги TeraTTS) ---
LANGUAGES = {
    "Russian": "ru",
    "English": "en",
}

_CYRILLIC_RE = re.compile(r"[а-яёА-ЯЁ]")
_LATIN_RE = re.compile(r"[a-zA-Z]")


def detect_chunk_language(text: str) -> str:
    """Эвристика языка чанка по соотношению кириллицы и латиницы."""
    cyr = len(_CYRILLIC_RE.findall(text))
    lat = len(_LATIN_RE.findall(text))
    return "ru" if cyr >= lat else "en"


def has_balanced_language_tags(text: str) -> bool:
    """True, если текст уже содержит сбалансированную разметку <ru>/<en> — оборачивать не нужно."""
    pairs = (("<ru>", "</ru>"), ("<en>", "</en>"))
    total = 0
    for opening, closing in pairs:
        if text.count(opening) != text.count(closing):
            return False
        total += text.count(opening)
    return total > 0

# --- OpenRouter Cloud ---
OPENROUTER_MODEL_DEFAULT = "fish-audio/s2.1-pro-free:free"
# Прямой Fish Audio API (api.fish.audio): модель передаётся заголовком model.
# s2.1-pro-free — бесплатная (та же модель, без SLA); остальные и drama-3 требуют API-кредит
# (отдельный кошелёк от кредитов веб-приложения, fish.audio/app/developers).
FISH_MODELS = ["s2.1-pro-free", "s2.1-pro", "s2-pro", "drama-3"]
FISH_MODEL_DEFAULT = "s2.1-pro-free"

# --- Reformboss (ElevenLabs) ---
try:
    from reformboss_tts import (
        REFORMBOSS_MODELS,
        REFORMBOSS_VOICES_RU,
        MODEL_DEFAULT as REFORMBOSS_MODEL_DEFAULT,
        REFORMBOSS_DEFAULT_VOICE,
        extract_voice_id as _extract_reformboss_voice,
    )
except ImportError:
    REFORMBOSS_DEFAULT_VOICE = "Brian"
    REFORMBOSS_MODELS = ["eleven-tts"]
    REFORMBOSS_VOICES_RU = [
        "Adam (Адам — мужской, глубокий дикторский)",
        "Rachel (Рэйчел — женский, спокойный рассказчик)",
        "George (Джордж — мужской, солидный повествователь)",
        "Antoni (Антони — мужской, выразительный)",
        "Daniel (Дэниел — мужской, глубокий диктор)",
        "Sarah (Сара — женский, эмоциональный)",
        "Emily (Эмили — женский, спокойный)",
        "Paul (Пол — мужской, репортажный)",
        "1 (Голос 1 — мужской)",
        "2 (Голос 2 — мужской)",
        "5 (Голос 5 — мужской)",
        "8 (Голос 8 — женский)",
        "10 (Голос 10 — мужской)",
        "alloy (Alloy — универсальный)",
        "echo (Echo — мягкий мужской)",
        "onyx (Onyx — глубокий бас)",
        "nova (Nova — тёплый женский)",
        "shimmer (Shimmer — звонкий женский)",
        "Вставить свой голос / ID... (custom)",
    ]
    REFORMBOSS_MODEL_DEFAULT = "eleven-tts"

    def _extract_reformboss_voice(v: str) -> str:
        return "1"


def is_cloud_backend(backend: str) -> bool:
    return backend in ("openrouter", "fish", "reformboss")
# Голоса — это Fish Audio reference_id из https://fish.audio/m/<id>
# Скриншот: голос "Дудь" и др. русские голоса — их ID берётся из URL страницы голоса.
# Ниже — реальные публичные русские голоса с fish.audio (проверены 20.08.2026)
# Формат отображения: "Имя (id)" — ID извлекается автоматически при отправке.
# Официальные русские голоса Fish Audio (author: Fish Official).
# Включаются сразу в базовый список и идут первыми после default, чтобы не терялись
# в длинном рейтинге сообщества по task_count.
FISH_OFFICIAL_VOICES_RU = [
    "[Fish Official] Артём Artyom (b871e425b6c0442baa5cf73f6c336bbe)",
    "[Fish Official] Полина Polina (bf75c2e80b0e441485eeec20330a75fa)",
    "[Fish Official] Кира Kira (911cdc7841634850ba72d88f5ed8c576)",
    "[Fish Official] Егор Egor (de9a2c99fcee4dfbbaec90327eab36d8)",
    "[Fish Official] Мария Maria (7adab54c80d34cba8c11463ab1502c9a)",
    "[Fish Official] Игорь Igor (55ece81d65564775ab448bab3b525599)",
    "[Fish Official] Екатерина Ekaterina (6d23d3209d6849e0b24ddae6f734afe9)",
    "[Fish Official] Максим Maksim (e2e94a830c6143f3a2ab60e1b0d16aec)",
    "[Fish Official] Алексей Aleksey (3e18ecf10d624b01a936dcc3308e8dfa)",
    "[Fish Official] Дмитрий Dmitri (2911dfe1c9d54419b24ed8c4a1489355)",
    "[Fish Official] Павел Pavel (4c8bbaafa0be4b6bb2cc81bfa84326ef)",
    "[Fish Official] Алина Alina (cde09f575c314ecaa801614c94a738af)",
    "[Fish Official] Татьяна Tatyana (a087b73663fa45a1a425634e133f7903)",
    "[Fish Official] Надежда Nadezhda (eaa6d52cef3348c9b186df4d9f828449)",
    "[Fish Official] Алёна Alyona (34d923cdf67f41b1b53b52c0d12a8786)",
    "[Fish Official] Василий Vasily (088a0cace47c463ca843112471450105)",
    "[Fish Official] Aarav (659f2173c5e346c198ea856f5f22eb15)",
]

OPENROUTER_VOICES_RU = [
    "default (Fish авто)",
    "Николай Волосянков (dabedb41398f4bb4b4e2c79c533c01dd)",
    "Рената Литвинова (eec2d01e5c85475aa56079b965278532)",
    "Сергей Бурунов (4fc46239da68494c9caf50466b28e320)",
    "Сергей Бурунов alt (70836ee7e4cd4ec4a4d1f3ffc9c98122)",
    "Кирилл Калинин (e28a451d352e452387388995c97897b8)",
    "Властный Рассказчик — муж. средний (741816205d4b4738b15d75f6adeda7d2)",
    "Спокойный наставник — муж. средний (1f51ec48cc0a4f84925b528b0cb3702f)",
    "Мужской Рассказчик Niki (15744b178a9944f6b5a4f7a9f3556309)",
    "Russian Female — жен. средний (8690e141497b46f2a82f5686e9701b97)",
    "Спокойный женский (f14e1f9fb32d4dbd8cd5b40a0fef86a5)",
    "Мон — жен. молодой (41d6b093e3014fb097a0b3eb1749247c)",
    "голос путина (f28d669a0eff409bbf07c4d3f12aabb3)",
    "Дудь (b4eafcd065004ab196396e0301682af6)",
    "молодой аналитик (868377a7b08f4c0d9acf8c9f059571aa)",
    "Вставить свой ID... (custom)",
]


def _extract_hex_voice_key(display: str) -> str:
    m = re.search(r"([0-9a-f]{32})", display or "", re.I)
    return m.group(1).lower() if m else (display or "").strip()


def _build_fish_voice_list(extra_voices: Optional[list[str]] = None) -> list[str]:
    """Собирает список голосов Fish: default → официальные Fish Official → избранные → каталог → custom."""
    default_item = OPENROUTER_VOICES_RU[0]
    custom_item = OPENROUTER_VOICES_RU[-1]
    curated = [v for v in OPENROUTER_VOICES_RU[1:-1]]

    official_candidates: list[str] = list(FISH_OFFICIAL_VOICES_RU)
    community_candidates: list[str] = []
    for item in extra_voices or []:
        if not item:
            continue
        low = item.lower()
        if "default" in low or "custom" in low:
            continue
        if item.startswith("[Fish Official]"):
            official_candidates.append(item)
        else:
            community_candidates.append(item)

    seen: set[str] = set()
    result: list[str] = [default_item]

    for group in (official_candidates, curated, community_candidates):
        for entry in group:
            key = _extract_hex_voice_key(entry)
            if not key or key in seen:
                continue
            seen.add(key)
            result.append(entry)

    result.append(custom_item)
    return result
CLOUD_MAX_CHARS_DEFAULT = 2500  # размер облачного чанка по требованию: ~2,5 тыс. символов

# --- Модели облачного бэкенда OpenRouter ---
# Значение в комбобоксе — слаг модели; он же попадает в ключ кэша докачки.
OPENROUTER_MODELS = [
    "fish-audio/s2.1-pro-free:free",
    "fish-audio/s3-pro:free",
    "heygen/heygen-voice-1-turbo:free",
    "heygen/heygen-voice-1-turbo",
    "heygen/heygen-voice-1",
]
OPENROUTER_MODEL_TITLES = {
    "fish-audio/s2.1-pro-free:free": "Fish S2.1 Pro Free — mp3, голоса Fish по reference_id",
    "fish-audio/s3-pro:free": "Fish S3 Pro (free) — mp3, голоса Fish по reference_id",
    "heygen/heygen-voice-1-turbo:free": "HeyGen Voice Turbo (free) — 10 голосов или свой образец, pcm 44.1 кГц",
    "heygen/heygen-voice-1-turbo": "HeyGen Voice Turbo — платно, $4 за 1 млн символов",
    "heygen/heygen-voice-1": "HeyGen Voice — платно, $15 за 1 млн символов",
}
# Штатные голоса HeyGen. Формат тот же, что у Fish: "Имя (слаг)" — слаг
# извлекается регуляркой, поэтому список можно подписывать по-русски.
# Слаги обязаны совпадать с openrouter_tts.HEYGEN_VOICES (проверяется тестом).
HEYGEN_VOICES_RU = [
    "Надин (nadine, ж)",
    "Табита (tabitha, ж)",
    "Ноэль (noelle, ж)",
    "Мередит (meredith, ж)",
    "Сабрина (sabrina, ж)",
    "Брэм (bram, м)",
    "Гарет (gareth, м)",
    "Люциан (lucian, м)",
    "Уэстон (weston, м)",
    "Винсент (vincent, м)",
]
# HeyGen принимает не более 5000 символов за запрос; верхняя граница ползунка
# для него поднимается, для остальных моделей остаётся прежней.
HEYGEN_CHUNK_SLIDER_MAX = 5000
CLOUD_CHUNK_SLIDER_MAX = 3000
# Предел размера образца голоса — совпадает с ограничением шлюза OpenRouter.
REF_AUDIO_MAX_BYTES = 15 * 1024 * 1024


def _is_heygen_model(model: str) -> bool:
    """True для моделей HeyGen: только pcm на проводе и свой набор голосов."""
    return (model or "").strip().lower().startswith("heygen/")


def _extract_heygen_voice(display: str) -> str:
    """'Надин (nadine, ж)' → 'nadine'. Пустая строка = голос по умолчанию."""
    if not display:
        return ""
    m = re.search(r"\(\s*([a-z][a-z0-9_\-]*)", display.strip(), re.I)
    return (m.group(1) if m else display.strip()).lower()

def _extract_fish_voice_id(display: str) -> str | None:
    """Из строки вида 'Имя (hex32)' извлекает hex ID, иначе None=default."""
    import re
    if not display or "default" in display.lower():
        return None
    if "custom" in display.lower():
        return None
    m = re.search(r"([0-9a-f]{8}-?[0-9a-f]{4}-?[0-9a-f]{4}-?[0-9a-f]{4}-?[0-9a-f]{12}|[0-9a-f]{32})", display, re.I)
    if m:
        return m.group(1).replace("-", "")
    # если пользователь ввёл чистый ID вручную
    v = display.strip()
    if re.fullmatch(r"[0-9a-fA-F]{32,36}", v.replace("-", "")):
        return v.replace("-", "")
    return v  # fallback — отдать как есть (OpenRouter пропустит как voice)

# --- Настройки нарезки текста на чанки ---
# Лимит длины чанка выбран так, чтобы сгенерированное аудио не превышало
# ~24 секунд. Оценка: ~12 символов русского текста в секунду речи,
# кириллица в UTF-8 занимает 2 байта на символ.
MAX_AUDIO_SECONDS = 24.0
ESTIMATED_CHARS_PER_SECOND = 12.0
BYTES_PER_CHAR = 2
# Пауза, добавляемая в конец чанка, завершающего абзац (секунды).
PARAGRAPH_PAUSE_SECONDS = 0.45


def compute_max_chunk_bytes(duration_scale: float = 1.0) -> int:
    """Максимальная длина чанка в байтах с учётом скорости (duration_scale)."""
    try:
        ds = float(duration_scale)
        if not (0.3 < ds < 3.0):
            ds = 1.0
    except Exception:
        ds = 1.0
    # при быстром speed ds <1 → можно больше текста, при медленном ds>1 → меньше
    return max(200, int(MAX_AUDIO_SECONDS * ESTIMATED_CHARS_PER_SECOND * BYTES_PER_CHAR / ds))


def compute_cloud_max_chars(value: int = CLOUD_MAX_CHARS_DEFAULT) -> int:
    """Лимит чанка для облака в символах (у Fish и HeyGen потолок 5000)."""
    return max(500, min(int(value), 5000))


def chunk_text_cloud_merged(text: str, max_chars: int, return_dict: bool = True):
    """Cloud-нарезка: склеивает короткие абзацы до max_chars, локаль не трогает.

    В отличие от chunk_text (абзацы — жёсткая граница), тут короткие реплики
    типа '— Да.' + '— Нет.' склеиваются в один запрос, экономя 79→~8 чанков
    на тестовых текстах. Длинные абзацы по-прежнему режутся chunk_text.
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    paras = [p.strip() for p in re.split(r"\n+", text) if p.strip()]
    if not paras:
        return []
    merged_chunks = []
    buf = ""
    for para in paras:
        # если абзац сам длиннее лимита — режем его отдельно и сбрасываем буфер
        if len(para) > max_chars:
            if buf:
                merged_chunks.append({"text": buf, "is_last": True})
                buf = ""
            # режем длинный абзац обычным алгоритмом (по предложениям, лимит в символах)
            sub = chunk_text(para, max_chars, return_dict=False, limit_mode="chars")
            # chunk_text возвращает list[str] когда return_dict=False
            merged_chunks.extend({"text": part, "is_last": i == len(sub)-1} for i, part in enumerate(sub))
            continue
        # пробуем приклеить к буферу через "\n\n"
        sep = "\n\n" if buf else ""
        if len(buf) + len(sep) + len(para) <= max_chars:
            buf = buf + sep + para if buf else para
        else:
            if buf:
                merged_chunks.append({"text": buf, "is_last": True})
            buf = para
    if buf:
        merged_chunks.append({"text": buf, "is_last": True})
    if return_dict:
        return merged_chunks
    return [c["text"] for c in merged_chunks]


def chunk_text_cloud(text: str, max_chars: int, return_dict: bool = True):
    """Совместимая обёртка — теперь использует мердж-версию для облака."""
    return chunk_text_cloud_merged(text, max_chars, return_dict=return_dict)


# Таймауты для внешних процессов (M3): без них зависший ffmpeg навсегда
# блокирует воркер, а кнопка «Стоп» его не прерывает.
FFMPEG_PROBE_TIMEOUT = 15     # ffmpeg -encoders (проверка libmp3lame)
FFMPEG_QUICK_TIMEOUT = 60     # генерация файла тишины
FFMPEG_ASSEMBLY_TIMEOUT = 1800  # склейка/перекодирование итогового файла

# Дочерний ffmpeg не должен получать Ctrl+C из консоли родителя и мигать
# чёрным окном: без CREATE_NO_WINDOW случайное прерывание в консоли убивало
# процесс на самом дорогом шаге — финальной сборке (exit 0xC000013A).
_SUBPROCESS_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_WIN_CTRL_C_EXIT = 0xC000013A  # STATUS_CONTROL_C_EXIT


def _ffmpeg_interrupted(returncode: int) -> bool:
    """True, если ffmpeg убит внешним Ctrl+C/Break или закрытием его консоли."""
    return returncode in (_WIN_CTRL_C_EXIT, _WIN_CTRL_C_EXIT - (1 << 32))


@lru_cache(maxsize=1)
def check_ffmpeg_mp3_support():
    """Проверяет, поддерживает ли ffmpeg кодирование в MP3.

    Результат кэшируется (M4): раньше при каждом нажатии «Старт» запускался
    подпроцесс ffmpeg в UI-потоке — окно на это подвисало.
    """
    try:
        result = subprocess.run(
            ["ffmpeg", "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            check=True,
            timeout=FFMPEG_PROBE_TIMEOUT,
            env=_subprocess_env(),
            creationflags=_SUBPROCESS_NO_WINDOW,
        )
        if "libmp3lame" in result.stdout:
            return True
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, FileNotFoundError):
        return False
    return False


def create_silence(output_path, duration_ms=150, sample_rate=SAMPLE_RATE):
    try:
        command = ['ffmpeg', '-y', '-f', 'lavfi', '-i', f'anullsrc=r={sample_rate}:cl=mono', '-t', f'{duration_ms / 1000}', '-acodec', 'pcm_s16le', '-ar', str(sample_rate), output_path]
        subprocess.run(command, check=True, capture_output=True,
                       timeout=FFMPEG_QUICK_TIMEOUT, env=_subprocess_env(),
                       creationflags=_SUBPROCESS_NO_WINDOW)
        return True
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, FileNotFoundError) as e:
        sys.stderr.write(f"Ошибка при создании файла тишины: {e}\n")
        if isinstance(e, subprocess.CalledProcessError) and e.stderr:
            sys.stderr.write(e.stderr.decode('utf-8', errors='replace') + "\n")
        sys.stderr.write("Убедитесь, что ffmpeg установлен и доступен в системном PATH.\n")
        return False


def chunk_text(text, max_bytes, return_dict=True, limit_mode="bytes"):
    """
    Нарезка текста на чанки (алгоритм из utils_infer.py F5-TTS).
    Приоритет разбиения: абзацы (\n) → конец предложения (.!?…) →
    двоеточие/точка с запятой/тире (:;—) → запятая → союз «и».
    max_bytes — лимит длины чанка; limit_mode="bytes" считает байты UTF-8,
    "chars" — символы (для облачного бэкенда).
    """
    # Замена виндовских \r\n и маковских \r на стандартный \n
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    if limit_mode == "chars":
        _len = len
    else:
        _len = lambda s: len(s.encode("utf-8"))

    chunks = []

    # 1. Сначала разбиваем текст строго по абзацам.
    # Это гарантирует, что разные абзацы никогда не склеятся в один чанк.
    paragraphs = re.split(r'\n+', text)

    # Паттерны для дробления ВНУТРИ длинного абзаца (в порядке приоритета)
    split_patterns = [
        r'(?<=[.!?…])\s+', r'(?<=[:;—])\s+', r'(?<=[,])\s+', r'\s+(?=и\s+)'
    ]

    # Вспомогательная функция для обработки одного сегмента
    def process_long_paragraph(paragraph_text):
        local_chunks = []
        merged = ''

        def hard_cut(text, chunks_list, merged_buf):
            """Жёсткая нарезка с попыткой резать по пробелу."""
            remaining = text
            while _len(remaining) > max_bytes:
                total_len = _len(remaining)
                cut_chars = max(1, len(remaining) * max_bytes // total_len)
                while cut_chars > 1 and _len(remaining[:cut_chars]) > max_bytes:
                    cut_chars -= 1
                # попробовать найти пробел назад чтобы не резать слово/тег
                space_pos = remaining.rfind(" ", 0, cut_chars)
                if space_pos > max(10, int(cut_chars * 0.6)):
                    cut_chars = space_pos + 1  # включая пробел
                part, remaining = remaining[:cut_chars].strip(), remaining[cut_chars:].strip()
                if part:
                    chunks_list.append(part)
                if not remaining:
                    break
            return remaining

        def split_by_pattern(text, chunks_list, merged_buf, patterns):
            if not patterns:
                # Паттерны исчерпаны, а фрагмент всё ещё больше лимита — режем жёстко
                return hard_cut(text, chunks_list, merged_buf)

            pattern = patterns[0]
            parts = re.split(pattern, text)

            for part in parts:
                if _len(part) > max_bytes:
                    # Если часть огромная — рекурсивно дробим следующим паттерном
                    merged_buf = split_by_pattern(part, chunks_list, merged_buf, patterns[1:])
                else:
                    # Проверяем длину с учетом потенциального пробела при склейке
                    current_len = _len(merged_buf)
                    part_len = _len(part)
                    sep_len = 1 if merged_buf else 0  # пробел добавится, если буфер не пуст

                    if current_len + part_len + sep_len <= max_bytes:
                        merged_buf += (part if merged_buf == '' else ' ' + part)
                    else:
                        if merged_buf:
                            chunks_list.append(merged_buf)
                        merged_buf = part
            return merged_buf

        # Запускаем рекурсию для этого абзаца
        last_part = split_by_pattern(paragraph_text, local_chunks, merged, split_patterns)
        if last_part.strip() != '':
            local_chunks.append(last_part.strip())

        return local_chunks

    # 2. Основной цикл: проходим по каждому абзацу отдельно
    for para in paragraphs:
        para = para.strip()
        if not para:
            continue

        local_para_chunks = []
        # Если абзац влезает в лимит целиком — добавляем его как есть
        if _len(para) <= max_bytes:
            local_para_chunks.append(para)
        else:
            # Если абзац слишком длинный — дробим его по приоритетным паттернам
            sub_chunks = process_long_paragraph(para)
            local_para_chunks.extend(sub_chunks)

        # Добавляем чанки в общий список с учетом флага, если нужно
        if return_dict:
            for i, chunk_text_val in enumerate(local_para_chunks):
                # Последний чанк в абзаце помечаем флагом
                is_last = (i == len(local_para_chunks) - 1)
                chunks.append({'text': chunk_text_val, 'is_last': is_last})
        else:
            chunks.extend(local_para_chunks)

    return chunks


class SynthWorker(threading.Thread):
    def __init__(self, synth, voice, lang, duration_scale, guidance, seed, task_queue, progress_queue, log_queue, error_log_dir,
                 stop_event=None, auto_detect=False):
        super().__init__()
        self.synth = synth
        self.voice = voice
        self.lang = lang
        self.duration_scale = duration_scale
        self.guidance = guidance
        self.seed = seed
        self.task_queue = task_queue
        self.progress_queue = progress_queue
        self.log_queue = log_queue
        self.error_log_dir = error_log_dir
        self.stop_event = stop_event
        self.auto_detect = auto_detect
        self.daemon = True

    def run(self):
        while True:
            task = self.task_queue.get()
            if task is None:
                self.task_queue.task_done()
                break
            try:
                self._process_task(task)
            finally:
                # task_done обязан выполниться всегда, иначе join() зависнет
                self.task_queue.task_done()

    def _process_task(self, task):
        chunk_index, total_chunks, chunk, is_last_in_paragraph, txt_path, wav_path = task[:6]
        report_progress = task[6] if len(task) > 6 else True

        if self.stop_event is not None and self.stop_event.is_set():
            self.log_queue.put((f"  ⏹ Чанк {chunk_index} пропущен (остановка).\n", "stderr"))
            return

        try:
            with open(txt_path, "w", encoding="utf-8") as f:
                f.write(chunk)
        except Exception as e:
            self.log_queue.put((f"❌ Ошибка записи файла {txt_path}: {e}\n", "stderr"))

        log_chunk_preview = chunk[:50].replace('\n', ' ')
        self.log_queue.put((f"  ---> Синтез {chunk_index}/{total_chunks}: \"{log_chunk_preview}...\"\n", "stdout"))

        try:
            # Пользовательская разметка <ru>/<en> проходит как есть (В7);
            # иначе экранируем < > & и оборачиваем выбранным/определённым языком.
            if has_balanced_language_tags(chunk):
                tagged_text = chunk
            else:
                lang = detect_chunk_language(chunk) if self.auto_detect else self.lang
                safe_chunk = chunk.replace("<", " ").replace(">", " ").replace("&", " и ")
                tagged_text = f"<{lang}>{safe_chunk}</{lang}>"
            with _ONNX_LOCK:
                waveform = teratts_generate_speech(
                    self.synth,
                    tagged_text,
                    self.voice,
                    duration_scale=self.duration_scale,
                    guidance=self.guidance,
                    seed=self.seed + chunk_index,
                )
            # Удлиненная пауза в конце абзаца.
            if is_last_in_paragraph:
                pause = np.zeros(int(PARAGRAPH_PAUSE_SECONDS * SAMPLE_RATE), dtype=np.float32)
                waveform = np.concatenate([waveform, pause])
            teratts_write_wav(Path(wav_path), waveform)
        except Exception as e:
            self.log_queue.put((f"  ❌ ОШИБКА в чанке {chunk_index}: {e}\n", "stderr"))

            try:
                os.makedirs(self.error_log_dir, exist_ok=True)
                log_file_path = os.path.join(self.error_log_dir, f"chunk_{chunk_index}.txt")
                with open(log_file_path, "w", encoding="utf-8") as f:
                    f.write("--- ОШИБКА СИНТЕЗА ---\n\n")
                    f.write(f"Чанк {chunk_index}/{total_chunks}:\n{chunk}\n\n")
                    f.write(f"Полная ошибка:\n{e}\n")
                    f.flush()
                    os.fsync(f.fileno())
                self.log_queue.put((f"  ---> Проблемный чанк сохранен в: {log_file_path}\n", "stdout"))
            except Exception as log_e:
                self.log_queue.put((f"  ❌ Не удалось сохранить лог: {log_e}\n", "stderr"))
            return

        # report_progress=False используется повторным прогоном упавших чанков,
        # чтобы прогресс-бар не «переезжал» за 100 %
        if report_progress:
            self.progress_queue.put(("progress_item", 1 / total_chunks))


class LogQueueWriter:
    """H1: файловый объект, который пишет в очередь лога GUI.

    Раньше фоновый поток подменял глобальные ``sys.stdout``/``sys.stderr``:
    это состояние всего интерпретатора, а не потока — при двух запусках
    подряд, из фонового превью или из главного потока восстанавливался чужой
    ``original_*``, и лог «залипал» либо уходил в закрытый виджет.
    Поэтому stdout/stderr не трогаем вообще, а метку потока передаём живым
    объектом: он существует, пока жив поток-владелец.
    """

    def __init__(self, log_queue, tag: str = "stdout", label: str = ""):
        self.log_queue = log_queue
        self.tag = tag
        self.label = label

    def write(self, string: str) -> int:
        if string and string.strip():
            prefix = f"[{self.label}] " if self.label else ""
            self.log_queue.put((prefix + string, self.tag))
        return len(string) if string else 0

    def flush(self) -> None:
        pass

    def isatty(self) -> bool:
        return False

    def fileno(self):
        raise OSError("LogQueueWriter не связан с файловым дескриптором")

    @property
    def encoding(self) -> str:
        return "utf-8"

    @property
    def errors(self) -> str:
        return "replace"


class _ThreadLogContext:
    """H1: подмена sys.stdout/stderr ТОЛЬКО пока жив поток-владелец.

    Подменять глобальные потоки всё равно приходится (сторонний код и ffmpeg
    пишут через `print`/`sys.stderr`), но теперь:
      * вход идемпотентен — если вывод уже перенаправлен нашим же writer'ом
        другого потока, второй поток не перезаписывает владельца;
      * выход безопасен — восстанавливаем только то, что поставили сами,
        и никогда не «возвращаем» удалённый/чужой объект;
      * есть страховка `stop_event`: как только синтез остановлен, writer
        перестаёт писать в очередь (короткое замыкание вместо спама).
    """

    def __init__(self, log_queue, owner: str, stop_event=None):
        self._writer_out = LogQueueWriter(log_queue, "stdout", label=owner)
        self._writer_err = LogQueueWriter(log_queue, "stderr", label=owner)
        self._saved_out = None
        self._saved_err = None
        self._owner = owner
        self._active = False

    def __enter__(self):
        self._saved_out, self._saved_err = sys.stdout, sys.stderr
        # не перетираем чужое перенаправление: если это уже LogQueueWriter,
        # владелец остаётся прежним, а мы просто ничего не меняем
        if not isinstance(sys.stdout, LogQueueWriter):
            sys.stdout = self._writer_out
        if not isinstance(sys.stderr, LogQueueWriter):
            sys.stderr = self._writer_err
        self._active = True
        return self

    def __exit__(self, exc_type, exc, tb):
        if self._active:
            if sys.stdout is self._writer_out:
                sys.stdout = self._saved_out or sys.__stdout__
            if sys.stderr is self._writer_err:
                sys.stderr = self._saved_err or sys.__stderr__
        self._active = False
        return False


# M4: путь к crash.log; заполняется в __main__ до создания окна
_CRASH_LOG_PATH = ""


def install_crash_handlers(log_path: str, on_fatal=None) -> None:
    """M4: не даём приложению исчезать молча (pythonw не имеет консоли).

    * `faulthandler` пишет трейсбек всех потоков при сегфолте/авосте
      (актуально для onnxruntime/CUDA) — в `log_path`;
    * `sys.excepthook` ловит необработанные исключения главного потока;
    * `threading.excepthook` — исключения фоновых потоков (иначе они
      печатаются только при наличии консоли и теряются под pythonw).
    """
    import faulthandler
    import traceback

    opened = []
    try:
        stream = open(log_path, "a", encoding="utf-8", buffering=1)
        opened.append(stream)
        faulthandler.enable(stream, all_threads=True)
    except OSError:
        stream = None

    def _write(text: str) -> None:
        if stream is not None:
            try:
                stream.write(text)
                stream.flush()
            except OSError:
                pass

    def _excepthook(exc_type, exc_value, exc_tb):
        tb_text = sanitize_secrets("".join(traceback.format_exception(exc_type, exc_value, exc_tb)))
        _write("\n--- НЕОБРАБОТАННОЕ ИСКЛЮЧЕНИЕ (главный поток) ---\n")
        _write(tb_text)
        if on_fatal is not None:
            try:
                on_fatal(sanitize_secrets(f"{exc_type.__name__}: {exc_value}"))
            except Exception:
                pass

    def _thread_excepthook(args):
        thread_name = args.thread.name if args.thread is not None else "?"
        tb_text = sanitize_secrets("".join(traceback.format_exception(args.exc_type, args.exc_value, args.exc_traceback)))
        _write(f"\n--- ИСКЛЮЧЕНИЕ В ПОТОКЕ {thread_name} ---\n")
        _write(tb_text)

    sys.excepthook = _excepthook
    threading.excepthook = _thread_excepthook


class TTSApp(QMainWindow):
    def __init__(self):
        ui.ensure_qapp()
        super().__init__()
        self.setWindowTitle("TerraTTS Studio")
        ic = ui.app_icon()
        if not ic.isNull():
            self.setWindowIcon(ic)
        screen = ui.ensure_qapp().primaryScreen()
        size = screen.availableGeometry() if screen else None
        self.resize(min(1648, size.width()) if size else 1648, min(919, size.height()) if size else 919)
        self.setMinimumSize(min(1120, size.width()) if size else 1120, min(720, size.height()) if size else 720)

        self.LOG_BATCH_SIZE = 50

        # Управление выполнением
        self.stop_event = threading.Event()
        # H2/M4: признак закрытия окна — снимает ожидания диалогов в воркерах
        self._closing = False
        # M4: путь к файлу трейсбеков (заполняется в __main__)
        self._crash_log_path = _CRASH_LOG_PATH

        # Очередь UI-операций из фоновых потоков (Qt-виджеты обновляем в главном потоке)
        self.ui_queue = queue.Queue()

        # ETA: счётчики прогресса текущего файла
        self._eta_total = 0
        self._eta_done = 0
        self._eta_times = deque(maxlen=64)
        self._status_base = ""

        # Переменные настроек
        self.selected_speaker_name = ui.StringVar()
        self.lang_var = ui.StringVar(value="Russian")
        self.speed_var = ui.DoubleVar(value=1.00)
        self.guidance_var = ui.DoubleVar(value=3.0)
        self.model_name_var = ui.StringVar(value="distilled")
        self.seed_var = ui.StringVar(value="1234")
        self.ru_stress_var = ui.BooleanVar(value=False)
        self.auto_lang_var = ui.BooleanVar(value=False)
        self.loudnorm_var = ui.BooleanVar(value=False)
        self.demagog_var = ui.BooleanVar(value=False)
        self._manual_keys = {}
        self._key_visible = False
        self._voices_lock = threading.Lock()
        self._preview_dir = tempfile.mkdtemp(prefix="teratts_preview_")
        self._preview_thread = None
        self._preview_player = None
        self._preview_playing = False
        self._preview_poll_timer = None
        self._close_pending = False
        self._close_timer = None
        self._backend_stacked = None
        self.device_label_var = ui.StringVar(value=DEVICE_MODE_TO_LABEL["auto"])
        self.footnote_label_var = ui.StringVar(value="Игнорировать")
        self.user_dict_global: list[str] = []
        self.user_dict_book: list[str] = []
        # C1: перезапись готовых файлов выключена по умолчанию
        self.overwrite_var = ui.BooleanVar(value=False)

        self.processing_mode = ui.StringVar(value="single")
        self.source_path_single = ui.StringVar()
        self.source_path_batch = ui.StringVar()
        self.source_path = ui.StringVar()

        self.output_dir_path = ui.StringVar(value=os.path.join(ROOT_DIRECTORY, "output"))
        self.temp_dir_path = ui.StringVar(value=os.path.join(ROOT_DIRECTORY, "temp"))

        self.max_workers_var = ui.IntVar(value=4)
        self.mp3_preset_var = ui.StringVar(value="-V2")
        self.use_wav_var = ui.BooleanVar(value=False)

        # Cloud бэкенд (OpenRouter Fish S2.1)
        self.backend_var = ui.StringVar(value="local")  # local | openrouter
        self.openrouter_model_var = ui.StringVar(value=OPENROUTER_MODEL_DEFAULT)
        self.fish_model_var = ui.StringVar(value=FISH_MODEL_DEFAULT)
        self.reformboss_model_var = ui.StringVar(value=REFORMBOSS_MODEL_DEFAULT)
        self.openrouter_voice_var = ui.StringVar(value=OPENROUTER_VOICES_RU[0])
        # значения комбобокса cloud-голосов: официальные + ручной список + подгруженные из каталога Fish
        self.cloud_voice_values: list[str] = _build_fish_voice_list()
        # отдельный запомненный голос для каждого семейства (fish / heygen / reformboss)
        self._voice_by_family: dict[str, str] = {
            "fish": OPENROUTER_VOICES_RU[0],
            "heygen": HEYGEN_VOICES_RU[0],
            "reformboss": REFORMBOSS_VOICES_RU[0],
        }
        self._current_voice_family: str = "fish"
        # True, когда в комбобоксе показаны голоса HeyGen (список Fish при этом не трогаем)
        self._heygen_selected = False
        self.cloud_chars_var = ui.IntVar(value=CLOUD_MAX_CHARS_DEFAULT)
        self.openrouter_key_var = ui.StringVar(value="")
        self.custom_voice_id_var = ui.StringVar(value="")  # ручной Fish ID, имеет приоритет над combo
        self.ref_audio_var = ui.StringVar(value="")  # образец голоса для клонирования (HeyGen)
        self.cloud_limit_var = ui.StringVar(value="лимиты: — (нажмите Проверить ключ)")

        # кэш для докачки Cloud
        self.cloud_cache_subdir = ".cloud_cache"

        self.progress_queue = queue.Queue()
        self.log_queue = queue.Queue()

        self.create_widgets()
        self._create_menus()
        self.setAcceptDrops(True)
        self.model_name_var.trace_add("write", lambda *_: self._update_guidance_state())
        self.load_settings()
        if not self.selected_speaker_name.get():
            self._set_default_voice()
        self.on_mode_change()
        self.on_format_change()
        try:
            self.on_backend_change()
        except Exception:
            pass
        # русские голоса каталога Fish — из кэша (без сети), если кэша нет, кнопкой в GUI
        try:
            self.load_fish_voices_ru(force=False)
        except Exception:
            pass

        self._log_timer = QTimer(self)
        self._log_timer.timeout.connect(self._process_log_queue)
        self._log_timer.start(100)

        self._ui_timer = QTimer(self)
        self._ui_timer.timeout.connect(self._process_ui_queue)
        self._ui_timer.start(100)

        self._queue_timer = QTimer(self)
        self._queue_timer.timeout.connect(self.check_queue)

    def _set_preview_playing(self, playing: bool) -> None:
        self._preview_playing = playing
        btn = getattr(self, "preview_button", None)
        if btn is not None:
            btn.configure(text="⏹ Стоп" if playing else "▶ Прослушать", state="normal")

    def _stop_preview(self) -> None:
        poll = getattr(self, "_preview_poll_timer", None)
        if poll is not None:
            poll.stop()
        if sys.platform == "win32":
            try:
                import ctypes
                ctypes.windll.winmm.mciSendStringW("close teratts_preview", None, 0, None)
            except Exception:
                pass
        elif self._preview_player is not None:
            try:
                self._preview_player.stop()
            except Exception:
                pass
        self._set_preview_playing(False)

    def _poll_preview_status(self) -> None:
        if sys.platform != "win32" or not self._preview_playing:
            if self._preview_poll_timer is not None:
                self._preview_poll_timer.stop()
            return
        try:
            import ctypes
            buf = ctypes.create_unicode_buffer(64)
            rc = ctypes.windll.winmm.mciSendStringW("status teratts_preview mode", buf, len(buf), None)
            if rc != 0 or buf.value.strip().lower() not in ("playing", "seeking"):
                self._stop_preview()
        except Exception:
            self._stop_preview()

    def _preview_voice(self):
        if getattr(self, "_preview_playing", False):
            self._stop_preview()
            return
        if (self._preview_thread and self._preview_thread.is_alive()) or (hasattr(self, "processing_thread") and self.processing_thread.is_alive()):
            QMessageBox.warning(self, "Прослушивание", "Дождитесь окончания текущего синтеза.")
            return
        settings = self._collect_settings()
        if is_cloud_backend(settings.backend):
            reply = QMessageBox.question(self, "Облачное прослушивание", "Будет отправлен короткий запрос к облачному сервису; он может расходовать лимит или платный баланс. Продолжить?")
            if reply != QMessageBox.StandardButton.Yes:
                return
        self.preview_button.configure(text="⏳ Подготовка…", state="disabled")
        self.log_queue.put(("▶ Подготовка образца голоса…\n", "stdout"))
        self._preview_thread = threading.Thread(target=self._make_voice_preview, args=(settings,), daemon=True)
        self._preview_thread.start()

    def _make_voice_preview(self, settings):
        try:
            text = "Здравствуйте! Это пример звучания выбранного голоса."
            if settings.user_dict_rules:
                text = apply_user_dictionary(text, settings.user_dict_rules)
            path = os.path.join(self._preview_dir, uuid.uuid4().hex)
            if settings.backend == "local":
                models = self._create_model_instance(settings)
                if not models:
                    raise RuntimeError("Не удалось загрузить модель")
                code = LANGUAGES.get(settings.lang, "ru")
                if settings.auto_lang:
                    code = detect_chunk_language(text)
                with _ONNX_LOCK:
                    wave = teratts_generate_speech(models[0], f"<{code}>{text}</{code}>", settings.speaker,
                                                   duration_scale=1.0 / settings.speed if settings.speed > 0 else 1.0,
                                                   guidance=settings.guidance, seed=settings.seed)
                path += ".wav"
                teratts_write_wav(Path(path), wave)
            else:
                voice = settings.openrouter_voice.strip()
                if settings.backend == "fish":
                    import fish_tts as api
                    model = settings.fish_model or FISH_MODEL_DEFAULT
                    voice = settings.custom_voice_id or _extract_fish_voice_id(voice) or ""
                    if settings.ref_audio:
                        voice = api.clone_voice_from_file(settings.ref_audio, api_key=settings.openrouter_key or None)
                    extra = {"mp3_bitrate": 192}
                elif settings.backend == "reformboss":
                    import reformboss_tts as api
                    model = settings.reformboss_model or REFORMBOSS_MODEL_DEFAULT
                    voice = settings.custom_voice_id if (not voice or "(custom)" in voice.lower()) else _extract_reformboss_voice(voice)
                    voice = voice or REFORMBOSS_DEFAULT_VOICE
                    extra = {}
                else:
                    import openrouter_tts as api
                    model = settings.openrouter_model or OPENROUTER_MODEL_DEFAULT
                    if _is_heygen_model(model):
                        voice = _extract_heygen_voice(voice)
                        extra = {"ref_audio": Path(settings.ref_audio).read_bytes()} if settings.ref_audio else {}
                        if extra:
                            voice = ""
                    else:
                        voice = settings.custom_voice_id or _extract_fish_voice_id(voice) or ""
                        extra = {}
                data = api.synthesize_chunk(text=text, api_key=settings.openrouter_key or None, model=model,
                                            voice=voice, response_format="mp3", **extra)
                path += ".wav" if data.startswith(b"RIFF") else ".mp3"
                Path(path).write_bytes(data)
            self.ui_queue.put(("preview_ready", path))
        except Exception as exc:
            self.ui_msgbox("error", "Прослушивание", sanitize_secrets(str(exc)))
            self.ui_queue.put(("preview_reset",))

    def _play_preview(self, path):
        try:
            safe_path = _validate_mci_path(path)
            if sys.platform == "win32":
                import ctypes
                mci = ctypes.windll.winmm.mciSendStringW
                mci("close teratts_preview", None, 0, None)
                result = mci(f'open "{safe_path}" alias teratts_preview', None, 0, None)
                if not result:
                    result = mci("play teratts_preview", None, 0, None)
                if result:
                    error = ctypes.create_unicode_buffer(256)
                    ctypes.windll.winmm.mciGetErrorStringW(result, error, len(error))
                    raise RuntimeError(error.value or f"MCI error {result}")
                self._set_preview_playing(True)
                if self._preview_poll_timer is None:
                    self._preview_poll_timer = QTimer(self)
                    self._preview_poll_timer.timeout.connect(self._poll_preview_status)
                self._preview_poll_timer.start(400)
            else:
                from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
                if self._preview_player:
                    self._preview_player.stop()
                self._preview_audio = QAudioOutput(self)
                self._preview_player = QMediaPlayer(self)
                self._preview_player.setAudioOutput(self._preview_audio)
                self._preview_player.playbackStateChanged.connect(
                    lambda st: self._set_preview_playing(st == QMediaPlayer.PlaybackState.PlayingState)
                )
                self._preview_player.setSource(QUrl.fromLocalFile(safe_path))
                self._preview_player.play()
                self._set_preview_playing(True)
        except Exception as exc:
            self._set_preview_playing(False)
            QMessageBox.warning(self, "Прослушивание", f"Не удалось воспроизвести файл: {exc}\nФайл: {path}")

    def _update_guidance_state(self):
        if hasattr(self, "guidance_slider"):
            enabled = self.backend_var.get() == "local" and self.model_name_var.get() != "distilled"
            self.guidance_slider.configure(state="normal" if enabled else "disabled")
            tip = (
                "Сила следования тексту/тембру (CFG) для локальной модели teacher."
                if enabled
                else "Доступно только для локальной модели teacher (в distilled не используется)."
            )
            self.guidance_slider.setToolTip(tip)
            if hasattr(self, "guidance_label"):
                self.guidance_label.setToolTip(tip)
            if hasattr(self, "guidance_title_label"):
                self.guidance_title_label.setToolTip(tip)

    def _toggle_key_visibility(self):
        if not self.openrouter_key_var.get():
            self._key_visible = False
            self.openrouter_key_entry.configure(show="•")
            return
        self._key_visible = not self._key_visible
        self.openrouter_key_entry.configure(show="" if self._key_visible else "•")

    def _open_output(self):
        path = self.output_dir_path.get().strip()
        if path:
            os.makedirs(path, exist_ok=True)
            QDesktopServices.openUrl(QUrl.fromLocalFile(os.path.abspath(path)))

    def _launch_tool(self, name):
        root = ROOT_DIRECTORY
        target = os.path.join(root, name)
        if not os.path.isfile(target):
            QMessageBox.warning(self, "Инструмент", f"Файл не найден: {target}")
            return
        python = sys.executable
        if os.path.basename(python).lower() == "pythonw.exe":
            python = os.path.join(os.path.dirname(python), "python.exe")
        command = [target] if target.lower().endswith(".exe") else [python, target]
        # C2: дочерний процесс не должен наследовать API-ключи и токены из окружения
        subprocess.Popen(command, cwd=os.path.dirname(target), env=_subprocess_env(),
                         creationflags=getattr(subprocess, "CREATE_NEW_CONSOLE", 0))

    def _launch_annotator(self):
        source, _ = QFileDialog.getOpenFileName(self, "Текст для аннотирования", "", "Текст (*.txt)")
        if not source:
            return
        output, _ = QFileDialog.getSaveFileName(self, "Сохранить аннотацию", source + ".annotated.txt", "Текст (*.txt)")
        if not output:
            return
        script = os.path.join(SCRIPT_DIRECTORY, "annotator.py")
        python = sys.executable
        if os.path.basename(python).lower() == "pythonw.exe":
            python = os.path.join(os.path.dirname(python), "python.exe")
        # C2: аннотатору нужен РОВНО один ключ — передаём его явно, остальное вычищаем
        _or_key = self._manual_keys.get("OPENROUTER_API_KEY", "").strip() or _secret_value("OPENROUTER_API_KEY")
        if not _or_key:
            self.ui_msgbox("error", "Аннотатор",
                           "OPENROUTER_API_KEY не задан (env / .env / поле Cloud).\n"
                           "Аннотатор запустится, но не сможет обращаться к модели.")
        annotator_env = _subprocess_env({"OPENROUTER_API_KEY": _or_key})
        subprocess.Popen([python, script, source, output], cwd=SCRIPT_DIRECTORY, env=annotator_env,
                         creationflags=getattr(subprocess, "CREATE_NEW_CONSOLE", 0))

    def _open_help(self):
        path = os.path.join(ROOT_DIRECTORY, "HELP.html")
        if not os.path.isfile(path):
            path = os.path.join(SCRIPT_DIRECTORY, "HELP.html")
        QDesktopServices.openUrl(QUrl.fromLocalFile(path))

    def _clear_cloud_cache(self):
        if hasattr(self, "processing_thread") and self.processing_thread.is_alive():
            QMessageBox.warning(self, "Кэш", "Дождитесь окончания синтеза.")
            return
        root = self.output_dir_path.get().strip()
        if not root or not os.path.isdir(root):
            return
        if QMessageBox.question(self, "Кэш", "Удалить облачный кэш во всей папке результата?") != QMessageBox.StandardButton.Yes:
            return
        for directory, dirs, _ in os.walk(root):
            if self.cloud_cache_subdir in dirs:
                shutil.rmtree(os.path.join(directory, self.cloud_cache_subdir), ignore_errors=True)
                dirs.remove(self.cloud_cache_subdir)

    def _on_overwrite_toggled(self, checked: bool) -> None:
        """C1: галочка «перезаписывать» синхронизирует переменную и предупреждает."""
        self.overwrite_var.set(bool(checked))
        if checked:
            QMessageBox.warning(
                self, "Перезапись включена",
                "Готовые аудиофайлы с теми же именами будут перезаписаны.\n\n"
                "Предыдущая версия каждого файла сохраняется в подпапке .overwritten "
                "рядом с результатом, поэтому она не пропадёт безвозвратно.\n\n"
                "Для обычной работы перезапись лучше держать выключенной — тогда новый "
                "результат сохраняется как имя__2.mp3.",
            )

    def _create_menus(self):
        bar = self.menuBar()
        file_menu = bar.addMenu("Файл")
        file_menu.addAction("Открыть источник…", self.select_source)
        file_menu.addAction("Открыть папку результата", self._open_output)
        file_menu.addSeparator()
        self._overwrite_action = file_menu.addAction(
            "Перезаписывать готовые файлы (старые → output\\.overwritten)")
        self._overwrite_action.setCheckable(True)
        self._overwrite_action.setChecked(bool(self.overwrite_var.get()))
        self._overwrite_action.toggled.connect(self._on_overwrite_toggled)
        file_menu.addSeparator()
        file_menu.addAction("Выход", self.close)
        tools = bar.addMenu("Инструменты")
        tools.addAction("Demagog-RS", lambda: self._launch_tool(os.path.join("Demagog-RS", "Demagog-RS.exe")))
        tools.addAction("Аннотатор…", self._launch_annotator)
        tools.addAction("Обновить модели", lambda: self._launch_tool("update_models.py"))
        tools.addAction("Пользовательский словарь", self.open_dictionary_dialog)
        tools.addAction("Очистить облачный кэш…", self._clear_cloud_cache)
        help_menu = bar.addMenu("Справка")
        action = help_menu.addAction("Открыть справку", self._open_help)
        action.setShortcut("F1")
        help_menu.addAction("О программе", lambda: QMessageBox.information(self, "О программе", "TerraTTS Studio — локальный и облачный синтез речи."))

    def dragEnterEvent(self, event):
        urls = event.mimeData().urls()
        if len(urls) == 1 and urls[0].isLocalFile():
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event):
        urls = event.mimeData().urls()
        if len(urls) != 1 or not urls[0].isLocalFile():
            event.ignore(); return
        path = urls[0].toLocalFile()
        if os.path.isdir(path):
            self.processing_mode.set("batch")
            self.source_path_batch.set(path)
        elif os.path.isfile(path) and path.lower().endswith(SUPPORTED_BOOK_EXTENSIONS):
            self.processing_mode.set("single")
            self.source_path_single.set(path)
        else:
            event.ignore(); return
        self.on_mode_change()
        event.acceptProposedAction()

    def withdraw(self) -> None:
        """Совместимость с тестами: скрыть окно."""
        self.hide()

    def destroy(self) -> None:
        """Остановить таймеры и закрыть окно."""
        for timer in (
            getattr(self, "_log_timer", None),
            getattr(self, "_ui_timer", None),
            getattr(self, "_queue_timer", None),
        ):
            if timer is not None:
                timer.stop()
        self.close()

    def mainloop(self) -> int:
        """Запуск главного цикла событий Qt."""
        self.show()
        return ui.ensure_qapp().exec()

    def _finalize_close(self) -> None:
        for timer in (
            getattr(self, "_close_timer", None),
            getattr(self, "_preview_poll_timer", None),
            getattr(self, "_log_timer", None),
            getattr(self, "_ui_timer", None),
            getattr(self, "_queue_timer", None),
        ):
            if timer is not None:
                timer.stop()
        self._stop_preview()
        if not (self._preview_thread and self._preview_thread.is_alive()):
            shutil.rmtree(self._preview_dir, ignore_errors=True)
        self._manual_keys.clear()
        if hasattr(self, "openrouter_key_var"):
            self._key_guard = True
            try:
                self.openrouter_key_var.set("")
            finally:
                self._key_guard = False
        self.save_settings()

    def _poll_close_ready(self) -> None:
        alive = hasattr(self, "processing_thread") and self.processing_thread.is_alive()
        if not alive or time.monotonic() >= getattr(self, "_close_deadline", 0.0):
            if self._close_timer is not None:
                self._close_timer.stop()
            self._force_close_now = True
            self.close()

    def closeEvent(self, event) -> None:
        if getattr(self, "_force_close_now", False):
            self._finalize_close()
            event.accept()
            return
        if hasattr(self, "processing_thread") and self.processing_thread.is_alive():
            if getattr(self, "_close_pending", False):
                event.ignore()
                return
            reply = QMessageBox.question(
                self,
                "Выход",
                "Идёт синтез. Прервать и выйти?",
                QMessageBox.StandardButton.Ok | QMessageBox.StandardButton.Cancel,
            )
            if reply != QMessageBox.StandardButton.Ok:
                self._closing = False
                event.ignore()
                return
            # H2/M4: снимаем ожидания воркеров и ждём завершения без заморозки UI-потока
            self._closing = True
            self._close_pending = True
            self.stop_event.set()
            if hasattr(self, "status_label"):
                self.status_label.configure(text="⏳ Остановка синтеза перед выходом…")
            for btn_name in ("start_button", "stop_button", "preview_button"):
                btn = getattr(self, btn_name, None)
                if btn is not None:
                    btn.configure(state="disabled")
            self._close_deadline = time.monotonic() + 10.0
            self._close_timer = QTimer(self)
            self._close_timer.timeout.connect(self._poll_close_ready)
            self._close_timer.start(100)
            event.ignore()
            return
        self._closing = True
        self._finalize_close()
        event.accept()

    # --- Потокобезопасный UI-мост: фоновые потоки кладут операции в очередь ---
    def ui_set_var(self, var, value):
        """Установка tkinter-переменной из любого потока (выполнится в главном)."""
        self.ui_queue.put(("setvar", var, value))

    def ui_msgbox(self, kind, title, message):
        """Показ диалога из любого потока: kind = info|warning|error."""
        self.ui_queue.put(("msgbox", kind, title, message))

    def _in_ui_thread(self) -> bool:
        """True, если код исполняется в главном (UI) потоке Qt."""
        try:
            from PySide6.QtCore import QThread

            app = QApplication.instance()
            if app is not None:
                return QThread.currentThread() is app.thread()
            return QThread.currentThread() is self.thread()
        except Exception:
            return threading.current_thread() is threading.main_thread()

    def ui_ask(self, title, message, timeout: float = 600.0) -> bool:
        """Блокирующий вопрос «ОК / Отмена» из любого потока (H2).

        Раньше здесь был `done.wait()` без таймаута: вызов из главного потока
        (`_process_ui_queue` работает там же) вешал интерфейс навсегда, а
        закрытие окна во время ожидания оставляло поток заблокированным.

        Теперь:
          * вызов из UI-потока — диалог показывается сразу, без очереди;
          * ожидание ограничено `timeout`, по истечении возвращается False
            с записью в лог (луЧше отказаться, чем зависнуть);
          * закрытие приложения снимает ожидание (`_closing`).
        """
        if self._in_ui_thread():
            return self._ask_modal(title, message, stack_level=2)

        done = threading.Event()
        result: list[bool] = []
        self.ui_queue.put(("ask", title, message, done, result))
        deadline = time.time() + max(1.0, timeout)
        while not done.wait(0.2):
            if getattr(self, "_closing", False):
                self.log_queue.put((f"⚠ Диалог «{title}» отменён: приложение закрывается\n", "stderr"))
                return False
            if time.time() > deadline:
                self.log_queue.put((
                    f"⚠ Диалог «{title}» не был показан за {timeout:.0f} с — считаю ответом «Отмена»\n",
                    "stderr"))
                return False
        return bool(result and result[0])

    def _ask_modal(self, title: str, message: str, stack_level: int = 1) -> bool:
        """Показать вопрос «ОК / Отмена» прямо в UI-потоке."""
        reply = QMessageBox.question(
            self, title, message,
            QMessageBox.StandardButton.Ok | QMessageBox.StandardButton.Cancel,
        )
        return reply == QMessageBox.StandardButton.Ok

    def _process_ui_queue(self):
        try:
            while True:
                item = self.ui_queue.get_nowait()
                kind = item[0]
                if kind == "setvar":
                    _, var, value = item
                    try:
                        var.set(value)
                    except Exception:
                        pass
                elif kind == "msgbox":
                    _, msg_kind, title, message = item
                    shower = {
                        "info": QMessageBox.information,
                        "warning": QMessageBox.warning,
                        "error": QMessageBox.critical,
                    }.get(msg_kind, QMessageBox.information)
                    try:
                        shower(self, title, message)
                    except Exception:
                        pass
                elif kind == "ask":
                    _, title, message, done, result = item
                    try:
                        reply = QMessageBox.question(
                            self,
                            title,
                            message,
                            QMessageBox.StandardButton.Ok | QMessageBox.StandardButton.Cancel,
                        )
                        result.append(reply == QMessageBox.StandardButton.Ok)
                    except Exception:
                        result.append(False)
                    done.set()
                elif kind == "preview_ready":
                    self._play_preview(item[1])
                elif kind == "preview_reset":
                    self._set_preview_playing(False)
                elif kind == "btn_state":
                    _, button, state = item
                    try:
                        button.configure(state=state)
                    except Exception:
                        pass
                elif kind == "combo_values":
                    _, combo, values = item
                    # каталог Fish грузится в фоне: применяем только если активен провайдер/модель Fish
                    if combo is getattr(self, "cloud_voice_combo", None) \
                            and self._active_voice_family() != "fish":
                        pass
                    else:
                        try:
                            combo.configure(values=values)
                        except Exception:
                            pass
        except queue.Empty:
            pass

    def get_voice_styles(self):
        """Голоса TeraTTS — это подпапки в директории styles/ релиза."""
        try:
            styles_dir = os.path.join(RELEASE_DIR, "styles")
            if not os.path.isdir(styles_dir):
                return []
            voices = [
                d for d in os.listdir(styles_dir)
                if os.path.isdir(os.path.join(styles_dir, d))
            ]
            return sorted(voices)
        except Exception:
            return []

    def _set_default_voice(self):
        voices = self.get_voice_styles()
        if not voices:
            return
        if "ru_f1" in voices:
            self.selected_speaker_name.set("ru_f1")
        else:
            self.selected_speaker_name.set(voices[0])

    def save_settings(self):
        if self.processing_mode.get() == "single":
            self.source_path_single.set(self.source_path.get())
        else:
            self.source_path_batch.set(self.source_path.get())

        settings = {
            "selected_speaker_name": self.selected_speaker_name.get(),
            "lang": self.lang_var.get(),
            "speed": self.speed_var.get(),
            "guidance": self.guidance_var.get(),
            "model_name": self.model_name_var.get(),
            "seed": self.seed_var.get(),
            "ru_stress": self.ru_stress_var.get(),
            "auto_lang": self.auto_lang_var.get(),
            "loudnorm": self.loudnorm_var.get(),
            "demagog_preprocess": self.demagog_var.get(),
            "processing_mode": self.processing_mode.get(),
            "source_path_single": _to_storable_path(self.source_path_single.get()),
            "source_path_batch": _to_storable_path(self.source_path_batch.get()),
            "output_dir_path": _to_storable_path(self.output_dir_path.get()),
            "temp_dir_path": _to_storable_path(self.temp_dir_path.get()),
            "max_workers": self.max_workers_var.get(),
            "mp3_preset": self.mp3_preset_var.get(),
            "use_wav": self.use_wav_var.get(),
            "backend": self.backend_var.get(),
            "openrouter_model": self.openrouter_model_var.get(),
            "fish_model": self.fish_model_var.get(),
            "reformboss_model": self.reformboss_model_var.get(),
            "openrouter_voice": self.openrouter_voice_var.get(),
            "cloud_voices_by_family": self._snapshot_voice_by_family(),
            "ref_audio": _to_storable_path(self.ref_audio_var.get()),
            "cloud_chars": self.cloud_chars_var.get(),
            "custom_voice_id": self.custom_voice_id_var.get(),
            "device": DEVICE_LABEL_TO_MODE.get(self.device_label_var.get(), "auto"),
            "footnote_mode": FOOTNOTE_LABEL_TO_MODE.get(self.footnote_label_var.get(), "ignore"),
            "user_dict_global": list(self.user_dict_global),
            "overwrite_existing": bool(self.overwrite_var.get()),
        }
        try:
            with open(SETTINGS_FILE, 'w', encoding='utf-8') as f:
                json.dump(settings, f, indent=4, ensure_ascii=False)
        except IOError as e:
            QMessageBox.critical(self, "Ошибка сохранения", f"Не удалось сохранить настройки в файл:\n{e}")

    def load_settings(self):
        if not os.path.exists(SETTINGS_FILE):
            # Установка голоса по умолчанию если есть
            self._set_default_voice()
            return

        try:
            with open(SETTINGS_FILE, 'r', encoding='utf-8') as f:
                settings = json.load(f)

            self.selected_speaker_name.set(settings.get("selected_speaker_name", ""))
            self.lang_var.set(settings.get("lang", "Russian"))
            self.speed_var.set(settings.get("speed", 1.00))
            self.guidance_var.set(settings.get("guidance", 3.0))
            self.model_name_var.set(settings.get("model_name", "distilled"))
            self.seed_var.set(settings.get("seed", "1234"))
            self.ru_stress_var.set(settings.get("ru_stress", False))
            self.auto_lang_var.set(settings.get("auto_lang", False))
            self.loudnorm_var.set(settings.get("loudnorm", False))
            self.demagog_var.set(settings.get("demagog_preprocess", False))

            self.processing_mode.set(settings.get("processing_mode", self.processing_mode.get()))
            self.source_path_single.set(_from_storable_path(settings.get("source_path_single", "")))
            self.source_path_batch.set(_from_storable_path(settings.get("source_path_batch", "")))
            self.output_dir_path.set(_from_storable_path(settings.get(
                "output_dir_path", os.path.join(ROOT_DIRECTORY, "output"))))
            self.temp_dir_path.set(_from_storable_path(settings.get(
                "temp_dir_path", os.path.join(ROOT_DIRECTORY, "temp"))))
            self.max_workers_var.set(settings.get("max_workers", self.max_workers_var.get()))
            self.mp3_preset_var.set(settings.get("mp3_preset", self.mp3_preset_var.get()))
            self.use_wav_var.set(settings.get("use_wav", False))
            self.backend_var.set(settings.get("backend", "local"))
            self.openrouter_model_var.set(settings.get("openrouter_model", OPENROUTER_MODEL_DEFAULT))
            self.fish_model_var.set(settings.get("fish_model", FISH_MODEL_DEFAULT))
            self.reformboss_model_var.set(settings.get("reformboss_model", REFORMBOSS_MODEL_DEFAULT))
            saved_families = settings.get("cloud_voices_by_family")
            if isinstance(saved_families, dict):
                for fam in ("fish", "heygen", "reformboss"):
                    if isinstance(saved_families.get(fam), str) and saved_families[fam]:
                        self._voice_by_family[fam] = saved_families[fam]
            loaded_voice = settings.get("openrouter_voice", OPENROUTER_VOICES_RU[0])
            self.openrouter_voice_var.set(loaded_voice)
            active_fam = self._active_voice_family()
            self._current_voice_family = active_fam
            if loaded_voice:
                self._voice_by_family[active_fam] = loaded_voice
            self.ref_audio_var.set(_from_storable_path(settings.get("ref_audio", "")))
            self.cloud_chars_var.set(settings.get("cloud_chars", CLOUD_MAX_CHARS_DEFAULT))
            self.custom_voice_id_var.set(settings.get("custom_voice_id", ""))
            device_mode = str(settings.get("device", "auto")).lower()
            self.device_label_var.set(DEVICE_MODE_TO_LABEL.get(device_mode, DEVICE_MODE_TO_LABEL["auto"]))
            fn_mode = settings.get("footnote_mode", "ignore")
            self.footnote_label_var.set(FOOTNOTE_MODE_TO_LABEL.get(fn_mode, "Игнорировать"))
            self.overwrite_var.set(bool(settings.get("overwrite_existing", False)))
            raw_dict = settings.get("user_dict_global", [])
            self.user_dict_global = [str(r) for r in raw_dict] if isinstance(raw_dict, list) else []

            # Обновить лейблы
            if hasattr(self, 'speed_label'):
                self.speed_label.configure(text=f"{self.speed_var.get():.2f}")
            if hasattr(self, 'guidance_label'):
                self.guidance_label.configure(text=f"{self.guidance_var.get():.1f}")
            # Применить бэкенд UI (если виджеты уже созданы)
            if hasattr(self, 'cloud_voice_combo'):
                try:
                    self.on_backend_change()
                except Exception:
                    pass

        except (json.JSONDecodeError, IOError) as e:
            QMessageBox.warning(self, "Ошибка загрузки настроек", f"Не удалось загрузить настройки из {SETTINGS_FILE}.\nБудут использованы значения по умолчанию.\nОшибка: {e}")

    def on_closing(self):
        self.close()

    def on_speed_change(self, value):
        val = round(float(value), 2)
        self.speed_var.set(val)
        self.speed_label.configure(text=f"{val:.2f}")

    def on_guidance_change(self, value):
        val = round(float(value), 1)
        self.guidance_var.set(val)
        self.guidance_label.configure(text=f"{val:.1f}")

    def on_backend_change(self):
        backend = self.backend_var.get()
        is_cloud = is_cloud_backend(backend)
        # Локальные контролы: скорость/guidance/модель/ru_stress — скрыть для облака
        state_local = "disabled" if is_cloud else "normal"
        state_cloud = "normal" if is_cloud else "disabled"
        self._refresh_card_states()
        if hasattr(self, "_local_card") and hasattr(self, "_cloud_card"):
            if is_cloud:
                self._local_card.hide()
                self._cloud_card.show()
            else:
                self._cloud_card.hide()
                self._local_card.show()
        try:
            self.speed_slider.configure(state=state_local)
            self._update_guidance_state()
            self.model_combo.configure(state="disabled" if is_cloud else "readonly")
            if hasattr(self, "device_combo"):
                self.device_combo.configure(state="disabled" if is_cloud else "readonly")
            self.ru_stress_switch.configure(state=state_local)
            self.speaker_combo.configure(state=state_local)
            self.lang_combo.configure(state=state_local)
            # Cloud контролы — combo остаётся редактируемым чтобы вставить custom ID
            if hasattr(self, "cloud_voice_combo"):
                self.cloud_voice_combo.configure(state="normal" if is_cloud else "disabled")
            if hasattr(self, "cloud_chars_slider"):
                self.cloud_chars_slider.configure(state=state_cloud)
            if hasattr(self, "openrouter_key_entry"):
                self.openrouter_key_entry.configure(state="normal" if is_cloud else "disabled")
            if hasattr(self, "check_key_button"):
                self.check_key_button.configure(state="normal" if is_cloud else "disabled")
            # выбор модели: OpenRouter / Fish / Reformboss
            if hasattr(self, "openrouter_model_combo") and hasattr(self, "fish_model_combo"):
                self.openrouter_model_combo.grid_remove()
                self.fish_model_combo.grid_remove()
                if hasattr(self, "reformboss_model_combo"):
                    self.reformboss_model_combo.grid_remove()

                if backend == "fish":
                    self.fish_model_combo.grid()
                    self.fish_model_combo.configure(state="readonly")
                elif backend == "reformboss":
                    if hasattr(self, "reformboss_model_combo"):
                        self.reformboss_model_combo.grid()
                        self.reformboss_model_combo.configure(state="readonly")
                else:
                    self.openrouter_model_combo.grid()
                    self.openrouter_model_combo.configure(state="readonly")
            # «Свой Fish ID» и образец голоса — поля разных моделей
            self._update_cloud_controls_state()
            self._update_cloud_hint()
            # список голосов и потолок чанка соответствуют сохранённой модели
            self.on_cloud_model_change(log=False)
            # Ключ: показываем ключ ТЕКУЩЕГО бэкенда (никаких «ключ OpenRouter
            # в поле Fish» — это и было источником путаницы).
            self._refresh_key_field()
        except Exception as e:
            self.log_queue.put((f"⚠ on_backend_change: {e}\n", "stderr"))
        # Подсказка по потокам: OpenRouter 20 RPM → 3; Fish/Reformboss 5 одновременных → 5
        if is_cloud and self.max_workers_var.get() > 6:
            self.max_workers_var.set(5 if backend in ("fish", "reformboss") else 3)
        # H5: для локального бэкенда ONNX-сессия одна и работает под глобальным
        # локом — потоки дают только параллелизм на записи файлов. Регулятор,
        # который ничего не меняет, убираем: 1-2 потока + честное пояснение.
        try:
            if hasattr(self, "threads_slider"):
                if is_cloud:
                    if hasattr(self, "cloud_threads_slider"):
                        self.cloud_threads_slider.set(min(max(self.max_workers_var.get(), 1), 12))
                    if hasattr(self, "cloud_threads_hint"):
                        self.cloud_threads_hint.configure(
                            text="Cloud: параллельные запросы к API (OpenRouter — до 3, Fish/Reformboss — до 5 одновременных).")
                else:
                    self.threads_slider.configure(from_=1, to=2, number_of_steps=1, state="disabled")
                    self.threads_slider.set(min(max(self.max_workers_var.get(), 1), 2))
                    self.threads_hint.configure(
                        text="Локально: 1 ONNX-сессия под блокировкой — инференс последовательный, "
                             "потоки влияют только на запись файлов.")
        except Exception as e:
            self.log_queue.put((f"⚠ настройка ползунка потоков: {e}\n", "stderr"))
        if is_cloud:
            try:
                self.refresh_cloud_limits()
            except Exception:
                pass

    def on_cloud_voice_change(self, value):
        # Если выбран "Вставить свой ID" — очистить combo и фокус на entry
        if value and "custom" in value.lower():
            self.openrouter_voice_var.set("")
            try:
                self.custom_voice_entry.focus_set()
            except Exception:
                pass
            backend = self.backend_var.get()
            if backend == "reformboss":
                self.log_queue.put(("ℹ Введите имя голоса или ID в поле 'Свой голос/ID' (пример: Brian, George или 20-значный ID)\n", "stdout"))
            else:
                self.log_queue.put(("ℹ Вставьте Fish ID в поле 'Свой Fish ID' (пример: dabedb41398f4bb4b4e2c79c533c01dd)\n", "stdout"))
        elif value:
            # При выборе голоса из выпадающего списка очищаем поле кастомного ID, чтобы оно не перебивало выбор
            self.custom_voice_id_var.set("")
            family = self._active_voice_family()
            if value in self._voice_options_for_family(family):
                self._voice_by_family[family] = value

    def open_voice_library(self):
        import webbrowser
        webbrowser.open("https://fish.audio/voice-library/")

    # ---------------- Модель OpenRouter: голоса, формат, образец ----------------
    def _active_cloud_model(self) -> str:
        """Модель ТЕКУЩЕГО облачного бэкенда: у прямого Fish она своя.

        Список голосов, поле «Свой Fish ID», поле образца и подсказка зависят
        от модели, поэтому их нельзя привязывать к модели OpenRouter напрямую:
        после переключения с OpenRouter+HeyGen на прямой Fish интерфейс
        показывал голоса HeyGen и поле клонирования — у Fish его нет.
        """
        if self.backend_var.get() == "fish":
            return self.fish_model_var.get()
        if self.backend_var.get() == "reformboss":
            return self.reformboss_model_var.get()
        return self.openrouter_model_var.get()

    def _active_voice_family(self) -> str:
        """Семейство голосов для активного провайдера/модели: fish | heygen | reformboss."""
        backend = self.backend_var.get()
        if backend == "reformboss":
            return "reformboss"
        if backend == "openrouter" and _is_heygen_model(self._active_cloud_model()):
            return "heygen"
        return "fish"

    def _voice_options_for_family(self, family: str) -> list[str]:
        if family == "reformboss":
            return list(REFORMBOSS_VOICES_RU)
        if family == "heygen":
            return list(HEYGEN_VOICES_RU)
        return list(self.cloud_voice_values)

    def _snapshot_voice_by_family(self) -> dict[str, str]:
        snapshot = dict(self._voice_by_family)
        current = self.openrouter_voice_var.get().strip()
        if current and "custom" not in current.lower():
            snapshot[self._active_voice_family()] = current
        return snapshot

    def _cloud_hint_text(self) -> str:
        """Подсказка под облачными полями — зависит от выбранной модели."""
        backend = self.backend_var.get()
        if backend == "reformboss":
            return ("Reformboss (ElevenLabs): eleven-tts через OpenAI-совместимый API. "
                    "Выберите проверенный голос (1, 2, 5, 8, 10, Sarah) или введите свой ID ниже.")
        if _is_heygen_model(self._active_cloud_model()):
            return ("HeyGen: 10 штатных голосов или образец WAV/MP3 (клонирование; уходит в каждом "
                    "запросе, берутся первые 3 минуты записи). Голос и образец несовместимы.")
        if backend == "fish":
            return ("Fish Audio: выберите голос из списка, введите «Свой Fish ID» или укажите файл-образец WAV/MP3 "
                    "для быстрого клонирования через Fish API (загружается 1 раз, ID кэшируется).")
        return ("Голоса — Fish reference_id из URL fish.audio/m/<id>: выберите из списка или "
                "вставьте свой ID ниже. Клонирование по аудиофайлу доступно в прямом Fish Audio или HeyGen.")

    def _update_cloud_hint(self):
        label = getattr(self, "cloud_hint_label", None)
        if label is None:
            return
        try:
            hint = self._cloud_hint_text()
            if self.ref_audio_var.get().strip() and (self.backend_var.get() == "fish" or (self.backend_var.get() == "openrouter" and _is_heygen_model(self._active_cloud_model()))):
                hint = "⚠ Активен образец: выбранный голос будет заменён. " + hint
            label.configure(text=hint)
        except Exception:
            pass

    def _update_cloud_controls_state(self):
        """Поля, осмысленные только для части моделей: Fish ID / образец голоса.

        HeyGen: образец голоса или выбор из 10 голосов (поле ID скрыто).
        Fish Audio (прямой): список голосов каталога, поле ID ИЛИ образец голоса для клонирования.
        OpenRouter Fish: список голосов каталога или поле ID (образец скрыт).
        """
        backend = self.backend_var.get()
        is_cloud = is_cloud_backend(backend)
        family = self._active_voice_family()
        heygen = (family == "heygen")
        is_direct_fish = (backend == "fish")
        is_reformboss = (family == "reformboss")
        is_fish_voices = (family == "fish")
        # признак для фоновых потоков: список голосов сейчас принадлежит HeyGen
        self._heygen_selected = heygen

        show_custom_id = is_cloud and not heygen
        show_ref_audio = is_cloud and (heygen or is_direct_fish)
        show_fish_catalog = is_cloud and is_fish_voices

        if hasattr(self, "custom_voice_label"):
            if is_reformboss:
                self.custom_voice_label.configure(text="Свой голос/ID:")
                self.custom_voice_entry.configure(placeholder_text="Brian, George, Rachel или 20-значный Voice ID")
            else:
                self.custom_voice_label.configure(text="Свой Fish ID:")
                self.custom_voice_entry.configure(placeholder_text="32-симв. ID или fish.audio/m/<id>")

        for widget in (getattr(self, "custom_voice_label", None),
                       getattr(self, "custom_voice_entry", None)):
            if widget is not None:
                try:
                    widget.grid() if show_custom_id else widget.grid_remove()
                except Exception:
                    pass
        for widget in (getattr(self, "ref_audio_label", None),
                       getattr(self, "ref_audio_entry", None),
                       getattr(self, "ref_audio_button", None),
                       getattr(self, "ref_audio_clear", None)):
            if widget is not None:
                try:
                    widget.grid() if show_ref_audio else widget.grid_remove()
                except Exception:
                    pass
        for widget in (getattr(self, "fish_catalog_button", None),
                       getattr(self, "fish_voices_button", None)):
            if widget is not None:
                try:
                    widget.show() if show_fish_catalog else widget.hide()
                except Exception:
                    pass
        for widget, enabled in (
                (getattr(self, "ref_audio_entry", None), show_ref_audio),
                (getattr(self, "ref_audio_button", None), show_ref_audio),
                (getattr(self, "custom_voice_entry", None), show_custom_id),
        ):
            if widget is None:
                continue
            try:
                widget.configure(state="normal" if enabled else "disabled")
            except Exception:
                pass

    def on_cloud_model_change(self, value=None, log: bool = True):
        """Смена провайдера/модели: свой список голосов, память голоса по семейству и потолок чанка."""
        prev_family = getattr(self, "_current_voice_family", "fish")
        prev_voice = self.openrouter_voice_var.get().strip()
        if prev_voice and "custom" not in prev_voice.lower():
            prev_options = self._voice_options_for_family(prev_family)
            if prev_voice in prev_options or (
                prev_family == "fish"
                and prev_voice not in HEYGEN_VOICES_RU
                and prev_voice not in REFORMBOSS_VOICES_RU
            ):
                self._voice_by_family[prev_family] = prev_voice

        family = self._active_voice_family()
        self._current_voice_family = family
        heygen = (family == "heygen")
        options = self._voice_options_for_family(family)
        try:
            self.cloud_voice_combo.configure(values=options)
        except Exception:
            pass
        cur = self.openrouter_voice_var.get()
        if cur not in options:
            saved = self._voice_by_family.get(family, "")
            if saved in options or (
                family == "fish"
                and saved
                and saved not in HEYGEN_VOICES_RU
                and saved not in REFORMBOSS_VOICES_RU
            ):
                self.openrouter_voice_var.set(saved)
            else:
                self.openrouter_voice_var.set(options[0])
        # HeyGen принимает до 5000 символов, у Fish оставляем прежний потолок ползунка
        try:
            self.cloud_chars_slider.configure(
                to=HEYGEN_CHUNK_SLIDER_MAX if heygen else CLOUD_CHUNK_SLIDER_MAX,
                number_of_steps=42 if heygen else 22)
        except Exception:
            pass
        self._update_cloud_hint()
        self._update_cloud_controls_state()
        if log:
            if self.backend_var.get() == "fish":
                self.log_queue.put((f"ℹ Модель Fish: {self.fish_model_var.get()}\n", "stdout"))
            else:
                title = OPENROUTER_MODEL_TITLES.get(self.openrouter_model_var.get(), "")
                self.log_queue.put((f"ℹ Модель OpenRouter: {self.openrouter_model_var.get()}"
                                    f"{' — ' + title if title else ''}\n", "stdout"))

    def select_ref_audio(self):
        """Выбор файла-образца голоса для клонирования."""
        current = self.ref_audio_var.get().strip()
        initial_dir = os.path.dirname(current) if current else ROOT_DIRECTORY
        if not os.path.isdir(initial_dir):
            initial_dir = ROOT_DIRECTORY
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Образец голоса (WAV или MP3 с чистой речью)",
            initial_dir,
            "Аудио (*.wav *.mp3);;Все файлы (*.*)",
        )
        if path:
            self.ref_audio_var.set(path)
            self.log_queue.put((f"ℹ Образец голоса: {os.path.basename(path)}\n", "stdout"))

    def refresh_cloud_limits(self):
        # H1: значения tkinter читаем в UI-потоке, ДО запуска фонового потока.
        # Иначе обращение к Variable из другого потока даёт
        # «main thread is not in main loop».
        backend = self.backend_var.get()
        key = self.openrouter_key_var.get().strip() or _secret_value("OPENROUTER_API_KEY")

        def _do():
            try:
                if backend == "fish":
                    # у Fish нет эндпоинта лимитов; показываем статичную справку
                    self.ui_set_var(self.cloud_limit_var, "Лимиты Fish: 5 одновременных запросов, кредит контролирует API")
                    return
                if backend == "reformboss":
                    self.ui_set_var(self.cloud_limit_var, "Reformboss: eleven-tts (MP3 128kbps), ~1-2с/чанк")
                    return
                import openrouter_tts
                if not key:
                    self.ui_set_var(self.cloud_limit_var, "Лимиты: ключ не задан")
                    return
                info = openrouter_tts.check_key(key, timeout=8)
                disp = openrouter_tts.format_limit_display(info)
                self.ui_set_var(self.cloud_limit_var, disp)
                self.log_queue.put((f"ℹ Лимиты обновлены: {disp}\n", "stdout"))
            except Exception as e:
                self.ui_set_var(self.cloud_limit_var, f"Лимиты: ошибка {e}")
                self.log_queue.put((f"⚠ Лимиты: {e}\n", "stderr"))
        threading.Thread(target=_do, daemon=True).start()

    def check_openrouter_key(self):
        backend = self.backend_var.get()
        if backend == "fish":
            self._check_fish_key()
            return
        if backend == "reformboss":
            self._check_reformboss_key()
            return
        key = self.openrouter_key_var.get().strip() or _secret_value("OPENROUTER_API_KEY")
        if not key:
            QMessageBox.warning(self, "Ключ", "OPENROUTER_API_KEY не задан.\nУстановите env переменную или введите в поле.")
            return
        # Сетевой вызов в фоне, чтобы не замораживать GUI (Н13)
        self.check_key_button.configure(state="disabled")
        self.cloud_limit_var.set("проверка ключа...")

        def _do():
            try:
                import openrouter_tts
                info = openrouter_tts.check_key(key)
                data = info.get("data", info)
                disp = openrouter_tts.format_limit_display(info)
                self.ui_set_var(self.cloud_limit_var, disp)
                self.log_queue.put((f"✅ OpenRouter ключ OK (остаток: {data.get('limit_remaining', '?')}) | {disp}\n", "stdout"))
                self.ui_msgbox("info", "Ключ OK",
                               f"Ключ валиден.\nLabel: {data.get('label', '')}\n"
                               f"Остаток лимита: {data.get('limit_remaining', '?')}\n"
                               f"Использовано сегодня: {data.get('usage_daily', '?')}\n{disp}")
            except Exception as e:
                self.ui_set_var(self.cloud_limit_var, f"Лимиты: ошибка {e}")
                self.log_queue.put((f"❌ Проверка ключа: {e}\n", "stderr"))
                self.ui_msgbox("error", "Ключ", f"Ошибка проверки ключа:\n{e}")
            finally:
                self.ui_queue.put(("btn_state", self.check_key_button, "normal"))
        threading.Thread(target=_do, daemon=True).start()

    def _check_fish_key(self):
        """Проверка ключа Fish Audio: мини-синтез на бесплатной модели (GET /model публичный)."""
        self.check_key_button.configure(state="disabled")
        self.cloud_limit_var.set("проверка ключа Fish...")
        # H1: читаем поле ключа в UI-потоке (не из фонового).
        raw = self.openrouter_key_var.get().strip()
        if raw.startswith("sk-or-"):
            raw = ""  # ключ OpenRouter в поле — для Fish не годится, берём из окружения

        def _do():
            try:
                import fish_tts
                info = fish_tts.check_key(api_key=raw or None, timeout=30)
                disp = f"Fish: ключ OK (проверочный синтез {info.get('bytes', '?')} байт), лимит 5 паралл."
                self.ui_set_var(self.cloud_limit_var, disp)
                self.log_queue.put(("✅ Fish Audio ключ OK: проверочный синтез прошёл\n", "stdout"))
                self.ui_msgbox("info", "Ключ Fish OK",
                               "Ключ Fish Audio валиден (проверочный синтез на s2.1-pro-free прошёл).\n"
                               "Бесплатна только модель s2.1-pro-free.\n"
                               "s2.1-pro / s2-pro / drama-3 требуют API-кредит\n"
                               "(пополнение: fish.audio/app/developers).")
            except Exception as e:
                self.ui_set_var(self.cloud_limit_var, f"Fish: ошибка {e}")
                self.log_queue.put((f"❌ Проверка ключа Fish: {e}\n", "stderr"))
                self.ui_msgbox("error", "Ключ Fish", f"Ошибка проверки ключа Fish:\n{e}")
            finally:
                self.ui_queue.put(("btn_state", self.check_key_button, "normal"))
        threading.Thread(target=_do, daemon=True).start()

    def _check_reformboss_key(self):
        """Проверка ключа Reformboss / ElevenLabs через GET /v1/models."""
        self.check_key_button.configure(state="disabled")
        self.cloud_limit_var.set("проверка ключа Reformboss...")
        raw = self.openrouter_key_var.get().strip()

        def _do():
            try:
                import reformboss_tts
                info = reformboss_tts.check_key(api_key=raw or None, timeout=15)
                has_eleven_str = "найдена" if info.get("has_eleven_tts") else "не найдена"
                disp = f"Reformboss: ключ OK ({info.get('models_count', 0)} моделей, eleven-tts {has_eleven_str})"
                self.ui_set_var(self.cloud_limit_var, disp)
                self.log_queue.put((f"✅ Reformboss ключ OK: {disp}\n", "stdout"))
                self.ui_msgbox("info", "Ключ Reformboss OK",
                               f"Ключ Reformboss валиден.\nВсего моделей в каталоге: {info.get('models_count')}\n"
                               f"Модель eleven-tts: {'доступна' if info.get('has_eleven_tts') else 'нет в списке'}\n"
                               f"Формат ответа: MP3 128kbps (MPEG ADTS)")
            except Exception as e:
                self.ui_set_var(self.cloud_limit_var, f"Reformboss: ошибка {e}")
                self.log_queue.put((f"❌ Проверка ключа Reformboss: {e}\n", "stderr"))
                self.ui_msgbox("error", "Ключ Reformboss", f"Ошибка проверки ключа Reformboss:\n{e}")
            finally:
                self.ui_queue.put(("btn_state", self.check_key_button, "normal"))
        threading.Thread(target=_do, daemon=True).start()

    def _merge_cloud_voices(self, new_voices: list[str]) -> int:
        """Обновляет список голосов Fish (официальные вверху, дедуп по hex-ID).

        Возвращает число добавленных ID. Комбобокс обновляется только при активном семействе Fish.
        """
        lock = getattr(self, "_voices_lock", None)
        if lock is None:
            lock = threading.Lock()
            self._voices_lock = lock
        with lock:
            current = list(self.cloud_voice_values)
            old_keys = {_extract_hex_voice_key(v) for v in current}
            merged = _build_fish_voice_list(current + list(new_voices))
            new_keys = {_extract_hex_voice_key(v) for v in merged}
            added = len(new_keys - old_keys)
            changed = (merged != current)
            self.cloud_voice_values = merged
            snapshot = list(merged)
        # Проверка _active_voice_family() выполняется в главном Qt-потоке внутри _process_ui_queue
        if changed and hasattr(self, "cloud_voice_combo"):
            self.ui_queue.put(("combo_values", self.cloud_voice_combo, snapshot))
        return added

    def load_fish_voices_ru(self, force: bool = False):
        """Загрузка русских голосов каталога Fish в выпадающий список.

        Порядок: кэш fish_voices_ru.json → GET /model?language=ru (официальные + топ по task_count).
        Вызывается в фоне; обновление UI — через ui_queue.
        """
        def _do():
            try:
                import json as _json
                import time as _time
                if not force and os.path.isfile(FISH_VOICES_CACHE):
                    try:
                        with open(FISH_VOICES_CACHE, encoding="utf-8") as f:
                            data = _json.load(f)
                        voices = data.get("voices", [])
                        if voices:
                            n = self._merge_cloud_voices(voices)
                            self.log_queue.put((f"ℹ Голоса Fish (RU): +{n} из кэша, всего {len(self.cloud_voice_values)}\n", "stdout"))
                            return
                    except Exception as e:
                        self.log_queue.put((f"⚠ Кэш голосов Fish повреждён: {e}\n", "stderr"))
                import fish_tts
                voices = fish_tts.fetch_russian_voices(pages=3)
                if not voices:
                    self.log_queue.put(("⚠ Голоса Fish (RU): каталог вернул пустой список\n", "stderr"))
                    return
                n = self._merge_cloud_voices(voices)
                try:
                    with open(FISH_VOICES_CACHE, "w", encoding="utf-8") as f:
                        _json.dump({"version": 2, "date": _time.strftime("%Y-%m-%d %H:%M"), "voices": voices},
                                   f, ensure_ascii=False)
                except OSError as e:
                    self.log_queue.put((f"⚠ Кэш голосов не сохранён: {e}\n", "stderr"))
                self.log_queue.put((f"✅ Голоса Fish (RU): получено {len(voices)}, новых в списке {n}, всего {len(self.cloud_voice_values)}\n", "stdout"))
                self.ui_set_var(self.cloud_limit_var, f"Голоса Fish (RU): +{n}, всего {len(self.cloud_voice_values)}")
            except Exception as e:
                self.log_queue.put((f"❌ Загрузка голосов Fish: {sanitize_secrets(str(e))}\n", "stderr"))
        threading.Thread(target=_do, daemon=True).start()

    def create_widgets(self):
        """Компактная адаптивная компоновка TerraTTS Studio на PySide6 с QSplitter для лога."""
        self._main_splitter = QSplitter(Qt.Orientation.Vertical, self)
        self._main_splitter.setChildrenCollapsible(False)
        self._main_splitter.setHandleWidth(8)
        self.setCentralWidget(self._main_splitter)

        self._content = ui.ScrollArea(self._main_splitter)
        self._main_splitter.addWidget(self._content)

        self._body_layout = QGridLayout(self._content.body)
        self._body_layout.setContentsMargins(ui.SPACE_LG, 8, ui.SPACE_LG, 10)
        self._body_layout.setHorizontalSpacing(10)
        self._body_layout.setVerticalSpacing(8)
        self._body_layout.setColumnStretch(0, 1)

        # ------------------------------- Шапка -------------------------------
        header_w = ui.make_transparent(QWidget(self._content.body))
        header = QHBoxLayout(header_w)
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(10)
        header.addWidget(ui.icon_label(header_w, "waveform", 24, ui.PRIMARY))
        header.addWidget(ui.Label(header_w, text="TerraTTS Studio",
                                  text_font=ui.font(18, "bold"), text_color=ui.TEXT_PRIMARY))
        header.addWidget(ui.Label(header_w, text="Синтез речи • MP3/WAV • Local ONNX & Cloud",
                                  text_font=ui.font(12), text_color=ui.TEXT_SECONDARY))
        header.addStretch(1)
        self._body_layout.addWidget(header_w, 0, 0)

        # ------------------------------ Бэкенд ------------------------------
        self._backend_card = ui.Card(self._content.body, "Бэкенд", "database")
        self._backend_grid = QGridLayout(self._backend_card.body)
        self._backend_grid.setContentsMargins(0, 0, 0, 0)
        self._backend_grid.setHorizontalSpacing(8)
        self._backend_grid.setVerticalSpacing(8)
        self._backend_cards = {}
        self._backend_order = ("local", "openrouter", "fish", "reformboss")
        for value, title, icon_name in (
                ("local", "Локальный ONNX (TeraTTS)", "monitor"),
                ("openrouter", "OpenRouter (Fish / HeyGen)", "cloud"),
                ("fish", "Fish Audio (прямой)", "waveform"),
                ("reformboss", "Reformboss (ElevenLabs)", "audio"),
        ):
            card = ui.RadioCard(self._backend_card.body, title, icon_name, self.backend_var, value,
                                command=self.on_backend_change, style="outline")
            self._backend_cards[value] = card
        self._relayout_backend_cards()
        self._body_layout.addWidget(self._backend_card, 1, 0)

        # ----------------------- Источник + Режим обработки -----------------------
        self._source_card, source_grid = ui.inline_card(self._content.body, "Источник", "file_text")
        mode_box = ui.make_transparent(QWidget(self._source_card))
        mode_layout = QHBoxLayout(mode_box)
        mode_layout.setContentsMargins(0, 0, 6, 0)
        mode_layout.setSpacing(6)
        self._mode_cards = {}
        for value, title, icon_name, w in (
                ("single", "Файл", "file_text", 92),
                ("batch", "Папка", "folder", 98),
        ):
            card = ui.RadioCard(mode_box, title, icon_name, self.processing_mode, value,
                                command=self.on_mode_change, style="filled", height=ui.CONTROL_HEIGHT)
            card.setFixedWidth(w)
            mode_layout.addWidget(card)
            self._mode_cards[value] = card
        source_grid.addWidget(mode_box, 0, 2)
        source_grid.setColumnStretch(2, 0)
        source_grid.setColumnStretch(3, 1)

        self.source_entry = ui.LineEdit(
            self._source_card,
            textvariable=self.source_path,
            placeholder_text="Выберите файл (TXT, FB2, EPUB, DOCX, MD…) или папку…",
        )
        source_grid.addWidget(self.source_entry, 0, 3)
        self.browse_button = ui.primary_button(
            self._source_card,
            "Выбрать файл...",
            self.select_source,
            width=145,
            height=ui.CONTROL_HEIGHT,
            icon_name="folder_open",
        )
        source_grid.addWidget(self.browse_button, 0, 4)
        self._body_layout.addWidget(self._source_card, 2, 0)

        # --------------- Локальные настройки (Голос + Параметры ONNX) ---------------
        self._local_card = ui.Card(self._content.body, "Локальный синтез: голос и параметры", "sliders",
                                   header_extra=self._build_threads_hint)
        local_grid = QGridLayout(self._local_card.body)
        local_grid.setContentsMargins(0, 0, 0, 0)
        local_grid.setHorizontalSpacing(10)
        local_grid.setVerticalSpacing(8)
        local_grid.setColumnStretch(1, 1)
        local_grid.setColumnStretch(3, 1)
        local_grid.setColumnStretch(5, 1)

        local_grid.addWidget(ui.Label(self._local_card.body, text="Голос:",
                                      text_font=ui.font(13, "bold"), text_color=ui.TEXT_SECONDARY), 0, 0)
        voices = self.get_voice_styles()
        self.speaker_combo = ui.combo(self._local_card.body, self.selected_speaker_name,
                                      voices if voices else ["Нет голосов"], width=150)
        local_grid.addWidget(self.speaker_combo, 0, 1)

        local_grid.addWidget(ui.Label(self._local_card.body, text="Язык:",
                                      text_font=ui.font(13, "bold"), text_color=ui.TEXT_SECONDARY), 0, 2)
        self.lang_combo = ui.combo(self._local_card.body, self.lang_var, list(LANGUAGES.keys()), width=140)
        local_grid.addWidget(self.lang_combo, 0, 3)

        local_grid.addWidget(ui.Label(self._local_card.body, text="Модель:",
                                      text_font=ui.font(13, "bold"), text_color=ui.TEXT_SECONDARY), 0, 4)
        self.model_combo = ui.combo(self._local_card.body, self.model_name_var,
                                    ["distilled", "teacher"], width=130, state="readonly")
        local_grid.addWidget(self.model_combo, 0, 5)

        local_grid.addWidget(ui.Label(self._local_card.body, text="Seed:",
                                      text_font=ui.font(13, "bold"), text_color=ui.TEXT_SECONDARY), 0, 6)
        self.seed_entry = ui.LineEdit(self._local_card.body, textvariable=self.seed_var, width=80)
        local_grid.addWidget(self.seed_entry, 0, 7)

        local_grid.addWidget(ui.checkbox(self._local_card.body, "Автоязык по чанку",
                                         self.auto_lang_var), 0, 8)

        local_grid.addWidget(ui.Label(self._local_card.body, text="Скорость:",
                                      text_font=ui.font(13, "bold"), text_color=ui.TEXT_SECONDARY), 1, 0)
        speed_box = ui.make_transparent(QWidget(self._local_card.body))
        speed_row = QHBoxLayout(speed_box)
        speed_row.setContentsMargins(0, 0, 0, 0)
        speed_row.setSpacing(6)
        self.speed_slider = ui.Slider(speed_box, from_=0.7, to=2.0, number_of_steps=26,
                                      variable=self.speed_var, command=self.on_speed_change)
        self.speed_label = ui.value_box(speed_box, text=f"{self.speed_var.get():.2f}", width=58)
        speed_row.addWidget(self.speed_slider, 1)
        speed_row.addWidget(self.speed_label)
        local_grid.addWidget(speed_box, 1, 1)

        self.guidance_title_label = ui.Label(self._local_card.body, text="Guidance:",
                                             text_font=ui.font(13, "bold"), text_color=ui.TEXT_SECONDARY)
        local_grid.addWidget(self.guidance_title_label, 1, 2)
        guid_box = ui.make_transparent(QWidget(self._local_card.body))
        guid_row = QHBoxLayout(guid_box)
        guid_row.setContentsMargins(0, 0, 0, 0)
        guid_row.setSpacing(6)
        self.guidance_slider = ui.Slider(guid_box, from_=1.0, to=10.0, number_of_steps=18,
                                         variable=self.guidance_var, command=self.on_guidance_change)
        self.guidance_label = ui.value_box(guid_box, text=f"{self.guidance_var.get():.1f}", width=52)
        guid_row.addWidget(self.guidance_slider, 1)
        guid_row.addWidget(self.guidance_label)
        local_grid.addWidget(guid_box, 1, 3)

        local_grid.addWidget(ui.Label(self._local_card.body, text="Потоки:",
                                      text_font=ui.font(13, "bold"), text_color=ui.TEXT_SECONDARY), 1, 4)
        thr_box = ui.make_transparent(QWidget(self._local_card.body))
        thr_row = QHBoxLayout(thr_box)
        thr_row.setContentsMargins(0, 0, 0, 0)
        thr_row.setSpacing(6)
        self.threads_slider = ui.Slider(thr_box, from_=1, to=2, number_of_steps=1,
                                        variable=self.max_workers_var)
        self.threads_label = ui.value_box(thr_box, textvariable=self.max_workers_var, width=48)
        thr_row.addWidget(self.threads_slider, 1)
        thr_row.addWidget(self.threads_label)
        local_grid.addWidget(thr_box, 1, 5)

        local_grid.addWidget(ui.Label(self._local_card.body, text="Устройство:",
                                      text_font=ui.font(13, "bold"), text_color=ui.TEXT_SECONDARY), 1, 6)
        self.device_combo = ui.combo(
            self._local_card.body,
            self.device_label_var,
            list(DEVICE_MODE_TO_LABEL.values()),
            width=150,
            state="readonly",
        )
        local_grid.addWidget(self.device_combo, 1, 7)

        self.ru_stress_switch = ui.toggle(self._local_card.body, "Автоударения (RUAccent)", self.ru_stress_var)
        local_grid.addWidget(self.ru_stress_switch, 1, 8)
        self._body_layout.addWidget(self._local_card, 3, 0)

        # --------------- Облачные настройки (во всю ширину) ---------------
        self._cloud_card = ui.Card(self._content.body, "Облачный голос и доступ", "cloud",
                                   header_extra=self._build_cloud_threads_hint)
        cloud_grid = QGridLayout(self._cloud_card.body)
        cloud_grid.setContentsMargins(0, 0, 0, 0)
        cloud_grid.setHorizontalSpacing(10)
        cloud_grid.setVerticalSpacing(8)
        cloud_grid.setColumnStretch(1, 2)
        cloud_grid.setColumnStretch(3, 1)
        cloud_grid.setColumnStretch(5, 1)

        cloud_grid.addWidget(ui.Label(self._cloud_card.body, text="Голос:",
                                      text_font=ui.font(13, "bold"), text_color=ui.TEXT_SECONDARY), 0, 0)
        self.cloud_voice_combo = ui.combo(self._cloud_card.body, self.openrouter_voice_var,
                                          self.cloud_voice_values, width=220,
                                          command=self.on_cloud_voice_change)
        cloud_grid.addWidget(self.cloud_voice_combo, 0, 1)

        cloud_grid.addWidget(ui.Label(self._cloud_card.body, text="Модель:",
                                      text_font=ui.font(13, "bold"), text_color=ui.TEXT_SECONDARY), 0, 2)
        self.openrouter_model_combo = ui.combo(self._cloud_card.body, self.openrouter_model_var,
                                               OPENROUTER_MODELS, width=210, state="readonly",
                                               command=self.on_cloud_model_change)
        cloud_grid.addWidget(self.openrouter_model_combo, 0, 3)
        self.fish_model_combo = ui.combo(self._cloud_card.body, self.fish_model_var,
                                         FISH_MODELS, width=210, state="readonly")
        cloud_grid.addWidget(self.fish_model_combo, 0, 3)
        self.fish_model_combo.hide()
        self.reformboss_model_combo = ui.combo(self._cloud_card.body, self.reformboss_model_var,
                                               REFORMBOSS_MODELS, width=210, state="readonly")
        cloud_grid.addWidget(self.reformboss_model_combo, 0, 3)
        self.reformboss_model_combo.hide()

        cloud_grid.addWidget(ui.Label(self._cloud_card.body, text="Чанк:",
                                      text_font=ui.font(13, "bold"), text_color=ui.TEXT_SECONDARY), 0, 4)
        chunk_box = ui.make_transparent(QWidget(self._cloud_card.body))
        chunk_row = QHBoxLayout(chunk_box)
        chunk_row.setContentsMargins(0, 0, 0, 0)
        chunk_row.setSpacing(6)
        self.cloud_chars_slider = ui.Slider(chunk_box, from_=800, to=3000,
                                            number_of_steps=22, variable=self.cloud_chars_var)
        self.cloud_chars_label = ui.value_box(chunk_box, textvariable=self.cloud_chars_var, width=58)
        chunk_row.addWidget(self.cloud_chars_slider, 1)
        chunk_row.addWidget(self.cloud_chars_label)
        cloud_grid.addWidget(chunk_box, 0, 5)

        cloud_grid.addWidget(ui.Label(self._cloud_card.body, text="Потоки:",
                                      text_font=ui.font(13, "bold"), text_color=ui.TEXT_SECONDARY), 0, 6)
        cthr_box = ui.make_transparent(QWidget(self._cloud_card.body))
        cthr_row = QHBoxLayout(cthr_box)
        cthr_row.setContentsMargins(0, 0, 0, 0)
        cthr_row.setSpacing(6)
        self.cloud_threads_slider = ui.Slider(cthr_box, from_=1, to=12, number_of_steps=11,
                                              variable=self.max_workers_var, width=100)
        self.cloud_threads_label = ui.value_box(cthr_box, textvariable=self.max_workers_var, width=44)
        cthr_row.addWidget(self.cloud_threads_slider, 1)
        cthr_row.addWidget(self.cloud_threads_label)
        cloud_grid.addWidget(cthr_box, 0, 7)

        cloud_grid.addWidget(ui.Label(self._cloud_card.body, text="API ключ:",
                                      text_font=ui.font(13, "bold"), text_color=ui.TEXT_SECONDARY), 1, 0)
        self.openrouter_key_entry = ui.LineEdit(self._cloud_card.body,
                                                textvariable=self.openrouter_key_var, show="•")
        cloud_grid.addWidget(self.openrouter_key_entry, 1, 1)
        self._key_guard = False
        self.openrouter_key_var.trace_add("write", self._on_key_var_changed)
        self.key_source_label = ui.Label(self._cloud_card.body, text="",
                                         text_font=ui.font(11), text_color=ui.TEXT_MUTED)
        key_box = QWidget(self._cloud_card.body)
        key_layout = QHBoxLayout(key_box)
        key_layout.setContentsMargins(0, 0, 0, 0)
        key_layout.addWidget(self.key_source_label)
        self.key_eye_button = ui.secondary_button(key_box, "👁", self._toggle_key_visibility, width=40)
        self.key_eye_button.setToolTip("Показать/скрыть введённый вручную ключ")
        key_layout.addWidget(self.key_eye_button)
        cloud_grid.addWidget(key_box, 1, 2)
        self.check_key_button = ui.secondary_button(self._cloud_card.body, "Проверить ключ",
                                                    self.check_openrouter_key, width=165,
                                                    icon_name="shield")
        cloud_grid.addWidget(self.check_key_button, 1, 3)

        self.custom_voice_label = ui.Label(self._cloud_card.body, text="Свой Fish ID:",
                                           text_font=ui.font(13, "bold"), text_color=ui.TEXT_SECONDARY)
        cloud_grid.addWidget(self.custom_voice_label, 1, 4)
        self.custom_voice_entry = ui.LineEdit(
            self._cloud_card.body,
            textvariable=self.custom_voice_id_var,
            placeholder_text="32-симв. ID или fish.audio/m/<id>",
        )
        cloud_grid.addWidget(self.custom_voice_entry, 1, 5, 1, 3)

        self.ref_audio_label = ui.Label(self._cloud_card.body, text="Образец голоса:",
                                        text_font=ui.font(13, "bold"), text_color=ui.TEXT_SECONDARY)
        cloud_grid.addWidget(self.ref_audio_label, 2, 0)
        self.ref_audio_entry = ui.LineEdit(
            self._cloud_card.body,
            textvariable=self.ref_audio_var,
            placeholder_text="WAV/MP3 с чистой речью — тогда голос клонируется из него",
        )
        cloud_grid.addWidget(self.ref_audio_entry, 2, 1, 1, 6)
        self.ref_audio_button = ui.secondary_button(self._cloud_card.body, "Выбрать...",
                                                    self.select_ref_audio, width=130,
                                                    icon_name="folder_open")
        cloud_grid.addWidget(self.ref_audio_button, 2, 7)
        self.ref_audio_clear = ui.secondary_button(self._cloud_card.body, "✕", lambda: self.ref_audio_var.set(""), width=38)
        cloud_grid.addWidget(self.ref_audio_clear, 2, 8)
        self.ref_audio_clear.setToolTip("Очистить образец; он имеет приоритет над выбранным голосом")

        self.cloud_hint_label = ui.Label(self._cloud_card.body, text=self._cloud_hint_text(),
                                         text_font=ui.font(11), text_color=ui.TEXT_MUTED)
        self.cloud_hint_label.setWordWrap(True)
        cloud_grid.addWidget(self.cloud_hint_label, 3, 0, 1, 8)
        self.ref_audio_var.trace_add("write", lambda *_: self._update_cloud_hint())

        limit_row = QHBoxLayout()
        limit_row.setContentsMargins(0, 0, 0, 0)
        limit_row.setSpacing(8)
        self.cloud_limit_label = ui.Label(self._cloud_card.body, textvariable=self.cloud_limit_var,
                                          text_font=ui.font(11), text_color=ui.TEXT_MUTED)
        limit_row.addWidget(self.cloud_limit_label, 1)
        limit_row.addWidget(ui.secondary_button(self._cloud_card.body, "Обновить",
                                                self.refresh_cloud_limits, width=120, icon_name="refresh"))
        self.fish_catalog_button = ui.secondary_button(self._cloud_card.body, "Каталог голосов",
                                                       self.open_voice_library, width=165, icon_name="external_link")
        limit_row.addWidget(self.fish_catalog_button)
        self.fish_voices_button = ui.primary_button(self._cloud_card.body, "Русские голоса Fish (RU)",
                                                    lambda: self.load_fish_voices_ru(force=True),
                                                    width=215, height=ui.CONTROL_HEIGHT, icon_name="headphones")
        limit_row.addWidget(self.fish_voices_button)
        cloud_grid.addLayout(limit_row, 4, 0, 1, 8)
        self._body_layout.addWidget(self._cloud_card, 3, 0)

        # ------------------- Папки (в одну строку на широком экране) -------------------
        self._folders_card = ui.Card(self._content.body, "", "")
        folders_grid = QGridLayout(self._folders_card.body)
        folders_grid.setContentsMargins(0, 0, 0, 0)
        folders_grid.setHorizontalSpacing(10)
        folders_grid.setColumnStretch(1, 1)
        folders_grid.setColumnStretch(4, 1)

        folders_grid.addWidget(ui.Label(self._folders_card.body, text="Папка результата:",
                                        text_font=ui.font(13, "bold"), text_color=ui.TEXT_SECONDARY), 0, 0)
        self.output_entry = ui.LineEdit(self._folders_card.body, textvariable=self.output_dir_path)
        folders_grid.addWidget(self.output_entry, 0, 1)
        folders_grid.addWidget(ui.secondary_button(self._folders_card.body, "Обзор...",
                                                   self.select_output_dir, width=105,
                                                   icon_name="folder_open"), 0, 2)

        folders_grid.addWidget(ui.Label(self._folders_card.body, text="Временная папка:",
                                        text_font=ui.font(13, "bold"), text_color=ui.TEXT_SECONDARY), 0, 3)
        self.temp_entry = ui.LineEdit(self._folders_card.body, textvariable=self.temp_dir_path)
        folders_grid.addWidget(self.temp_entry, 0, 4)
        folders_grid.addWidget(ui.secondary_button(self._folders_card.body, "Обзор...",
                                                   self.select_temp_dir, width=105,
                                                   icon_name="folder_open"), 0, 5)
        folders_grid.addWidget(ui.secondary_button(self._folders_card.body, "Открыть", self._open_output, width=90), 0, 6)
        options_box = QWidget(self._folders_card.body)
        options_layout = QHBoxLayout(options_box)
        options_layout.setContentsMargins(0, 0, 0, 0)
        options_layout.addWidget(ui.checkbox(options_box, "Loudnorm", self.loudnorm_var))
        options_layout.addWidget(ui.checkbox(options_box, "Demagog-RS", self.demagog_var))
        options_layout.addStretch(1)
        folders_grid.addWidget(options_box, 1, 0, 1, 7)
        self._body_layout.addWidget(self._folders_card, 4, 0)

        # ------------------- Формат результата + Кнопки в одну строку -------------------
        self._actions_frame = ui.make_transparent(QWidget(self._content.body))
        actions_layout = QHBoxLayout(self._actions_frame)
        actions_layout.setContentsMargins(0, 0, 0, 0)
        actions_layout.setSpacing(8)

        format_card = QFrame(self._actions_frame)
        format_card.setObjectName("Card")
        format_card.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        fmt_layout = QHBoxLayout(format_card)
        fmt_layout.setContentsMargins(10, 4, 10, 4)
        fmt_layout.setSpacing(8)
        self.wav_checkbox = ui.checkbox(format_card, "WAV", self.use_wav_var, command=self.on_format_change)
        fmt_layout.addWidget(self.wav_checkbox)
        fmt_layout.addWidget(ui.Label(format_card, text="MP3:",
                                      text_font=ui.font(13, "bold"), text_color=ui.TEXT_SECONDARY))
        self.mp3_preset_combo = ui.combo(
            format_card,
            self.mp3_preset_var,
            ["-V0 (Максимальное)", "-V2 (Высокое)", "-V4 (Среднее)", "192k", "128k"],
            width=166,
        )
        fmt_layout.addWidget(self.mp3_preset_combo)
        fmt_layout.addWidget(ui.Label(format_card, text="Сноски:",
                                      text_font=ui.font(13, "bold"), text_color=ui.TEXT_SECONDARY))
        self.footnote_combo = ui.combo(
            format_card,
            self.footnote_label_var,
            list(FOOTNOTE_LABEL_TO_MODE.keys()),
            width=168,
            state="readonly",
        )
        fmt_layout.addWidget(self.footnote_combo)
        self.dictionary_button = ui.secondary_button(
            format_card,
            self._dictionary_button_text(),
            self.open_dictionary_dialog,
            width=112,
            icon_name="file_text",
        )
        fmt_layout.addWidget(self.dictionary_button)
        actions_layout.addWidget(format_card)

        self.save_settings_button = ui.secondary_button(self._actions_frame, "",
                                                        self._manual_save_and_notify,
                                                        width=46, height=ui.BUTTON_PRIMARY_HEIGHT,
                                                        icon_name="save")
        self.preview_button = ui.secondary_button(self._actions_frame, "▶ Прослушать", self._preview_voice, width=130)
        actions_layout.addWidget(self.preview_button)
        actions_layout.addWidget(self.save_settings_button)
        self.start_button = ui.primary_button(self._actions_frame, "Начать синтез",
                                              self.start_synthesis_thread,
                                              height=ui.BUTTON_PRIMARY_HEIGHT, icon_name="play")
        actions_layout.addWidget(self.start_button, 1)
        self.stop_button = ui.danger_button(self._actions_frame, "Остановить",
                                            self.request_stop, width=134)
        self.stop_button.configure(state="disabled")
        actions_layout.addWidget(self.stop_button)
        self._body_layout.setRowStretch(5, 1)

        # Нижняя панель QSplitter: всегда видимые кнопки действий + растягиваемый лог
        self._bottom_panel = ui.make_transparent(QWidget(self._main_splitter))
        bottom_layout = QVBoxLayout(self._bottom_panel)
        bottom_layout.setContentsMargins(ui.SPACE_LG, 0, ui.SPACE_LG, 10)
        bottom_layout.setSpacing(8)
        self._actions_frame.setParent(self._bottom_panel)
        bottom_layout.addWidget(self._actions_frame)

        # --------------------------- Лог выполнения ---------------------------
        self._log_card = QFrame(self._bottom_panel)
        self._log_card.setObjectName("Card")
        self._log_card.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self._log_card.setMinimumHeight(130)
        log_layout = QVBoxLayout(self._log_card)
        log_layout.setContentsMargins(ui.SPACE_MD, 10, ui.SPACE_MD, 10)
        log_layout.setSpacing(6)

        log_head = QHBoxLayout()
        log_head.setSpacing(10)
        log_head.addWidget(ui.icon_label(self._log_card, "file_text", 18, ui.PRIMARY))
        log_head.addWidget(ui.Label(self._log_card, text="Лог выполнения",
                                    text_font=ui.font(14, "bold"), text_color=ui.TEXT_PRIMARY))
        self.progress_bar = ui.ProgressBar(self._log_card)
        self._set_progress(0)
        log_head.addWidget(self.progress_bar, 1)
        self.progress_percent_label = ui.Label(self._log_card, text="0%",
                                               text_font=ui.font(12, "bold"),
                                               text_color=ui.TEXT_SECONDARY, width=46, anchor="e")
        log_head.addWidget(self.progress_percent_label)
        log_layout.addLayout(log_head)

        self.status_label = ui.Label(self._log_card, text="", text_font=ui.font(11),
                                     text_color=ui.TEXT_SECONDARY)
        log_layout.addWidget(self.status_label)

        self.log_textbox = ui.LogTextEdit(self._log_card)
        log_layout.addWidget(self.log_textbox, 1)
        bottom_layout.addWidget(self._log_card, 1)

        self._main_splitter.addWidget(self._bottom_panel)
        self._main_splitter.setStretchFactor(0, 3)
        self._main_splitter.setStretchFactor(1, 2)
        self._main_splitter.setSizes([470, 290])

    def _build_threads_hint(self, header: QHBoxLayout):
        """Подсказка о потоках — в заголовке карточки локальных параметров."""
        self.threads_hint = ui.Label(None, text="", text_font=ui.font(11),
                                     text_color=ui.TEXT_MUTED, anchor="e")
        header.addWidget(self.threads_hint)

    def _build_cloud_threads_hint(self, header: QHBoxLayout):
        """Подсказка о потоках — в заголовке облачной карточки."""
        self.cloud_threads_hint = ui.Label(None, text="", text_font=ui.font(11),
                                           text_color=ui.TEXT_MUTED, anchor="e")
        header.addWidget(self.cloud_threads_hint)

    def _relayout_backend_cards(self) -> None:
        """4×1 на широком экране, 2×2 на узком (< 1220 px), чтобы подписи не обрезались."""
        grid = getattr(self, "_backend_grid", None)
        if grid is None:
            return
        stacked = self.width() < 1220
        if self._backend_stacked is stacked:
            return
        self._backend_stacked = stacked
        for key in self._backend_order:
            grid.removeWidget(self._backend_cards[key])
        for col in range(4):
            grid.setColumnStretch(col, 0)
        cols = 2 if stacked else 4
        for idx, key in enumerate(self._backend_order):
            row, col = divmod(idx, cols)
            grid.addWidget(self._backend_cards[key], row, col)
            grid.setColumnStretch(col, 1)
        grid.activate()
        self._backend_card.updateGeometry()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._relayout_backend_cards()

    def update_idletasks(self):
        ui.ensure_qapp().processEvents()

    def _set_progress(self, value) -> None:
        try:
            value = max(0.0, min(1.0, float(value)))
        except (TypeError, ValueError):
            value = 0.0
        try:
            self.progress_bar.set(value)
            self._update_progress_percent()
        except Exception:
            pass

    def _update_progress_percent(self):
        """Обновить процент рядом с полосой прогресса."""
        label = getattr(self, "progress_percent_label", None)
        if label is None:
            return
        try:
            label.configure(text=f"{int(round(self.progress_bar.get() * 100))}%")
        except Exception:
            pass

    def _refresh_card_states(self):
        """Обновить подсветку карточек-переключателей."""
        for _value, card in getattr(self, "_backend_cards", {}).items():
            card.apply_state(card.is_selected())
        for _value, card in getattr(self, "_mode_cards", {}).items():
            card.apply_state(card.is_selected())

    # ------------------- Ключ: позиционный по бэкенду -------------------
    def _key_env_name(self) -> str:
        """Имя переменной окружения с ключом ТЕКУЩЕГО бэкенда."""
        backend = self.backend_var.get()
        if backend == "fish":
            return "FISH_API_KEY"
        if backend == "reformboss":
            return "REFORMBOSS_API_KEY"
        return "OPENROUTER_API_KEY"

    def _key_validator(self):
        """Проверка формата ключа OpenRouter (у Fish/Reformboss проверять нечего)."""
        if self.backend_var.get() == "openrouter":
            return lambda value: value.startswith("sk-or-v1-")
        return None

    def _refresh_key_field(self):
        if not hasattr(self, "openrouter_key_entry"):
            return
        name = self._key_env_name()
        source, value = secret_source(name, validator=self._key_validator())
        self._key_visible = False
        self.openrouter_key_entry.configure(show="•")
        self._key_guard = True
        try:
            # Системный ключ из env/.env НЕ подставляем в поле ввода, чтобы его нельзя было раскрыть кнопкой 👁
            self.openrouter_key_var.set(self._manual_keys.get(name, ""))
        finally:
            self._key_guard = False
        if source == "env":
            ph = f"Используется {name} из окружения (введите для замены)"
        elif source == ".env":
            ph = f"Используется {name} из .env (введите для замены)"
        else:
            ph = f"Введите {name} (или задайте в окружении / .env)"
        try:
            self.openrouter_key_entry.configure(placeholder_text=ph)
        except Exception:
            pass
        self._update_key_source_label(source, value)

    def _update_key_source_label(self, source: Optional[str] = None, env_value: Optional[str] = None):
        if not hasattr(self, "key_source_label"):
            return
        name = self._key_env_name()
        if source is None:
            source, env_value = secret_source(name, validator=self._key_validator())
        current = self.openrouter_key_var.get().strip()
        eye_btn = getattr(self, "key_eye_button", None)
        if eye_btn is not None:
            eye_btn.configure(state="normal" if current else "disabled")
        if current:
            self.key_source_label.configure(text="введён вручную", text_color=ui.WARNING)
        elif source == "env":
            self.key_source_label.configure(text="из окружения", text_color=ui.SUCCESS)
        elif source == ".env":
            self.key_source_label.configure(text="из .env", text_color=ui.SUCCESS)
        else:
            self.key_source_label.configure(text=f"не найден — задайте {name}", text_color=ui.WARNING)

    def _on_key_var_changed(self, *_args):
        if getattr(self, "_key_guard", False):
            return
        val = self.openrouter_key_var.get()
        name = self._key_env_name()
        if val:
            self._manual_keys[name] = val
        else:
            self._manual_keys.pop(name, None)
            self._key_visible = False
            self.openrouter_key_entry.configure(show="•")
        self._update_key_source_label()

    def select_temp_dir(self):
        initial_dir = self.temp_dir_path.get()
        if not os.path.isdir(initial_dir):
            initial_dir = ROOT_DIRECTORY
        path = QFileDialog.getExistingDirectory(self, "Выберите папку для временных файлов", initial_dir)
        if path:
            self.temp_dir_path.set(path)

    def on_format_change(self):
        if self.use_wav_var.get():
            self.mp3_preset_combo.configure(state="disabled")
        else:
            self.mp3_preset_combo.configure(state="readonly")

    def _manual_save_and_notify(self):
        self.save_settings()
        QMessageBox.information(self, "Сохранено", "Настройки успешно сохранены.")

    def _process_log_queue(self):
        batch = []
        try:
            for _ in range(self.LOG_BATCH_SIZE):
                item = self.log_queue.get_nowait()
                message, tag = item if isinstance(item, tuple) and len(item) == 2 else (str(item), "stdout")
                batch.append((message, tag))
        except queue.Empty:
            pass
        if batch:
            self.log_textbox.append_batch(batch)

    def _dictionary_button_text(self) -> str:
        total = len(self.user_dict_global) + len(self.user_dict_book)
        return f"Словарь ({total})" if total > 0 else "Словарь…"

    def _refresh_dictionary_button(self) -> None:
        if hasattr(self, "dictionary_button"):
            self.dictionary_button.setText(self._dictionary_button_text())

    def open_dictionary_dialog(self) -> None:
        dlg = QDialog(self)
        dlg.setWindowTitle("Пользовательский словарь произношений")
        dlg.resize(620, 480)
        layout = QVBoxLayout(dlg)
        layout.setSpacing(10)

        hint = ui.Label(
            dlg,
            text="Формат правил: слово=за+мена  |  \"ТочныйРегистр\"=\"замена\"  |  regex\"шаблон\"=\"замена\".\n"
                 "Двойной щелчок — изменить. Правила применяются перед синтезом (поверх RUAccent / Demagog).",
            text_font=ui.font(11),
            text_color=ui.TEXT_SECONDARY,
        )
        layout.addWidget(hint)

        input_row = QHBoxLayout()
        word_var = ui.StringVar()
        repl_var = ui.StringVar()
        word_entry = ui.LineEdit(dlg, textvariable=word_var, placeholder_text="Слово (напр. замок или ГГ)")
        repl_entry = ui.LineEdit(dlg, textvariable=repl_var, placeholder_text="Как читать (напр. за+мок или главный герой)")
        input_row.addWidget(word_entry, 1)
        input_row.addWidget(repl_entry, 1)
        layout.addLayout(input_row)

        scope_row = QHBoxLayout()
        rb_book = QRadioButton("Только для этой книги", dlg)
        rb_global = QRadioButton("Для всех книг (сохраняется)", dlg)
        rb_book.setChecked(True)
        scope_row.addWidget(rb_book)
        scope_row.addWidget(rb_global)
        scope_row.addStretch(1)
        add_btn = ui.primary_button(dlg, "Добавить", lambda: None, width=110)
        scope_row.addWidget(add_btn)
        layout.addLayout(scope_row)

        lists_row = QHBoxLayout()
        book_col = QVBoxLayout()
        book_col.addWidget(ui.Label(dlg, text="Для текущей книги:", text_font=ui.font(12, "bold")))
        book_list = QListWidget(dlg)
        book_col.addWidget(book_list, 1)
        book_btns = QHBoxLayout()
        del_book_btn = ui.secondary_button(dlg, "Удалить", lambda: None, width=95)
        clr_book_btn = ui.secondary_button(dlg, "Очистить", lambda: None, width=95)
        book_btns.addWidget(del_book_btn)
        book_btns.addWidget(clr_book_btn)
        book_btns.addStretch(1)
        book_col.addLayout(book_btns)

        global_col = QVBoxLayout()
        global_col.addWidget(ui.Label(dlg, text="Глобальные (все книги):", text_font=ui.font(12, "bold")))
        global_list = QListWidget(dlg)
        global_col.addWidget(global_list, 1)
        global_btns = QHBoxLayout()
        del_global_btn = ui.secondary_button(dlg, "Удалить", lambda: None, width=95)
        clr_global_btn = ui.secondary_button(dlg, "Очистить", lambda: None, width=95)
        global_btns.addWidget(del_global_btn)
        global_btns.addWidget(clr_global_btn)
        global_btns.addStretch(1)
        global_col.addLayout(global_btns)

        lists_row.addLayout(book_col, 1)
        lists_row.addLayout(global_col, 1)
        layout.addLayout(lists_row, 1)

        def reload_lists() -> None:
            book_list.clear()
            for r in self.user_dict_book:
                book_list.addItem(r)
            global_list.clear()
            for r in self.user_dict_global:
                global_list.addItem(r)
            self._refresh_dictionary_button()

        def on_add() -> None:
            w = word_var.get().strip()
            r = repl_var.get().strip()
            if not w:
                return
            rule = w if ("=" in w and not r) else f"{w}={r}"
            if rb_book.isChecked():
                self.user_dict_book.append(rule)
            else:
                self.user_dict_global.append(rule)
                self.save_settings()
            word_var.set("")
            repl_var.set("")
            reload_lists()

        def on_del_book() -> None:
            row = book_list.currentRow()
            if 0 <= row < len(self.user_dict_book):
                self.user_dict_book.pop(row)
                reload_lists()

        def on_clr_book() -> None:
            self.user_dict_book.clear()
            reload_lists()

        def on_del_global() -> None:
            row = global_list.currentRow()
            if 0 <= row < len(self.user_dict_global):
                self.user_dict_global.pop(row)
                self.save_settings()
                reload_lists()

        def on_clr_global() -> None:
            self.user_dict_global.clear()
            self.save_settings()
            reload_lists()

        def edit_rule(widget, rules, persistent):
            row = widget.currentRow()
            if not 0 <= row < len(rules):
                return
            value, ok = QInputDialog.getText(dlg, "Изменить правило", "Правило:", text=rules[row])
            if ok and value.strip() and "=" in value:
                rules[row] = value.strip()
                if persistent:
                    self.save_settings()
                reload_lists()
        book_list.itemDoubleClicked.connect(lambda _: edit_rule(book_list, self.user_dict_book, False))
        global_list.itemDoubleClicked.connect(lambda _: edit_rule(global_list, self.user_dict_global, True))
        add_btn.clicked.connect(on_add)
        del_book_btn.clicked.connect(on_del_book)
        clr_book_btn.clicked.connect(on_clr_book)
        del_global_btn.clicked.connect(on_del_global)
        clr_global_btn.clicked.connect(on_clr_global)

        footer = QHBoxLayout()
        footer.addStretch(1)
        close_btn = ui.secondary_button(dlg, "Закрыть", dlg.accept, width=110)
        footer.addWidget(close_btn)
        layout.addLayout(footer)

        reload_lists()
        dlg.exec()

    def on_mode_change(self):
        new_mode = self.processing_mode.get()
        self._refresh_card_states()
        if new_mode == "single":
            self.source_path.set(self.source_path_single.get())
            self.source_entry.configure(placeholder_text="Выберите файл книги (.txt, .fb2, .epub, .docx)…")
            self.browse_button.configure(text="Выбрать файл...")
        else:
            self.source_path.set(self.source_path_batch.get())
            self.source_entry.configure(placeholder_text="Выберите папку с файлами книги…")
            self.browse_button.configure(text="Выбрать папку...")

    def select_source(self):
        current_path = self.source_path.get()
        root_dir = ROOT_DIRECTORY
        if current_path:
            abs_p = os.path.abspath(current_path) if not os.path.isabs(current_path) else current_path
            if os.path.isfile(abs_p):
                initial_dir = os.path.dirname(abs_p)
            elif os.path.isdir(abs_p):
                initial_dir = abs_p
            else:
                initial_dir = root_dir
        else:
            initial_dir = root_dir

        if self.processing_mode.get() == "single":
            path, _ = QFileDialog.getOpenFileName(
                self,
                "Выберите файл книги или текста",
                initial_dir,
                "Книги и тексты (*.txt *.md *.log *.fb2 *.epub *.docx);;Электронные книги (*.fb2 *.epub *.docx);;Текстовые файлы (*.txt *.md *.log);;Все файлы (*.*)",
            )
        else:
            path = QFileDialog.getExistingDirectory(
                self,
                "Выберите папку с книгами/текстами",
                initial_dir,
            )

        if path:
            if os.path.isfile(path):
                if path != self.source_path_single.get():
                    self.user_dict_book.clear()
                    self._refresh_dictionary_button()
                if self.processing_mode.get() != "single":
                    self.processing_mode.set("single")
                    self.on_mode_change()
                self.source_path.set(path)
                self.source_path_single.set(path)
            elif os.path.isdir(path):
                if self.processing_mode.get() != "batch":
                    self.processing_mode.set("batch")
                    self.on_mode_change()
                self.source_path.set(path)
                self.source_path_batch.set(path)

    def select_output_dir(self):
        initial_dir = self.output_dir_path.get()
        if not os.path.isdir(initial_dir):
            initial_dir = ROOT_DIRECTORY
        path = QFileDialog.getExistingDirectory(self, "Выберите папку для сохранения аудио", initial_dir)
        if path:
            self.output_dir_path.set(path)

    def request_stop(self):
        """Мягкая остановка: воркеры доедают текущий чанк, новые пропускают."""
        if hasattr(self, 'processing_thread') and self.processing_thread.is_alive():
            self.stop_event.set()
            self.stop_button.configure(state="disabled")
            self.log_queue.put(("⏹ Запрошена остановка: дообрабатывается текущий чанк, остальные будут пропущены...\n", "stdout"))

    def start_synthesis_thread(self):
        if self._preview_thread and self._preview_thread.is_alive():
            QMessageBox.warning(self, "Синтез", "Дождитесь окончания подготовки образца голоса.")
            return
        if not self.source_path.get() or not self.output_dir_path.get() or not self.temp_dir_path.get():
            QMessageBox.warning(self, "Внимание", "Пожалуйста, выберите источник, выходную папку и временную папку.")
            return

        if not self.use_wav_var.get() and not check_ffmpeg_mp3_support():
            QMessageBox.critical(
                self,
                "Ошибка FFmpeg",
                "Ваш FFmpeg не поддерживает кодирование в MP3 (отсутствует libmp3lame).\n"
                "Пожалуйста, установите версию FFmpeg с поддержкой MP3 или выберите формат WAV.",
            )
            return

        settings = self._collect_settings()

        self.start_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        self.stop_event.clear()
        self._set_progress(0)
        self.status_label.configure(text="")
        self._eta_total = 0
        self._eta_done = 0
        self._eta_times.clear()
        self._status_base = ""

        self.log_textbox.clear()

        self.processing_thread = threading.Thread(target=self.run_synthesis_worker, args=(settings,), daemon=True)
        self.processing_thread.start()
        self._queue_timer.start(100)

    def _collect_settings(self) -> SynthSettings:
        """Снимок всех настроек GUI. Вызывается ТОЛЬКО из UI-потока."""
        try:
            seed = int(self.seed_var.get())
        except (TypeError, ValueError):
            seed = 1234
        try:
            speed = float(self.speed_var.get())
        except (TypeError, ValueError):
            speed = 1.0
        try:
            guidance = float(self.guidance_var.get())
        except (TypeError, ValueError):
            guidance = 3.0
        try:
            max_workers = int(self.max_workers_var.get())
        except (TypeError, ValueError):
            max_workers = 4
        try:
            cloud_chars = int(self.cloud_chars_var.get())
        except (TypeError, ValueError):
            cloud_chars = 2500
        return SynthSettings(
            processing_mode=self.processing_mode.get(),
            source_path=self.source_path.get(),
            output_dir=self.output_dir_path.get(),
            temp_dir=self.temp_dir_path.get(),
            backend=self.backend_var.get(),
            max_workers=max_workers,
            mp3_preset=self.mp3_preset_var.get(),
            use_wav=bool(self.use_wav_var.get()),
            openrouter_key=self.openrouter_key_var.get().strip(),
            openrouter_model=self.openrouter_model_var.get(),
            fish_model=self.fish_model_var.get(),
            reformboss_model=self.reformboss_model_var.get(),
            openrouter_voice=self.openrouter_voice_var.get(),
            ref_audio=self.ref_audio_var.get().strip(),
            cloud_chars=cloud_chars,
            custom_voice_id=self.custom_voice_id_var.get().strip(),
            speaker=self.selected_speaker_name.get(),
            lang=self.lang_var.get(),
            speed=speed,
            guidance=guidance,
            seed=seed,
            model_name=self.model_name_var.get(),
            ru_stress=bool(self.ru_stress_var.get()),
            auto_lang=bool(self.auto_lang_var.get()),
            footnote_mode=FOOTNOTE_LABEL_TO_MODE.get(self.footnote_label_var.get(), "ignore"),
            user_dict_rules=tuple([*self.user_dict_global, *self.user_dict_book]),
            device=DEVICE_LABEL_TO_MODE.get(self.device_label_var.get(), "auto"),
            loudnorm=bool(self.loudnorm_var.get()),
            demagog_preprocess=bool(self.demagog_var.get()),
            overwrite_existing=bool(self.overwrite_var.get()),
        )

    @staticmethod
    def _resolve_local_provider(device_mode: str, *, cuda_available: bool | None = None) -> tuple[str, str]:
        """Resolve ONNX Runtime provider and RUAccent device from user mode."""
        mode = (device_mode or "auto").strip().lower()
        if mode == "cpu":
            return "CPUExecutionProvider", "CPU"
        has_cuda = teratts_is_cuda_available() if cuda_available is None else bool(cuda_available)
        if has_cuda:
            return "CUDAExecutionProvider", "CUDA"
        return "CPUExecutionProvider", "CPU"

    def _create_model_instance(self, settings: SynthSettings):
        provider, ruaccent_device = self._resolve_local_provider(settings.device)
        if settings.device == "cuda" and provider != "CUDAExecutionProvider":
            self.log_queue.put(("⚠ CUDAExecutionProvider недоступен, переключение на CPU.\n", "stderr"))
        model_name = settings.model_name
        russian_stress = settings.ru_stress
        # None -> физические ядра (os.cpu_count() // 2), а не max_workers // 2 (который давал 1 поток при max_workers=2).
        threads = None
        threads_info = "GPU" if provider == "CUDAExecutionProvider" else f"threads={max(1, (os.cpu_count() or 1) // 2)}"
        self.log_queue.put((f"Загрузка модели TeraTTS ({model_name}, {provider}, {threads_info})...\n", "stdout"))
        try:
            model = teratts_load_model(
                Path(RELEASE_DIR),
                model=model_name,
                provider=provider,
                threads=threads,
                russian_stress=russian_stress,
                ruaccent_device=ruaccent_device,
            )
            self.log_queue.put(("✅ Модель успешно загружена.\n", "stdout"))
            return [model]
        except Exception as e:
            if provider == "CUDAExecutionProvider" and settings.device == "auto":
                self.log_queue.put((f"⚠ Ошибка инициализации CUDA ({e}), откат на CPU...\n", "stderr"))
                try:
                    model = teratts_load_model(
                        Path(RELEASE_DIR),
                        model=model_name,
                        provider="CPUExecutionProvider",
                        threads=None,
                        russian_stress=russian_stress,
                        ruaccent_device="CPU",
                    )
                    self.log_queue.put(("✅ Модель загружена на CPU.\n", "stdout"))
                    return [model]
                except Exception as cpu_err:
                    e = cpu_err
            self.log_queue.put((f"❌ Критическая ошибка при загрузке модели: {e}\n", "stderr"))
            return None

    def run_synthesis_worker(self, settings: SynthSettings):
        # H1: вывод перенаправляем только на время работы этого потока и только
        # если его ещё не перенаправил другой поток (см. _ThreadLogContext).
        with _ThreadLogContext(self.log_queue, owner="синтез", stop_event=self.stop_event):
            self._run_synthesis_worker_inner(settings)

    def _run_synthesis_worker_inner(self, settings: SynthSettings):
        try:
            self._active_loudnorm = settings.loudnorm
            self._active_demagog = settings.demagog_preprocess
            # C1: сброс учёта занятых имён и запоминание политики перезаписи
            self._reset_output_plan()
            self._active_overwrite = bool(settings.overwrite_existing)
            self._active_footnote_mode = settings.footnote_mode
            self._active_user_dict = settings.user_dict_rules
            self.log_queue.put(("🚀 Процесс запущен.\n", "stdout"))
            self.log_queue.put((f"Директория релиза TeraTTS: {RELEASE_DIR}\n", "stdout"))
            if self._crash_log_path:
                self.log_queue.put((f"Трейсбеки при сбоях пишутся в: {self._crash_log_path}\n", "stdout"))

            temp_root_dir = settings.temp_dir
            os.makedirs(temp_root_dir, exist_ok=True)
            self.log_queue.put((f"Используется временная папка: {temp_root_dir}\n", "stdout"))

            # Очистка осиротевших временных папок старше 1 часа
            for entry in os.listdir(temp_root_dir):
                if entry.startswith(("single_", "batch_")):
                    p = os.path.join(temp_root_dir, entry)
                    try:
                        age = time.time() - os.path.getmtime(p)
                        if age > 3600:
                            shutil.rmtree(p)
                            self.log_queue.put((f"Удалена осиротевшая временная папка: {entry} (возраст {int(age)}с)\n", "stdout"))
                    except OSError as e:
                        self.log_queue.put((f"Не удалось удалить временную папку {entry}: {e}\n", "stderr"))

            # Чистка логов ошибок старше 30 дней (иначе error_logs копятся вечно)
            try:
                now_ts = time.time()
                for root_dir, dir_names, _ in os.walk(settings.output_dir):
                    if os.path.basename(root_dir) == "error_logs":
                        for d in list(dir_names):
                            p = os.path.join(root_dir, d)
                            try:
                                if now_ts - os.path.getmtime(p) > 30 * 86400:
                                    shutil.rmtree(p)
                                    self.log_queue.put((f"Удалён старый лог ошибок (>30 дней): {d}\n", "stdout"))
                                    dir_names.remove(d)
                            except OSError as e:
                                self.log_queue.put((f"Не удалось удалить лог ошибок {d}: {e}\n", "stderr"))
            except OSError as e:
                self.log_queue.put((f"Ошибка при чистке логов: {e}\n", "stderr"))

            backend = settings.backend
            max_workers = settings.max_workers
            mp3_preset = settings.mp3_preset
            use_wav = settings.use_wav

            if is_cloud_backend(backend):
                # --- Cloud путь: OpenRouter, прямой Fish Audio или Reformboss ElevenLabs ---
                if backend == "fish":
                    import fish_tts as _ft
                    raw_field = settings.openrouter_key
                    if raw_field.startswith("sk-or-"):
                        raw_field = ""
                    api_key = raw_field or _ft.get_fish_api_key("")
                    if not api_key:
                        self.progress_queue.put(("error", "FISH_API_KEY не задан.\nУстановите переменную FISH_API_KEY в .env или в окружении."))
                        return
                elif backend == "reformboss":
                    import reformboss_tts as _ft
                    raw_field = settings.openrouter_key
                    if raw_field.startswith("sk-or-") or raw_field.startswith("sk-fish-"):
                        raw_field = ""
                    api_key = raw_field or _ft.get_api_key("")
                    if not api_key:
                        self.progress_queue.put(("error", "REFORMBOSS_API_KEY не задан.\nУстановите переменную REFORMBOSS_API_KEY в .env или в окружении."))
                        return
                else:
                    import openrouter_tts as _ft
                    api_key = settings.openrouter_key or _secret_value("OPENROUTER_API_KEY")
                    if not api_key:
                        # пробуем .env (get_api_key сам читает .env и env)
                        api_key = _ft.get_api_key("")
                    if not api_key:
                        self.progress_queue.put(("error", "OpenRouter API ключ не задан.\nУстановите OPENROUTER_API_KEY в env / .env или введите в поле Cloud."))
                        return
                # В облаке формат на проводе зависит от провайдера: OpenRouter умеет
                # только mp3/pcm, поэтому WAV получается перекодировкой при сборке.
                if use_wav:
                    if backend == "fish":
                        self.log_queue.put(("⚠ Fish отдаёт wav напрямую, конвертация не нужна.\n", "stdout"))
                    elif _is_heygen_model(settings.openrouter_model):
                        self.log_queue.put(("ℹ HeyGen отдаёт PCM 44.1 кГц — чанки хранятся как WAV, итог без перекодирования.\n", "stdout"))
                    else:
                        self.log_queue.put(("⚠ OpenRouter отдаёт mp3; wav будет перекодировкой при сборке.\n", "stdout"))
                if backend == "fish":
                    cloud_model = settings.fish_model.strip() or FISH_MODEL_DEFAULT
                elif backend == "reformboss":
                    cloud_model = settings.reformboss_model.strip() or REFORMBOSS_MODEL_DEFAULT
                else:
                    cloud_model = settings.openrouter_model.strip() or OPENROUTER_MODEL_DEFAULT
                heygen = _is_heygen_model(cloud_model) if backend == "openrouter" else False

                # Приоритет: выпадающий список > поле "Свой голос/ID" (если в списке custom или пусто)
                custom_id = settings.custom_voice_id.strip()
                ref_audio_bytes = None
                raw_voice = (settings.openrouter_voice or "").strip()
                is_custom_selected = "(custom)" in raw_voice.lower() or "вставить свой" in raw_voice.lower()

                if backend == "reformboss":
                    if (is_custom_selected or not raw_voice) and custom_id:
                        cloud_voice = custom_id
                    elif raw_voice and not is_custom_selected:
                        cloud_voice = _extract_reformboss_voice(raw_voice)
                    else:
                        cloud_voice = custom_id or REFORMBOSS_DEFAULT_VOICE
                    self.log_queue.put((f"  голос Reformboss (ElevenLabs): {cloud_voice}\n", "stdout"))
                elif heygen:
                    if custom_id:
                        self.log_queue.put(("ℹ HeyGen не использует Fish ID — поле «Свой Fish ID» проигнорировано.\n", "stdout"))
                    raw_voice = settings.openrouter_voice.strip()
                    cloud_voice = _extract_heygen_voice(raw_voice)
                    ref_path = (settings.ref_audio or "").strip()
                    if ref_path:
                        if not os.path.isfile(ref_path):
                            self.progress_queue.put(("error", f"Файл образца голоса не найден:\n{ref_path}"))
                            return
                        try:
                            with open(ref_path, "rb") as f:
                                ref_audio_bytes = f.read()
                        except OSError as e:
                            self.progress_queue.put(("error", f"Не удалось прочитать образец голоса:\n{e}"))
                            return
                        limit = getattr(_ft, "MAX_REF_AUDIO_BYTES", REF_AUDIO_MAX_BYTES)
                        if len(ref_audio_bytes) > limit:
                            self.progress_queue.put(("error", f"Образец голоса больше {limit // (1024*1024)} МБ — шлюз такой не примет."))
                            return
                        # образец сам является голосом: voice и input_references несовместимы
                        cloud_voice = ""
                        self.log_queue.put((
                            f"  образец голоса: {os.path.basename(ref_path)} "
                            f"({len(ref_audio_bytes)/1024:.0f} КБ) → клонирование\n", "stdout"))
                    elif not cloud_voice:
                        self.log_queue.put(("⚠ Голос HeyGen не распознан — будет использован nadine.\n", "stderr"))
                    else:
                        self.log_queue.put((f"  голос HeyGen: {raw_voice} -> {cloud_voice}\n", "stdout"))
                elif backend == "fish" and (settings.ref_audio or "").strip():
                    ref_path = (settings.ref_audio or "").strip()
                    if not os.path.isfile(ref_path):
                        self.progress_queue.put(("error", f"Файл образца голоса не найден:\n{ref_path}"))
                        return
                    try:
                        with open(ref_path, "rb") as f:
                            ref_audio_bytes = f.read()
                    except OSError as e:
                        self.progress_queue.put(("error", f"Не удалось прочитать образец голоса:\n{e}"))
                        return
                    limit = getattr(_ft, "MAX_AUDIO_BYTES", 64 * 1024 * 1024)
                    if len(ref_audio_bytes) > limit:
                        self.progress_queue.put(("error", f"Образец голоса больше {limit // (1024*1024)} МБ."))
                        return
                    self.log_queue.put((f"⏳ Fish Audio: подготовка клона голоса из {os.path.basename(ref_path)} ({len(ref_audio_bytes)/1024:.0f} КБ)...\n", "stdout"))
                    try:
                        cloud_voice = _ft.clone_voice_from_file(ref_path, api_key=api_key)
                        self.log_queue.put((f"✅ Fish Audio клон готов (ID: {cloud_voice})\n", "stdout"))
                    except Exception as e:
                        self.progress_queue.put(("error", f"Ошибка создания клона в Fish Audio:\n{e}"))
                        return
                elif custom_id:
                    # поддержка вставки полного URL fish.audio/m/<id> — одно извлечение ID
                    m = re.search(r"([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}|[0-9a-f]{32})", custom_id, re.I)
                    cloud_voice = m.group(1).replace("-", "") if m else custom_id
                    self.log_queue.put((f"  custom Fish ID: {custom_id} -> {cloud_voice}\n", "stdout"))
                else:
                    raw_voice = settings.openrouter_voice.strip() or "default (Fish авто)"
                    _vid = _extract_fish_voice_id(raw_voice)
                    cloud_voice = _vid if _vid else ""  # "" = default
                    self.log_queue.put((f"  raw voice: {raw_voice} -> id: {cloud_voice or 'default'}\n", "stdout"))
                cloud_max_chars = compute_cloud_max_chars(settings.cloud_chars)
                # Потоки: OpenRouter 20 RPM → 3; Fish/Reformboss 5 одновременных запросов → 5
                worker_cap = 5 if backend in ("fish", "reformboss") else 3
                if max_workers > 6:
                    max_workers = worker_cap
                    reason = "5 одновременных запросов" if backend in ("fish", "reformboss") else "20 RPM OpenRouter"
                    self.log_queue.put((f"ℹ Cloud: потоков ограничено до {worker_cap} ({reason})\n", "stdout"))
                format_str = "MP3 (Cloud)" if not use_wav else ("MP3 (Cloud, из PCM)" if heygen else "WAV (Cloud перекод)")
                if backend == "fish":
                    backend_name = "Fish Audio (прямой)"
                elif backend == "reformboss":
                    backend_name = "Reformboss (ElevenLabs)"
                else:
                    backend_name = "OpenRouter"
                if ref_audio_bytes:
                    voice_display = f"образец {os.path.basename(settings.ref_audio)}"
                else:
                    voice_display = cloud_voice or "по умолчанию"
                self.log_queue.put((
                    f"☁️ Cloud {backend_name}: модель {cloud_model}, голос {voice_display}, потоков {max_workers}\n"
                    f"Формат: {format_str}, лимит чанка: {cloud_max_chars} символов\n",
                    "stdout",
                ))
                # Проверка ключа (не критично, но полезно)
                try:
                    if backend == "fish":
                        _ft.check_key(api_key, timeout=30)
                        self.log_queue.put(("✅ Ключ Fish проверен (мини-запрос к s2.1-pro-free).\n", "stdout"))
                    elif backend == "reformboss":
                        _ft.check_key(api_key, timeout=15)
                        self.log_queue.put(("✅ Ключ Reformboss проверен (/v1/models).\n", "stdout"))
                    else:
                        _ft.check_key(api_key, timeout=8)
                        self.log_queue.put(("✅ Ключ OpenRouter проверен.\n", "stdout"))
                except Exception as e:
                    self.log_queue.put((f"⚠ Проверка ключа: {e}\n", "stderr"))
                    # не прерываем — может быть временный сбой

                if settings.processing_mode == "single":
                    input_file = settings.source_path
                    if not input_file.lower().endswith(SUPPORTED_BOOK_EXTENSIONS):
                        self.progress_queue.put(("error", "Выбранный файл не поддерживается."))
                        return
                    self._process_single_file_cloud(input_file, max_workers, use_wav, mp3_preset, temp_root_dir, cloud_max_chars, api_key, cloud_model, cloud_voice, provider=backend, output_dir=settings.output_dir, ref_audio=ref_audio_bytes, overwrite=bool(settings.overwrite_existing))
                else:
                    source_dir = settings.source_path
                    self._process_directory_recursively_cloud(source_dir, max_workers, use_wav, mp3_preset, temp_root_dir, cloud_max_chars, api_key, cloud_model, cloud_voice, provider=backend, output_dir=settings.output_dir, ref_audio=ref_audio_bytes, overwrite=bool(settings.overwrite_existing))
                return

            # --- Локальный путь ---
            voice_name = settings.speaker
            if not voice_name:
                self.progress_queue.put(("error", "Голос не выбран."))
                return
            voice_dir = os.path.join(RELEASE_DIR, "styles", voice_name)
            if not os.path.isdir(voice_dir):
                self.progress_queue.put(("error", f"Директория голоса не найдена:\n{voice_dir}"))
                return

            speed = settings.speed
            guidance = settings.guidance
            seed = settings.seed
            lang_code = LANGUAGES.get(settings.lang, "ru")
            duration_scale = 1.0 / speed if speed > 0 else 1.0

            synth_instances = self._create_model_instance(settings)
            if not synth_instances:
                self.progress_queue.put(("error", "Не удалось создать экземпляр модели для синтеза."))
                return

            max_chunk_bytes = compute_max_chunk_bytes(duration_scale)
            format_str = "WAV" if use_wav else f"MP3 ({mp3_preset})"
            self.log_queue.put((
                f"Запуск обработки: 1 ONNX-сессия (инференс последовательный), {max_workers} поток(а) на запись файлов.\n"
                f"Формат: {format_str}\nМодель: {settings.model_name}, Guidance: {guidance:.1f}, "
                f"Скорость: {speed:.2f} (duration_scale={duration_scale:.3f}), Язык: {lang_code}, Seed: {seed}\n"
                f"Лимит чанка: {max_chunk_bytes} байт (аудио ≤ ~{MAX_AUDIO_SECONDS:.0f} сек)\n",
                "stdout",
            ))

            worker_kwargs = dict(
                voice=voice_name,
                lang=lang_code,
                duration_scale=duration_scale,
                guidance=guidance,
                seed=seed,
                auto_detect=settings.auto_lang,
            )

            if settings.processing_mode == "single":
                input_file = settings.source_path
                if not input_file.lower().endswith(SUPPORTED_BOOK_EXTENSIONS):
                    self.progress_queue.put(("error", "Выбранный файл не поддерживается."))
                    return
                self._process_single_file_mt(input_file, synth_instances, max_workers, use_wav, mp3_preset, temp_root_dir, max_chunk_bytes, worker_kwargs, output_dir=settings.output_dir, overwrite=bool(settings.overwrite_existing))
            else:
                source_dir = settings.source_path
                self._process_directory_recursively(source_dir, synth_instances, max_workers, use_wav, mp3_preset, temp_root_dir, max_chunk_bytes, worker_kwargs, output_dir=settings.output_dir, overwrite=bool(settings.overwrite_existing))

        except Exception as e:
            import traceback
            self.log_queue.put(("\n--- !!! КРИТИЧЕСКАЯ ОШИБКА !!! ---\n", "stderr"))
            traceback.print_exc()
            self.progress_queue.put(("error", f"Произошла критическая ошибка: {type(e).__name__}\nПодробности в окне лога."))
        finally:
            # H1: восстановлением вывода управляет _ThreadLogContext
            self.log_queue.put(("\n--- Поток выполнения синтеза завершился ---\n", "stdout"))

    def _read_and_preprocess_book(self, input_file_path: str) -> str:
        fn_mode = getattr(self, "_active_footnote_mode", "ignore")
        user_rules = getattr(self, "_active_user_dict", ())
        raw_text = read_book_text(input_file_path, footnote_mode=fn_mode)
        if getattr(self, "_active_demagog", False):
            import tempfile
            exe = os.path.join(ROOT_DIRECTORY, "Demagog-RS", "Demagog-RS.exe")
            if not os.path.isfile(exe):
                exe = os.path.join(ROOT_DIRECTORY, "Demagog-RS", "Demagog-RS-cpu.exe")
            if not os.path.isfile(exe):
                raise FileNotFoundError("Demagog-RS.exe не найден; отключите предобработку или установите программу")
            with tempfile.TemporaryDirectory() as d:
                source, result = os.path.join(d, "source.txt"), os.path.join(d, "result.txt")
                Path(source).write_text(raw_text, encoding="utf-8")
                subprocess.run([exe, "--cli", "--input", source, "--output", result], check=True,
                               timeout=1800, env=_subprocess_env(),
                               creationflags=_SUBPROCESS_NO_WINDOW)
                raw_text = Path(result).read_text(encoding="utf-8-sig")
        if user_rules:
            raw_text = apply_user_dictionary(raw_text, user_rules)
        return raw_text

    def _collect_chunks(self, input_file_path, max_chunk_bytes):
        """Читает файл (TXT/MD/FB2/EPUB/DOCX), применяет словарь и нарезает."""
        raw_text = self._read_and_preprocess_book(input_file_path)
        if '�' in raw_text:
            self.log_queue.put((f"⚠ Файл {os.path.basename(input_file_path)} содержит битые UTF-8: {raw_text.count('�')} замен\n", "stderr"))
        if len(raw_text) > 50_000_000:
            self.log_queue.put((f"⚠ Файл очень большой ({len(raw_text)} симв.), может не хватить RAM\n", "stderr"))
        return chunk_text(raw_text, max_chunk_bytes, return_dict=True)

    def _collect_chunks_cloud(self, input_file_path, max_chars):
        raw_text = self._read_and_preprocess_book(input_file_path)
        if '�' in raw_text:
            self.log_queue.put((f"⚠ Файл {os.path.basename(input_file_path)} битые UTF-8: {raw_text.count('�')}\n", "stderr"))
        from text_normalizer import prepare_cloud_chunk
        return chunk_text_cloud(prepare_cloud_chunk(raw_text), max_chars, return_dict=True)

    # --- C1: путь результата + политика перезаписи -------------------------
    def _plan_output_path(self, output_dir: str, rel_dir: str, base_name: str, ext: str,
                          overwrite: bool, source_root: str = "") -> str:
        """Строит путь итогового файла и не даёт двум источникам «склеиться».

        `rel_dir` — путь файла относительно корня источника (`''`/`'.'` для корня).
        Если имя уже занято (или будет занято дважды внутри одной пачки), к нему
        добавляется суффикс `__2`, `__3`, … — с записью в лог. Итоговый каталог
        создаётся здесь же.

        `overwrite=True` — старое поведение: имя как есть, запись поверх
        (существующий файл уходит в `output/.overwritten/`, см. `_safe_move_file`).
        """
        out_dir = os.path.join(output_dir or "", rel_dir) if rel_dir and rel_dir != "." else (output_dir or "")
        os.makedirs(out_dir or ".", exist_ok=True)

        def _taken(path: str) -> bool:
            if os.path.exists(path):
                return True
            return path in getattr(self, "_planned_outputs", set())

        candidate = os.path.join(out_dir, f"{base_name}.{ext}")
        if not overwrite and _taken(candidate):
            counter = 2
            while True:
                candidate = os.path.join(out_dir, f"{base_name}__{counter}.{ext}")
                if not _taken(candidate):
                    self.log_queue.put((
                        f"⚠ Имя {base_name}.{ext} уже занято"
                        + (f" ({os.path.join(rel_dir, base_name + '.' + ext)})" if rel_dir and rel_dir != '.' else "")
                        + f" — результат сохранён как {os.path.basename(candidate)}\n", "stderr"))
                    break
                counter += 1
        elif overwrite and _taken(candidate):
            self.log_queue.put((
                f"⚠ Перезапись существующего файла (включено в меню «Файл»): {candidate}\n"
                f"   Старая версия будет сохранена в {os.path.join(output_dir or '.', '.overwritten')}\n", "stderr"))
        self._planned_outputs = getattr(self, "_planned_outputs", set())
        self._planned_outputs.add(candidate)
        return candidate

    def _reset_output_plan(self) -> None:
        """Сброс учёта занятых имён на старте нового запуска синтеза."""
        self._planned_outputs = set()

    @staticmethod
    def _unique_path(path: str) -> str:
        """`dir/name.ext` -> `dir/name__2.ext`, если файл уже существует (C1)."""
        if not os.path.exists(path):
            return path
        base, ext = os.path.splitext(path)
        counter = 2
        while os.path.exists(f"{base}__{counter}{ext}"):
            counter += 1
        return f"{base}__{counter}{ext}"

    @staticmethod
    def _archive_overwrite(dst: str) -> None:
        """Перед перезаписью (явно разрешённой) кладём старую версию в `.overwritten/`.

        Безвозвратно терять готовый многочасовой результат нельзя даже при
        включённой перезаписи — храним последнюю перезаписанную версию рядом.
        """
        try:
            archive_dir = os.path.join(os.path.dirname(dst) or ".", ".overwritten")
            os.makedirs(archive_dir, exist_ok=True)
            target = os.path.join(archive_dir, os.path.basename(dst))
            if os.path.exists(target):
                os.remove(target)
            os.replace(dst, target)
        except OSError:
            pass

    def _safe_move_file(self, src: str, dst: str, retries: int = 5, delay: float = 0.5,
                        overwrite: bool | None = None) -> str:
        """Надёжное перемещение итогового аудиофайла на Windows.
        1. C1: если `dst` уже существует и перезапись не разрешена явно — берём
           свободное имя `name__N.ext` (результат прошлого запуска не исчезает).
        2. При разрешённой перезаписи старая версия уходит в `.overwritten/`.
        3. Пробует os.replace (атомарно заменяет файл, не вызывая WinError 183).
        4. При блокировке файла другим процессом (WinError 32) — повторные попытки.
        5. Если файл упорно занят (например, открыт в плеере), сохраняет с суффиксом __N,
           чтобы не потерять готовый результат многочасового синтеза.
        Возвращает фактический путь к сохранённому файлу.
        """
        if overwrite is None:
            overwrite = getattr(self, "_active_overwrite", False)
        # каталог результата может отсутствовать (например, подпапка источника)
        os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
        if os.path.exists(dst):
            if overwrite:
                self._archive_overwrite(dst)
            else:
                unique = self._unique_path(dst)
                self.log_queue.put((
                    f"⚠ Файл уже существует, оставляю прежний, новый сохранён как "
                    f"{os.path.basename(unique)}\n", "stderr"))
                dst = unique
        for attempt in range(retries):
            time.sleep(delay)
            try:
                os.replace(src, dst)
                return dst
            except PermissionError:
                if attempt < retries - 1:
                    time.sleep(1.0)
                    continue
                break
            except OSError:
                if attempt < retries - 1:
                    time.sleep(0.5)
                    continue
                break

        # Fallback 1: попытка shutil.copy2 + unlink
        try:
            shutil.copy2(src, dst)
            try:
                os.remove(src)
            except OSError:
                pass
            return dst
        except OSError:
            pass

        # Fallback 2: файл dst занят намертво — сохраняем с новым именем, чтобы не потерять результат
        candidate = self._unique_path(dst)
        try:
            os.replace(src, candidate)
            self.log_queue.put((f"⚠ Целевой файл занят другим процессом (например, аудиоплеером).\n"
                                f"Итоговый файл успешно сохранён как: {os.path.basename(candidate)}\n", "stderr"))
            return candidate
        except OSError:
            shutil.copy2(src, candidate)
            try:
                os.remove(src)
            except OSError:
                pass
            self.log_queue.put((f"⚠ Целевой файл занят другим процессом.\n"
                                f"Итоговый файл успешно скопирован как: {os.path.basename(candidate)}\n", "stderr"))
            return candidate

    def _assemble_and_move_file(self, source_dir, final_output_path, use_wav, mp3_preset):
        if self.stop_event.is_set():
            raise RuntimeError("Сборка отменена пользователем; кэш сохранён")
        # Диспетчер: для cloud mp3-чанков используем mp3-сборку, иначе классическую wav
        has_mp3 = any(f.endswith('.mp3') and f != "silence.mp3" for f in os.listdir(source_dir))
        has_wav = any(f.endswith('.wav') and f != "silence.wav" for f in os.listdir(source_dir))
        if has_mp3 and not has_wav:
            return self._assemble_and_move_file_mp3(source_dir, final_output_path, use_wav, mp3_preset)
        # смешённый случай — тоже пробуем mp3 путь
        if has_mp3:
            try:
                return self._assemble_and_move_file_mp3(source_dir, final_output_path, use_wav, mp3_preset)
            except Exception as e:
                # Сообщаем о причине, прежде чем откатиться на WAV-сборку
                self.log_queue.put((f"MP3-сборка не удалась, пробуем WAV: {e}\n", "stderr"))
        try:
            silence_path = os.path.join(source_dir, "silence.wav")
            if not create_silence(silence_path):
                raise Exception("Не удалось создать файл тишины.")

            paragraph_silence = os.path.join(source_dir, "paragraph_silence.wav")
            if not create_silence(paragraph_silence, duration_ms=450):
                raise RuntimeError("Не удалось создать паузу абзаца")
            files_to_join = sorted([f for f in os.listdir(source_dir) if f.endswith('.wav') and f not in ("silence.wav", "paragraph_silence.wav")])
            if not files_to_join:
                self.log_queue.put(("В каталоге для сборки не найдены .wav файлы.\n", "stderr"))
                return

            def _esc(p): return p.replace("'", "'\\''")
            list_path = os.path.join(source_dir, "concat_list.txt")
            with open(list_path, "w", encoding="utf-8") as f:
                for i, filename in enumerate(files_to_join):
                    f.write(f"file '{_esc(filename)}'\n")
                    # Маркер конца абзаца (Cloud) — дополнительная пауза после чанка
                    if os.path.isfile(os.path.join(source_dir, filename + ".last")):
                        f.write("file 'paragraph_silence.wav'\n")
                    if i < len(files_to_join) - 1:
                        f.write(f"file '{_esc(os.path.basename(silence_path))}'\n")

            final_command = ['ffmpeg', '-y', '-f', 'concat', '-safe', '0', '-i', 'concat_list.txt']
            if use_wav:
                final_command.extend(['-c:a', 'pcm_s16le', '-ar', str(SAMPLE_RATE), '-ac', '1'])
                temp_final_name = 'final.wav'
            else:
                if mp3_preset.startswith('-V'):
                    v_level = mp3_preset.split()[0]
                    final_command.extend(['-q:a', v_level.replace('-V', ''), '-ar', str(SAMPLE_RATE), '-ac', '1'])
                elif 'k' in mp3_preset:
                    final_command.extend(['-codec:a', 'libmp3lame', '-b:a', mp3_preset, '-ar', str(SAMPLE_RATE), '-ac', '1'])
                else:
                    final_command.extend(['-codec:a', 'libmp3lame', '-q:a', '2', '-ar', str(SAMPLE_RATE), '-ac', '1'])
                temp_final_name = 'final.mp3'

            if getattr(self, "_active_loudnorm", False):
                final_command.extend(["-af", "loudnorm=I=-16:TP=-1.5:LRA=11"])
            final_command.append(temp_final_name)
            if getattr(self, "_active_loudnorm", False) and final_command[-2:] != ["-af", "loudnorm=I=-16:TP=-1.5:LRA=11"] and "-af" not in final_command:
                final_command[-1:-1] = ["-af", "loudnorm=I=-16:TP=-1.5:LRA=11"]
            if self.stop_event.is_set():
                raise RuntimeError("Сборка отменена пользователем; кэш сохранён")
            subprocess.run(final_command, check=True, capture_output=True, cwd=source_dir,
                           timeout=FFMPEG_ASSEMBLY_TIMEOUT, env=_subprocess_env(),
                           creationflags=_SUBPROCESS_NO_WINDOW)

            final_moved_path = self._safe_move_file(os.path.join(source_dir, temp_final_name), final_output_path)
        except subprocess.CalledProcessError as e:
            if _ffmpeg_interrupted(e.returncode):
                self.log_queue.put((f"Сборка прервана извне: ffmpeg убит сигналом консоли "
                                    f"(exit 0x{e.returncode & 0xFFFFFFFF:X}). Не нажимайте Ctrl+C и не "
                                    f"закрывайте окно консоли во время сборки. Чанки уже в кэше — "
                                    f"перезапуск соберёт файл без новых запросов к API.\n", "stderr"))
            else:
                stderr_text = e.stderr.decode('utf-8', errors='replace') if e.stderr else ''
                self.log_queue.put((f"Ошибка при сборке файла (ffmpeg):\n{stderr_text}"
                                    f"Команда была: {' '.join(final_command) if 'final_command' in locals() else ''}\n", "stderr"))
            raise
        except subprocess.TimeoutExpired:
            self.log_queue.put((f"Ошибка при сборке файла: ffmpeg не ответил за {FFMPEG_ASSEMBLY_TIMEOUT} с.\n", "stderr"))
            raise
        except Exception as e:
            self.log_queue.put((f"Ошибка при сборке файла: {e}\nКоманда была: {' '.join(final_command) if 'final_command' in locals() else ''}\n", "stderr"))
            raise

    def _assemble_and_move_file_mp3(self, source_dir, final_output_path, use_wav, mp3_preset):
        """Сборка mp3-чанков (Cloud) через ffmpeg concat с перекодированием."""
        try:
            # Для mp3 создаём тишину тоже как mp3 (0.5с);
            # имя файла фиксировано и подставляется в concat_list.txt ниже
            # пробуем создать silence.wav затем конвертить в mp3, либо сразу mp3
            tmp_wav = os.path.join(source_dir, "_silence_tmp.wav")
            # имя файла тишины, на которое сошлётся concat_list.txt при fallback
            fallback_silence_name = "_silence_tmp.wav"
            if not create_silence(tmp_wav):
                raise Exception("Не удалось создать файл тишины.")
            paragraph_wav = os.path.join(source_dir, "_paragraph_tmp.wav")
            if not create_silence(paragraph_wav, duration_ms=450):
                raise RuntimeError("Не удалось создать паузу абзаца")
            # конвертим в mp3
            try:
                subprocess.run(["ffmpeg", "-y", "-i", "_paragraph_tmp.wav", "-codec:a", "libmp3lame", "-q:a", "4", "-ar", str(SAMPLE_RATE), "-ac", "1", "paragraph_silence.mp3"], check=True, capture_output=True, cwd=source_dir, timeout=FFMPEG_QUICK_TIMEOUT, env=_subprocess_env(), creationflags=_SUBPROCESS_NO_WINDOW)
                os.remove(paragraph_wav)
                subprocess.run(['ffmpeg','-y','-i', '_silence_tmp.wav','-codec:a','libmp3lame','-q:a','4','-ar', str(SAMPLE_RATE), '-ac', '1','silence.mp3'], check=True, capture_output=True, cwd=source_dir, timeout=FFMPEG_QUICK_TIMEOUT, env=_subprocess_env(), creationflags=_SUBPROCESS_NO_WINDOW)
                os.remove(tmp_wav)
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as e:
                # fallback: используем WAV-тишину — concat_list.txt ниже подставит
                # '_silence_tmp.wav', поэтому файл НЕ удаляем и запоминаем его имя
                self.log_queue.put((f"Не удалось создать silence.mp3, используем WAV-тишину: {e}\n", "stderr"))
                silence_path = tmp_wav
                fallback_silence_name = os.path.basename(silence_path)

            files_to_join = sorted([f for f in os.listdir(source_dir) if f.endswith('.mp3') and f not in ("silence.mp3", "paragraph_silence.mp3") and not f.startswith("final")])
            if not files_to_join:
                self.log_queue.put(("В каталоге для сборки не найдены .mp3 файлы.\n", "stderr"))
                return

            def _esc2(p): return p.replace("'", "'\\''")
            list_path = os.path.join(source_dir, "concat_list.txt")
            with open(list_path, "w", encoding="utf-8") as f:
                for i, filename in enumerate(files_to_join):
                    f.write(f"file '{_esc2(filename)}'\n")
                    # Маркер конца абзаца — дополнительная пауза после чанка (В6)
                    if os.path.isfile(os.path.join(source_dir, filename + ".last")):
                        if os.path.exists(os.path.join(source_dir, "paragraph_silence.mp3")):
                            f.write("file 'paragraph_silence.mp3'\n")
                        else:
                            f.write("file '_paragraph_tmp.wav'\n")
                    if i < len(files_to_join) - 1:
                        if os.path.exists(os.path.join(source_dir, "silence.mp3")):
                            f.write("file 'silence.mp3'\n")
                        elif os.path.exists(os.path.join(source_dir, fallback_silence_name)):
                            f.write(f"file '{fallback_silence_name}'\n")

            # Нормализация частоты/каналов на выходе — защита от рассинхрона с тишиной (В5)
            out_opts = ['-ar', str(SAMPLE_RATE), '-ac', '1']
            if use_wav:
                final_command = ['ffmpeg','-y','-f','concat','-safe','0','-i','concat_list.txt','-c:a','pcm_s16le'] + out_opts + ['final.wav']
                temp_final_name = 'final.wav'
            else:
                # mp3 конкат с перекодом (надёжнее чем -c copy для разных битрейтов)
                final_command = ['ffmpeg','-y','-f','concat','-safe','0','-i','concat_list.txt','-c:a','libmp3lame','-q:a','2'] + out_opts + ['final.mp3']
                # Если пресет явно задан — используем его
                if mp3_preset.startswith('-V'):
                    v_level = mp3_preset.split()[0].replace('-V','')
                    final_command = ['ffmpeg','-y','-f','concat','-safe','0','-i','concat_list.txt','-q:a', v_level] + out_opts + ['final.mp3']
                elif 'k' in mp3_preset:
                    final_command = ['ffmpeg','-y','-f','concat','-safe','0','-i','concat_list.txt','-codec:a','libmp3lame','-b:a', mp3_preset] + out_opts + ['final.mp3']
                temp_final_name = 'final.mp3'

            if getattr(self, "_active_loudnorm", False) and final_command[-2:] != ["-af", "loudnorm=I=-16:TP=-1.5:LRA=11"] and "-af" not in final_command:
                final_command[-1:-1] = ["-af", "loudnorm=I=-16:TP=-1.5:LRA=11"]
            if self.stop_event.is_set():
                raise RuntimeError("Сборка отменена пользователем; кэш сохранён")
            subprocess.run(final_command, check=True, capture_output=True, cwd=source_dir,
                           timeout=FFMPEG_ASSEMBLY_TIMEOUT, env=_subprocess_env(),
                           creationflags=_SUBPROCESS_NO_WINDOW)
            final_moved_path = self._safe_move_file(os.path.join(source_dir, temp_final_name), final_output_path)
            self.log_queue.put((f"✅ Сборка mp3 завершена: {final_moved_path}\n", "stdout"))
        except subprocess.CalledProcessError as e:
            if _ffmpeg_interrupted(e.returncode):
                self.log_queue.put((f"Сборка mp3 прервана извне: ffmpeg убит сигналом консоли "
                                    f"(exit 0x{e.returncode & 0xFFFFFFFF:X}). Не нажимайте Ctrl+C и не "
                                    f"закрывайте окно консоли во время сборки. Чанки уже в кэше — "
                                    f"перезапуск соберёт файл без новых запросов к API.\n", "stderr"))
            else:
                stderr_text = e.stderr.decode('utf-8', errors='replace') if e.stderr else ''
                self.log_queue.put((f"Ошибка при сборке mp3 (ffmpeg):\n{stderr_text}\n", "stderr"))
            raise
        except Exception as e:
            self.log_queue.put((f"Ошибка при сборке mp3: {e}\n", "stderr"))
            raise

    # --- Общие хелперы нарезки/учёта чанков ---
    def _feed_chunk_tasks(self, task_queue, chunks, indices, temp_dir, ext, report_progress=True):
        """Кладёт задачи в очередь для указанных индексов (1-based)."""
        total = len(chunks)
        for i in indices:
            base = f"{i:08d}"
            ci = chunks[i - 1]
            task_queue.put((i, total, ci['text'], ci['is_last'],
                            os.path.join(temp_dir, f"{base}.txt"),
                            os.path.join(temp_dir, f"{base}.{ext}"), report_progress))

    def _scan_present(self, temp_dir, ext, min_size):
        """Индексы успешно синтезированных чанков в temp-папке."""
        present = set()
        for f in os.listdir(temp_dir):
            if f.endswith(f'.{ext}') and not f.startswith(("silence", "final")):
                fp = os.path.join(temp_dir, f)
                try:
                    if os.path.getsize(fp) <= min_size:
                        continue
                    present.add(int(os.path.splitext(f)[0]))
                except (ValueError, OSError):
                    pass
        return present

    def _process_single_file_mt(self, input_file_path, synth_instances, max_workers, use_wav, mp3_preset, temp_root_dir, max_chunk_bytes, worker_kwargs, output_dir=None, overwrite=False):
        task_temp_dir = os.path.join(temp_root_dir, f"single_{uuid.uuid4().hex[:8]}_{int(time.time())}")
        os.makedirs(task_temp_dir, exist_ok=True)

        try:
            output_dir = output_dir or ""
            os.makedirs(output_dir, exist_ok=True)
            error_log_dir = os.path.join(output_dir, "error_logs", os.path.splitext(os.path.basename(input_file_path))[0])

            self.log_queue.put((f"\n--- Начата обработка файла: {os.path.basename(input_file_path)} ---\n", "stdout"))
            try:
                chunks = self._collect_chunks(input_file_path, max_chunk_bytes)
            except Exception as e:
                self.log_queue.put((f"❌ Не удалось прочитать файл: {e}\n", "stderr"))
                self.progress_queue.put(("error", f"Не удалось прочитать файл:\n{e}"))
                return

            if not chunks:
                self.log_queue.put(("Файл пуст, обработка завершена.\n", "stdout"))
                self.progress_queue.put(("success", 0))
                return

            total_chunks = len(chunks)
            self.log_queue.put((f"Текст нарезан на {total_chunks} чанков.\n", "stdout"))
            self.progress_queue.put(("total_items", total_chunks))

            task_queue = queue.Queue()
            workers = []
            try:
                for i in range(max_workers):
                    synth = synth_instances[i % len(synth_instances)]
                    worker = SynthWorker(
                        synth,
                        worker_kwargs["voice"],
                        worker_kwargs["lang"],
                        worker_kwargs["duration_scale"],
                        worker_kwargs["guidance"],
                        worker_kwargs["seed"],
                        task_queue,
                        self.progress_queue,
                        self.log_queue,
                        error_log_dir,
                        stop_event=self.stop_event,
                        auto_detect=worker_kwargs.get("auto_detect", False),
                    )
                    worker.start()
                    workers.append(worker)

                self._feed_chunk_tasks(task_queue, chunks, range(1, total_chunks + 1), task_temp_dir, "wav")
                task_queue.join()

                # Авторетрай: один повторный прогон упавших чанков
                missing = [i for i in range(1, total_chunks + 1) if i not in self._scan_present(task_temp_dir, "wav", 44)]
                if missing and not self.stop_event.is_set():
                    self.log_queue.put((f"↻ Повторный прогон {len(missing)} упавших чанков...\n", "stdout"))
                    self._feed_chunk_tasks(task_queue, chunks, missing, task_temp_dir, "wav")
                    task_queue.join()

                present = self._scan_present(task_temp_dir, "wav", 44)
                missing = [i for i in range(1, total_chunks + 1) if i not in present]

                format_ext = "wav" if use_wav else "mp3"
                self.log_queue.put((f"✅ Синтез завершен. Начинаю сборку {format_ext.upper()}...\n", "stdout"))
                base_filename = os.path.splitext(os.path.basename(input_file_path))[0] + f'.{format_ext}'
                # C1: не перезаписываем готовый результат без явного разрешения
                final_output_path = self._plan_output_path(
                    output_dir or "", "", os.path.splitext(base_filename)[0], format_ext, overwrite)

                all_failed = len(missing) == total_chunks
                if not all_failed:
                    self._assemble_and_move_file(task_temp_dir, final_output_path, use_wav, mp3_preset)
                if missing:
                    for i in missing:
                        preview = chunks[i - 1]['text'][:80].replace('\n', ' ')
                        self.log_queue.put((f"  ⚠ Чанк {i} не синтезирован: \"{preview}...\"\n", "stderr"))
                    self.log_queue.put((f"⚠ Пропущено {len(missing)} из {total_chunks} чанков. "
                                        f"Итоговый файл: {final_output_path}. Логи: {error_log_dir}\n", "stderr"))
                    self.progress_queue.put(("partial", ("single", len(missing), total_chunks, error_log_dir, final_output_path)))
                else:
                    self.log_queue.put((f"\n🎉 Работа успешно завершена!\nИтоговый файл: {final_output_path}\n", "stdout"))
                    self.progress_queue.put(("success", total_chunks))
            finally:
                for _ in workers:
                    task_queue.put(None)
                for worker in workers:
                    worker.join()
        finally:
            if os.path.exists(task_temp_dir):
                shutil.rmtree(task_temp_dir)

    def _process_directory_recursively(self, source_dir, synth_instances, max_workers, use_wav, mp3_preset, temp_root_dir, max_chunk_bytes, worker_kwargs, output_dir=None, overwrite=False):
        self.log_queue.put(("\n--- Начинаю рекурсивный поиск текстовых файлов ---\n", "stdout"))
        text_extensions = SUPPORTED_BOOK_EXTENSIONS
        files_to_process = []
        for root, _, files in os.walk(source_dir):
            for file in files:
                if file.lower().endswith(text_extensions):
                    files_to_process.append(os.path.join(root, file))
        files_to_process.sort()

        total_files = len(files_to_process)
        if total_files == 0:
            extensions_str = ", ".join(text_extensions)
            self.log_queue.put((f"В папке '{source_dir}' и ее подпапках не найдено ни одного файла с расширениями: {extensions_str}.\n", "stdout"))
            self.progress_queue.put(("success", 0))
            return

        self.log_queue.put((f"Найдено {total_files} файлов для обработки.\n", "stdout"))
        successfully_processed_files = 0
        partial_files = 0

        for file_idx, input_file_path in enumerate(files_to_process):
            if self.stop_event.is_set():
                self.log_queue.put(("⏹ Остановка: оставшиеся файлы пропущены.\n", "stderr"))
                break
            self.progress_queue.put(("progress_file", (file_idx + 1, total_files)))

            dir_path, file_basename = os.path.split(input_file_path)
            relative_path_from_source = os.path.relpath(dir_path, source_dir)
            task_temp_dir = os.path.join(temp_root_dir, f"batch_{uuid.uuid4().hex[:6]}_{file_idx}_{int(time.time())}")
            os.makedirs(task_temp_dir, exist_ok=True)

            try:
                self.log_queue.put((f"\n--- Обработка файла ({file_idx + 1}/{total_files}): {os.path.join(relative_path_from_source, file_basename)} ---\n", "stdout"))

                final_output_dir = output_dir or ""
                if relative_path_from_source != '.':
                    final_output_dir = os.path.join(output_dir or "", relative_path_from_source)
                os.makedirs(final_output_dir, exist_ok=True)
                error_log_dir = os.path.join(final_output_dir, "error_logs", os.path.splitext(file_basename)[0])

                try:
                    chunks = self._collect_chunks(input_file_path, max_chunk_bytes)
                except Exception as e:
                    self.log_queue.put((f"❌ Не удалось прочитать файл {file_basename}: {e}\n", "stderr"))
                    continue

                if not chunks:
                    self.log_queue.put((f"Файл {file_basename} пуст, пропускаем.\n", "stdout"))
                    continue

                total_chunks = len(chunks)
                self.log_queue.put((f"Текст нарезан на {total_chunks} чанков.\n", "stdout"))
                self.progress_queue.put(("total_items", total_chunks))

                task_queue = queue.Queue()
                workers = []

                try:
                    for i in range(max_workers):
                        synth = synth_instances[i % len(synth_instances)]
                        worker = SynthWorker(
                            synth,
                            worker_kwargs["voice"],
                            worker_kwargs["lang"],
                            worker_kwargs["duration_scale"],
                            worker_kwargs["guidance"],
                            worker_kwargs["seed"],
                            task_queue,
                            self.progress_queue,
                            self.log_queue,
                            error_log_dir,
                            stop_event=self.stop_event,
                            auto_detect=worker_kwargs.get("auto_detect", False),
                        )
                        worker.start()
                        workers.append(worker)

                    self._feed_chunk_tasks(task_queue, chunks, range(1, total_chunks + 1), task_temp_dir, "wav")
                    task_queue.join()

                    # Авторетрай: один повторный прогон упавших чанков
                    missing = [i for i in range(1, total_chunks + 1) if i not in self._scan_present(task_temp_dir, "wav", 44)]
                    if missing and not self.stop_event.is_set():
                        self.log_queue.put((f"↻ Повторный прогон {len(missing)} упавших чанков...\n", "stdout"))
                        self._feed_chunk_tasks(task_queue, chunks, missing, task_temp_dir, "wav")
                        task_queue.join()

                    present = self._scan_present(task_temp_dir, "wav", 44)
                    missing = [i for i in range(1, total_chunks + 1) if i not in present]

                    format_ext = "wav" if use_wav else "mp3"
                    self.log_queue.put((f"✅ Синтез для '{file_basename}' завершен. Сборка {format_ext.upper()}...\n", "stdout"))
                    # C1: имя строим от корня результата + относительный путь источника,
                    # занятые имена получают суффикс __2 (не перезаписываем)
                    final_output_path = self._plan_output_path(
                        output_dir or "", relative_path_from_source,
                        os.path.splitext(file_basename)[0], format_ext, overwrite,
                        source_root=source_dir)

                    if missing:
                        for i in missing:
                            preview = chunks[i - 1]['text'][:80].replace('\n', ' ')
                            self.log_queue.put((f"  ⚠ Чанк {i} не синтезирован: \"{preview}...\"\n", "stderr"))
                        self.log_queue.put((f"⚠ Пропущено чанков: {len(missing)} из {total_chunks}. Логи: {error_log_dir}\n", "stderr"))

                    if len(missing) == total_chunks:
                        self.log_queue.put((f"❌ Файл {file_basename} не синтезирован: упали все чанки. Логи: {error_log_dir}\n", "stderr"))
                        partial_files += 1
                        continue
                    try:
                        self._assemble_and_move_file(task_temp_dir, final_output_path, use_wav, mp3_preset)
                    except Exception as e:
                        self.log_queue.put((f"❌ Файл {file_basename} не собран: {e}\n", "stderr"))
                        continue
                    self.log_queue.put(("✅ Файл успешно обработан и сохранен.\n", "stdout"))
                    successfully_processed_files += 1
                    if missing:
                        partial_files += 1
                finally:
                    for _ in workers:
                        task_queue.put(None)
                    for worker in workers:
                        worker.join()
            finally:
                if os.path.exists(task_temp_dir):
                    shutil.rmtree(task_temp_dir)

        if partial_files > 0:
            self.log_queue.put((f"\n⚠ Завершено с потерями. Файлов с потерями: {partial_files} из {total_files}.\n", "stderr"))
            self.progress_queue.put(("partial", ("batch", partial_files, total_files, None, None)))
        else:
            self.log_queue.put((f"\n🎉 Работа завершена. Успешно обработано файлов: {successfully_processed_files} из {total_files}.\n", "stdout"))
            self.progress_queue.put(("success", successfully_processed_files))

    def _get_cloud_cache_dir(self, output_dir, basename, voice, model="", fmt="mp3", ref_tag=""):
        safe = "".join(c if c.isalnum() else "_" for c in basename)[:32] + "_" + hashlib.sha1(basename.encode("utf-8")).hexdigest()[:8]
        # голос тоже чистим: у HeyGen в поле бывает подпись вида «Надин — жен. (nadine)»,
        # а символы вроде «:» в имени каталога Windows недопустимы
        vid = "".join(c if c.isalnum() else "_" for c in (voice or "default"))[:12] + "_" + hashlib.sha1((voice or "default").encode("utf-8")).hexdigest()[:8]
        # модель в ключе кэша: чанки s2.1-free (OpenRouter) и drama-3 (Fish) не должны смешиваться
        mid = "".join(c if c.isalnum() else "_" for c in (model or "default"))[:24] + "_" + hashlib.sha1((model or "default").encode("utf-8")).hexdigest()[:8]
        # формат тоже в ключе (M7): mp3 и wav — разные контейнеры, смешивать их
        # в одном каталоге нельзя, иначе кэш отдаёт чанк не в том формате.
        fid = (fmt or "mp3").lower()
        # образец клонирования в ключе: у одного и того же текста с разными
        # образцами аудио разное, иначе докачка подменит голос чужим кэшем.
        tag = f"_{ref_tag}" if ref_tag else ""
        return os.path.join(output_dir, self.cloud_cache_subdir, f"{safe}_{vid}_{mid}_{fid}{tag}")

    # --- Общие хелперы кэша докачки (используются обоими cloud-пайплайнами) ---
    def _cache_lookup(self, cache_dir, base, text, ext):
        """Путь к кэшированному аудио, если текст чанка совпадает; иначе None."""
        cache_txt = os.path.join(cache_dir, f"{base}.txt")
        cache_audio = os.path.join(cache_dir, f"{base}.{ext}")
        if not (os.path.isfile(cache_txt) and os.path.isfile(cache_audio)):
            return None
        try:
            with open(cache_txt, encoding="utf-8") as f:
                if f.read() != text:
                    return None
            if os.path.getsize(cache_audio) <= 0:
                return None
        except OSError:
            return None
        return cache_audio

    def _cache_store(self, cache_dir, base, text, src_path, ext):
        """Кладёт аудио и текст чанка в кэш. Сбой записи не роняет синтез."""
        try:
            cache_audio = os.path.join(cache_dir, f"{base}.{ext}")
            shutil.copy2(src_path, cache_audio)
            marker = Path(cache_audio + ".last")
            if os.path.isfile(src_path + ".last"):
                marker.touch()
            else:
                marker.unlink(missing_ok=True)
            with open(os.path.join(cache_dir, f"{base}.txt"), "w", encoding="utf-8") as f:
                f.write(text)
        except OSError:
            pass

    def _cloud_preflight(self, api_key, total_chunks, provider="openrouter"):
        """Проверка лимитов перед стартом. Возвращает (ok, msg)."""
        if provider == "fish":
            # у Fish лимит по одновременным запросам (5/15/50), не по количеству;
            # кредит проверяется самим API (402 при нехватке)
            disp = "Лимиты Fish: 5 одновременных запросов, кредит контролирует API"
            self.ui_set_var(self.cloud_limit_var, disp)
            return True, disp
        try:
            import openrouter_tts
            info = openrouter_tts.check_key(api_key, timeout=8)
            disp = openrouter_tts.format_limit_display(info)
            data = info.get("data", info)
            remaining = data.get("limit_remaining")
            msgs = []
            if remaining is not None and total_chunks > remaining:
                msgs.append(f"Нужно {total_chunks} запросов, осталось {remaining} по ключу")
            # счётчик free-моделей: у него своё окно (сутки UTC) и свой потолок
            free_left = openrouter_tts.free_requests_left(info)
            if free_left is not None:
                if free_left < total_chunks:
                    msgs.append(f"Нужно {total_chunks} запросов, free-моделей на сегодня осталось {free_left}")
            else:
                is_free = data.get("is_free_tier", False)
                daily_limit = 50 if is_free else 1000
                usage_daily = data.get("usage_daily", 0) or 0
                daily_remaining = daily_limit - usage_daily
                if daily_remaining < total_chunks:
                    msgs.append(f"Нужно {total_chunks}, дневной лимит {daily_limit}, осталось сегодня {daily_remaining}")
            if msgs:
                self.ui_set_var(self.cloud_limit_var, disp + " | ⚠ " + "; ".join(msgs))
                self.log_queue.put((f"⚠ Предфлайт: {'; '.join(msgs)} | {disp}\n", "stderr"))
                return False, "; ".join(msgs) + f" | {disp}"
            self.ui_set_var(self.cloud_limit_var, disp)
            return True, disp
        except Exception as e:
            return True, f"предфлайт пропущен: {e}"

    # ---- Cloud ----
    def _process_single_file_cloud(self, input_file_path, max_workers, use_wav, mp3_preset, temp_root_dir, max_chars, api_key, model, voice, provider="openrouter", output_dir=None, ref_audio=None, overwrite=False):
        task_temp_dir = os.path.join(temp_root_dir, f"single_{uuid.uuid4().hex[:8]}_{int(time.time())}")
        os.makedirs(task_temp_dir, exist_ok=True)
        try:
            output_dir = output_dir or ""
            os.makedirs(output_dir, exist_ok=True)
            error_log_dir = os.path.join(output_dir, "error_logs", os.path.splitext(os.path.basename(input_file_path))[0])
            self.log_queue.put((f"\n--- [Cloud] Обработка файла: {os.path.basename(input_file_path)} ---\n", "stdout"))
            try:
                chunks = self._collect_chunks_cloud(input_file_path, max_chars)
            except Exception as e:
                self.log_queue.put((f"❌ Не удалось прочитать файл: {e}\n", "stderr"))
                self.progress_queue.put(("error", f"Не удалось прочитать файл:\n{e}"))
                return
            if not chunks:
                self.log_queue.put(("Файл пуст, обработка завершена.\n", "stdout"))
                self.progress_queue.put(("success", 0))
                return
            total_chunks = len(chunks)
            self.log_queue.put((f"[Cloud] Нарезано {total_chunks} чанков (лимит {max_chars} симв., мердж абзацев)\n", "stdout"))
            self.progress_queue.put(("total_items", total_chunks))
            # предфлайт лимитов
            ok, msg = self._cloud_preflight(api_key, total_chunks, provider=provider)
            if not ok:
                if not self.ui_ask("Лимиты", f"Предупреждение по лимитам:\n{msg}\n\nПродолжить? (часть чанков упадёт, но будет частичный файл и докачка из кэша)"):
                    self.progress_queue.put(("error", f"Прервано по лимитам:\n{msg}"))
                    return
            # кэш для докачки
            basename = os.path.splitext(os.path.basename(input_file_path))[0]
            # формат на проводе и формат файлов чанков (H3/M7)
            ext = _cloud_wire_format(provider, use_wav, model)
            fmt = ext
            ref_tag = hashlib.sha1(ref_audio).hexdigest()[:8] if ref_audio else ""
            cache_dir = self._get_cloud_cache_dir(output_dir, basename, voice, model, fmt, ref_tag)
            os.makedirs(cache_dir, exist_ok=True)
            self.log_queue.put((f"Кэш: {cache_dir}\n", "stdout"))
            # восстановить уже готовые чанки из кэша
            reused = 0
            to_synthesize = []
            for i, ci in enumerate(chunks, start=1):
                base = f"{i:08d}"
                txt_path = os.path.join(task_temp_dir, f"{base}.txt")
                out_path = os.path.join(task_temp_dir, f"{base}.{ext}")
                # если в кэше есть аудио с тем же текстом — копируем
                cache_audio = self._cache_lookup(cache_dir, base, ci['text'], ext)
                if cache_audio:
                    try:
                        shutil.copy2(cache_audio, out_path)
                        if ci["is_last"]:
                            Path(out_path + ".last").touch()
                        with open(txt_path, "w", encoding="utf-8") as f:
                            f.write(ci['text'])
                        reused += 1
                        self.progress_queue.put(("progress_item", 1 / total_chunks))
                        continue
                    except OSError:
                        pass
                to_synthesize.append((i, ci))

            if reused:
                self.log_queue.put((f"↻ Из кэша восстановлено {reused}/{total_chunks} чанков\n", "stdout"))

            task_queue = queue.Queue()
            workers = []
            try:
                from cloud_worker import CloudWorker
                for _ in range(max_workers):
                    w = CloudWorker(api_key, model, voice, fmt, task_queue, self.progress_queue, self.log_queue, error_log_dir,
                                    stop_event=self.stop_event, provider=provider, ref_audio=ref_audio)
                    w.start()
                    workers.append(w)
                self._feed_chunk_tasks(task_queue, chunks, [i for i, _ in to_synthesize], task_temp_dir, ext)
                if to_synthesize:
                    task_queue.join()

                # Авторетрай упавших чанков (один повторный прогон)
                missing = [i for i in range(1, total_chunks + 1) if i not in self._scan_present(task_temp_dir, ext, 44 if ext == "wav" else 500)]
                if missing and not self.stop_event.is_set():
                    self.log_queue.put((f"↻ [Cloud] Повторный прогон {len(missing)} упавших чанков...\n", "stdout"))
                    self._feed_chunk_tasks(task_queue, chunks, missing, task_temp_dir, ext, report_progress=False)
                    task_queue.join()
                # сохранить новые чанки в кэш (в том же формате, в котором синтезированы)
                for i, _ in to_synthesize:
                    base = f"{i:08d}"
                    src = os.path.join(task_temp_dir, f"{base}.{ext}")
                    if os.path.isfile(src):
                        self._cache_store(cache_dir, base, chunks[i-1]['text'], src, ext)

                if self.stop_event.is_set():
                    self.log_queue.put(("⏹ Остановлено; кэш сохранён.\n", "stderr"))
                    return
                present = self._scan_present(task_temp_dir, ext, 44 if ext == "wav" else 500)
                missing = [i for i in range(1, total_chunks+1) if i not in present]
                final_ext = "wav" if use_wav else "mp3"
                self.log_queue.put((f"✅ [Cloud] Синтез завершён. Сборка {final_ext.upper()}... (кэш {reused}, новых {len(to_synthesize)-len(missing)})\n", "stdout"))
                base_filename = os.path.splitext(os.path.basename(input_file_path))[0] + f'.{final_ext}'
                # C1: не перезаписываем готовый результат без явного разрешения
                final_output_path = self._plan_output_path(
                    output_dir or "", "", os.path.splitext(base_filename)[0], final_ext, overwrite)
                all_failed = len(missing) == total_chunks
                if not all_failed:
                    self._assemble_and_move_file(task_temp_dir, final_output_path, use_wav, mp3_preset)
                    try:
                        self.refresh_cloud_limits()
                    except Exception:
                        pass
                if missing:
                    for i in missing:
                        preview = chunks[i-1]['text'][:80].replace('\n',' ')
                        self.log_queue.put((f"  ⚠ Чанк {i} не синтезирован: \"{preview}...\"\n", "stderr"))
                    self.log_queue.put((f"⚠ Пропущено {len(missing)} из {total_chunks}. Логи: {error_log_dir}\nКэш сохранён: {cache_dir} — перезапустите для докачки (лимит сбросится в 00:00 UTC)\n", "stderr"))
                    self.progress_queue.put(("partial", ("single", len(missing), total_chunks, error_log_dir, final_output_path)))
                else:
                    self.log_queue.put((f"\n🎉 [Cloud] Готово: {final_output_path}\nКэш: {cache_dir} (можно удалить)\n", "stdout"))
                    self.progress_queue.put(("success", total_chunks))
            finally:
                for _ in workers:
                    task_queue.put(None)
                for w in workers:
                    w.join()
        finally:
            if os.path.exists(task_temp_dir):
                shutil.rmtree(task_temp_dir)

    def _process_directory_recursively_cloud(self, source_dir, max_workers, use_wav, mp3_preset, temp_root_dir, max_chars, api_key, model, voice, provider="openrouter", output_dir=None, ref_audio=None, overwrite=False):
        self.log_queue.put(("\n--- [Cloud] Рекурсивный поиск файлов ---\n", "stdout"))
        text_extensions = SUPPORTED_BOOK_EXTENSIONS
        files_to_process=[]
        for root,_,files in os.walk(source_dir):
            for file in files:
                if file.lower().endswith(text_extensions):
                    files_to_process.append(os.path.join(root,file))
        files_to_process.sort()
        total_files=len(files_to_process)
        if total_files==0:
            self.log_queue.put((f"В папке '{source_dir}' нет файлов {', '.join(text_extensions)}.\n","stdout"))
            self.progress_queue.put(("success",0)); return
        self.log_queue.put((f"Найдено {total_files} файлов.\n","stdout"))
        # предфлайт по всем файлам
        total_chunks_all = 0
        for fp in files_to_process:
            try:
                total_chunks_all += len(self._collect_chunks_cloud(fp, max_chars))
            except Exception:
                pass
        ok, msg = self._cloud_preflight(api_key, total_chunks_all, provider=provider)
        if not ok:
            if not self.ui_ask("Лимиты", f"На всю папку нужно ~{total_chunks_all} запросов.\n{msg}\n\nПродолжить?"):
                self.progress_queue.put(("error", f"Прервано по лимитам:\n{msg}"))
                return
        successfully_processed_files=0; partial_files=0
        for file_idx, input_file_path in enumerate(files_to_process):
            if self.stop_event.is_set():
                self.log_queue.put(("⏹ [Cloud] Остановка: оставшиеся файлы пропущены.\n", "stderr"))
                break
            self.progress_queue.put(("progress_file",(file_idx+1, total_files)))
            dir_path, file_basename = os.path.split(input_file_path)
            relative_path_from_source = os.path.relpath(dir_path, source_dir)
            task_temp_dir = os.path.join(temp_root_dir, f"batch_{uuid.uuid4().hex[:6]}_{file_idx}_{int(time.time())}")
            os.makedirs(task_temp_dir, exist_ok=True)
            try:
                self.log_queue.put((f"\n--- [Cloud] Файл ({file_idx+1}/{total_files}): {os.path.join(relative_path_from_source, file_basename)} ---\n","stdout"))
                final_output_dir=output_dir or ""
                if relative_path_from_source!='.':
                    final_output_dir=os.path.join(output_dir or "", relative_path_from_source)
                os.makedirs(final_output_dir, exist_ok=True)
                error_log_dir=os.path.join(final_output_dir,"error_logs", os.path.splitext(file_basename)[0])
                try:
                    chunks=self._collect_chunks_cloud(input_file_path, max_chars)
                except Exception as e:
                    self.log_queue.put((f"❌ Не удалось прочитать {file_basename}: {e}\n","stderr")); continue
                if not chunks:
                    self.log_queue.put((f"Файл {file_basename} пуст.\n","stdout")); continue
                total_chunks=len(chunks)
                self.log_queue.put((f"[Cloud] {total_chunks} чанков (мердж).\n","stdout"))
                self.progress_queue.put(("total_items", total_chunks))
                # кэш (mp3 или wav — В2)
                basename = os.path.splitext(file_basename)[0]
                # формат на проводе и формат файлов чанков (H3/M7)
                ext = _cloud_wire_format(provider, use_wav, model)
                fmt = ext
                ref_tag = hashlib.sha1(ref_audio).hexdigest()[:8] if ref_audio else ""
                cache_dir = self._get_cloud_cache_dir(final_output_dir, basename, voice, model, fmt, ref_tag)
                os.makedirs(cache_dir, exist_ok=True)
                reused = 0
                to_synthesize = []
                for i, ci in enumerate(chunks, start=1):
                    base = f"{i:08d}"
                    cache_audio = self._cache_lookup(cache_dir, base, ci['text'], ext)
                    if cache_audio:
                        try:
                            shutil.copy2(cache_audio, os.path.join(task_temp_dir, f"{base}.{ext}"))
                            if ci["is_last"]:
                                Path(os.path.join(task_temp_dir, f"{base}.{ext}.last")).touch()
                            with open(os.path.join(task_temp_dir, f"{base}.txt"), "w", encoding="utf-8") as f:
                                f.write(ci['text'])
                            reused += 1
                            self.progress_queue.put(("progress_item", 1 / max(1, total_chunks)))
                            continue
                        except OSError:
                            pass
                    to_synthesize.append((i, ci))
                if reused:
                    self.log_queue.put((f"↻ Кэш {reused}/{total_chunks}\n","stdout"))
                task_queue=queue.Queue(); workers=[]
                try:
                    from cloud_worker import CloudWorker
                    for _ in range(max_workers):
                        w=CloudWorker(api_key, model, voice, fmt, task_queue, self.progress_queue, self.log_queue, error_log_dir,
                                      stop_event=self.stop_event, provider=provider, ref_audio=ref_audio)
                        w.start(); workers.append(w)
                    self._feed_chunk_tasks(task_queue, chunks, [i for i, _ in to_synthesize], task_temp_dir, ext)
                    if to_synthesize:
                        task_queue.join()
                    # Авторетрай упавших чанков (один повторный прогон)
                    missing=[i for i in range(1, total_chunks+1) if i not in self._scan_present(task_temp_dir, ext, 44 if ext=="wav" else 500)]
                    if missing and not self.stop_event.is_set():
                        self.log_queue.put((f"↻ [Cloud] Повторный прогон {len(missing)} упавших чанков...\n","stdout"))
                        self._feed_chunk_tasks(task_queue, chunks, missing, task_temp_dir, ext, report_progress=False)
                        task_queue.join()
                    # сохранить в кэш (в том же формате, в котором синтезированы)
                    for i, _ in to_synthesize:
                        base=f"{i:08d}"
                        src=os.path.join(task_temp_dir, f"{base}.{ext}")
                        if os.path.isfile(src):
                            self._cache_store(cache_dir, base, chunks[i-1]['text'], src, ext)
                    if self.stop_event.is_set():
                        self.log_queue.put(("⏹ Остановлено; кэш сохранён.\n", "stderr"))
                        return
                    present=self._scan_present(task_temp_dir, ext, 44 if ext=="wav" else 500)
                    missing=[i for i in range(1, total_chunks+1) if i not in present]
                    final_ext="wav" if use_wav else "mp3"
                    # C1: см. локальный batch — без перезаписи готовых файлов
                    final_output_path=self._plan_output_path(
                        output_dir or "", relative_path_from_source,
                        os.path.splitext(file_basename)[0], final_ext, overwrite,
                        source_root=source_dir)
                    if missing:
                        for i in missing:
                            preview=chunks[i-1]['text'][:80].replace('\n',' ')
                            self.log_queue.put((f"  ⚠ Чанк {i}: \"{preview}...\"\n","stderr"))
                    if len(missing)==total_chunks:
                        self.log_queue.put((f"❌ {file_basename}: упали все чанки. Кэш {cache_dir}\n","stderr")); partial_files+=1; continue
                    try:
                        self._assemble_and_move_file(task_temp_dir, final_output_path, use_wav, mp3_preset)
                    except Exception as e:
                        self.log_queue.put((f"❌ {file_basename} не собран: {e}\n","stderr")); continue
                    self.log_queue.put((f"✅ {file_basename} готов. Кэш {cache_dir}\n","stdout"))
                    successfully_processed_files+=1
                    if missing: partial_files+=1
                finally:
                    for _ in workers: task_queue.put(None)
                    for w in workers: w.join()
            finally:
                if os.path.exists(task_temp_dir): shutil.rmtree(task_temp_dir)
        if partial_files>0:
            self.log_queue.put((f"\n⚠ [Cloud] С потерями: {partial_files} из {total_files}. Кэш в {output_dir or ''}/{self.cloud_cache_subdir}/ — перезапустите для докачки\n","stderr"))
            self.progress_queue.put(("partial",("batch",partial_files, total_files, None, None)))
        else:
            self.log_queue.put((f"\n🎉 [Cloud] Готово: {successfully_processed_files} из {total_files}.\n","stdout"))
            self.progress_queue.put(("success", successfully_processed_files))

    def check_queue(self):
        try:
            while True:
                msg_type, msg_data = self.progress_queue.get_nowait()
                if msg_type == "total_items":
                    # Новый файл: сброс ETA-счётчиков
                    self._eta_total = msg_data
                    self._eta_done = 0
                    self._eta_times.clear()
                elif msg_type == "progress_item":
                    current = self.progress_bar.get()
                    try:
                        self._set_progress(current + msg_data)
                    except (ValueError, OverflowError):
                        self._set_progress(1.0)
                    self._update_progress_percent()
                    # ETA по скорости последних чанков
                    self._eta_done += 1
                    now = time.time()
                    self._eta_times.append(now)
                    if self._eta_total > 0 and len(self._eta_times) >= 3:
                        span = self._eta_times[-1] - self._eta_times[0]
                        n = len(self._eta_times) - 1
                        if span > 0 and n > 0:
                            rate = n / span
                            remaining = max(0, self._eta_total - self._eta_done)
                            eta_s = int(remaining / rate)
                            self.status_label.configure(
                                text=f"{self._status_base} · осталось ~{eta_s // 60:02d}:{eta_s % 60:02d}")
                elif msg_type == "progress_file":
                    file_num, total_files = msg_data
                    # Сброс бара на каждом файле — иначе он насыщается после первого (В4)
                    self._set_progress(0)
                    self._status_base = f"Файл {file_num} из {total_files}"
                    self.status_label.configure(text=self._status_base)
                elif msg_type == "partial":
                    kind, count, total, error_log_dir, output_path = msg_data
                    self._set_progress(1.0)
                    if kind == "single":
                        QMessageBox.warning(self, "Часть контента потеряна",
                                            f"Пропущено чанков: {count} из {total}.\n"
                                            f"Итоговый файл: {output_path}\n"
                                            f"Логи упавших чанков: {error_log_dir}")
                    else:
                        QMessageBox.warning(self, "Часть контента потеряна",
                                            f"Файлов с потерями: {count} из {total}.\n"
                                            f"Логи в подпапках error_logs/ рядом с итоговыми файлами.")
                elif msg_type == "success":
                    self._set_progress(1.0)
                    if isinstance(msg_data, int) and self.processing_mode.get() == "batch":
                        QMessageBox.information(self, "Успех", f"Обработка завершена!\nУспешно обработано файлов: {msg_data}")
                    else:
                        QMessageBox.information(self, "Успех", "Обработка завершена!\nИтоговый файл сохранен.")
                elif msg_type == "error":
                    self._set_progress(0)
                    QMessageBox.critical(self, "Ошибка", f"Процесс завершился с ошибкой:\n{msg_data}")
        except queue.Empty:
            pass
        except Exception as exc:  # M: сбой одного обработчика не должен «съедать» остальные статусы
            print(f"[check_queue] ошибка обработки сообщения: {exc}", file=sys.stderr)
        self._finish_queue_if_worker_done()

    def _finish_queue_if_worker_done(self):
        """M: остановить опрос очереди только когда она реально пуста.

        Раньше таймер гасился сразу по завершении потока, и финальные сообщения
        (success/partial/error, предупреждения лог-писателя), ещё лежавшие в
        очереди, не показывались пользователю. Ждём два тика подряд с пустой
        очередью — так гарантированно дочитываем хвост.
        """
        if hasattr(self, 'processing_thread') and self.processing_thread.is_alive():
            self._queue_idle_ticks = 0
            return
        if not self.progress_queue.empty():
            self._queue_idle_ticks = 0
            return
        self._queue_idle_ticks = getattr(self, '_queue_idle_ticks', 0) + 1
        if self._queue_idle_ticks < 2:
            return
        self._queue_timer.stop()
        self.start_button.configure(state="normal")
        try:
            self.stop_button.configure(state="disabled")
        except Exception:
            pass
        # Финальный статус без ETA
        if self._status_base:
            self.status_label.configure(text=self._status_base)


def _crash_log_path() -> str:
    """M4: файл для трейсбеков и сегфолтов (в корне сборки)."""
    for candidate in (ROOT_DIRECTORY, SCRIPT_DIRECTORY, tempfile.gettempdir()):
        path = os.path.join(candidate, "crash.log")
        try:
            with open(path, "a", encoding="utf-8"):
                return path
        except OSError:
            continue
    return os.path.join(tempfile.gettempdir(), "teratts_crash.log")


if __name__ == "__main__":
    # блок исполняется на уровне модуля — global не нужен (и недопустим после присваивания)
    _CRASH_LOG_PATH = _crash_log_path()
    _crash_log = _CRASH_LOG_PATH
    install_crash_handlers(_crash_log, on_fatal=lambda msg: _show_fatal_error("Критическая ошибка", msg))
    qapp = ui.ensure_qapp()
    try:
        app = TTSApp()
    except Exception:
        import traceback
        _show_fatal_error("Не удалось запустить приложение",
                          f"{sanitize_secrets(traceback.format_exc())}\n\nПодробности: {_crash_log}")
        raise
    app.show()
    sys.exit(qapp.exec())