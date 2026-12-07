# -*- coding: utf-8 -*-
"""Тесты чистых функций TeraTTS-GUI (без GUI, без сети, без моделей).

Запуск:
    venv\\Scripts\\python.exe -m pytest tests -q
    (или по-прежнему как обычный скрипт: python tests\\test_chunking.py)
"""
import os
import sys
import tempfile
import time

APP_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "app")
sys.path.insert(0, os.path.abspath(APP_DIR))

import teratts_gui as g  # noqa: E402
import openrouter_tts as o  # noqa: E402
import secrets_utils as su  # noqa: E402


# --- chunk_text: байтовый режим (кириллица = 2 байта/символ) ---
def test_chunk_text_bytes_limit():
    text_ru = ("Абзац с русским текстом для проверки нарезки. " * 30).strip()
    chunks = g.chunk_text(text_ru, 200, return_dict=False)
    assert all(len(c.encode("utf-8")) <= 200 for c in chunks)


def test_chunk_text_bytes_preserves_text():
    text_ru = ("Абзац с русским текстом для проверки нарезки. " * 30).strip()
    chunks = g.chunk_text(text_ru, 200, return_dict=False)
    assert "".join(chunks).replace(" ", "") == text_ru.replace(" ", "")


# --- chunk_text: посимвольный режим (облако) ---
def test_chunk_text_chars_limit():
    chunks_c = g.chunk_text("word " * 300, 100, return_dict=False, limit_mode="chars")
    assert all(len(c) <= 100 for c in chunks_c)


# --- chunk_text_cloud_merged ---
def test_cloud_merge_joins_short_paragraphs():
    short = "\n\n".join(["— Да.", "— Нет.", "— Может быть."] * 10)
    merged = g.chunk_text_cloud_merged(short, 500)
    assert len(merged) < len(short.split("\n\n"))


def test_cloud_merge_splits_long_paragraph():
    merged_long = g.chunk_text_cloud_merged("Длинное предложение номер один. " * 60, 200)
    assert merged_long and all(len(c) <= 200 for c in merged_long)


# --- определение языка и теги ---
def test_detect_chunk_language():
    assert g.detect_chunk_language("Привет, мир!") == "ru"
    assert g.detect_chunk_language("Hello, world!") == "en"


def test_has_balanced_language_tags():
    assert g.has_balanced_language_tags("<ru>привет</ru>")
    assert g.has_balanced_language_tags("<ru>да</ru><en>yes</en>")
    assert not g.has_balanced_language_tags("<ru>привет")
    assert not g.has_balanced_language_tags("обычный текст")


# --- извлечение ID голоса Fish ---
def test_extract_fish_voice_id():
    assert g._extract_fish_voice_id("Рената (eec2d01e5c85475aa56079b965278532)") == "eec2d01e5c85475aa56079b965278532"
    assert g._extract_fish_voice_id("https://fish.audio/m/dabedb41398f4bb4b4e2c79c533c01dd") == "dabedb41398f4bb4b4e2c79c533c01dd"
    assert g._extract_fish_voice_id("default (Fish авто)") is None


def test_normalize_voice():
    assert o._normalize_voice("Имя (41d6b093e3014fb097a0b3eb1749247c)") == "41d6b093e3014fb097a0b3eb1749247c"
    assert o._normalize_voice("default") is None


# --- rate-limiter OpenRouter ---
def test_rate_limiter_allows_initial_requests():
    rl = o.RateLimiter(rpm=20)
    t0 = time.time()
    rl.acquire()
    rl.acquire()
    assert time.time() - t0 < 0.5


def test_rate_limiter_ignores_stale_timestamps():
    rl = o.RateLimiter(rpm=20)
    rl._timestamps = [time.time() - 120] * 20
    t0 = time.time()
    rl.acquire()
    assert time.time() - t0 < 0.5


def test_rate_limiter_reset():
    rl = o.RateLimiter(rpm=20)
    rl.acquire()
    rl.reset()
    assert rl._timestamps == []


# --- пути настроек: roundtrip ---
def test_storable_path_roundtrip():
    abs_p = os.path.join(g.SCRIPT_DIRECTORY, "output", "sub")
    rel = g._to_storable_path(abs_p)
    assert not os.path.isabs(rel)
    back = g._from_storable_path(rel)
    assert os.path.normcase(back) == os.path.normcase(abs_p)


def test_storable_path_keeps_foreign_drive():
    cur_drive = os.path.splitdrive(os.path.abspath(g.ROOT_DIRECTORY))[0].upper()
    foreign = "Z:" if cur_drive != "Z:" else "Y:"
    assert os.path.isabs(g._to_storable_path(f"{foreign}/elsewhere/x"))


# --- лимиты чанков ---
def test_chunk_limits():
    assert g.compute_max_chunk_bytes(1.0) >= 200
    assert g.compute_cloud_max_chars(99999) == 5000
    assert g.compute_cloud_max_chars(10) == 500


# --- H3: формат на проводе зависит от провайдера ---
def test_cloud_wire_format_openrouter_is_always_mp3():
    # OpenRouter документирует только mp3/pcm — "wav" он не понимает.
    assert g._cloud_wire_format("openrouter", use_wav=False) == "mp3"
    assert g._cloud_wire_format("openrouter", use_wav=True) == "mp3"


def test_cloud_wire_format_fish_supports_wav():
    assert g._cloud_wire_format("fish", use_wav=False) == "mp3"
    assert g._cloud_wire_format("fish", use_wav=True) == "wav"


# --- H4: маскирование секретов ---
def test_sanitize_secrets_masks_tokens():
    masked = su.sanitize_secrets(
        "Authorization: Bearer sk-or-v1-abc123def456 and sk-fish-xyz789012345678901234567890")
    assert "abc123def456" not in masked
    assert "xyz789012345678901234567890" not in masked
    assert masked.count("***") == 2


def test_sanitize_secrets_keeps_empty():
    assert su.sanitize_secrets("") == ""


# --- H4/L2: единый приоритет ключей ---
def test_get_secret_explicit_wins(tmp_path, monkeypatch):
    monkeypatch.setenv("SOME_TEST_KEY", "from-env")
    assert su.get_secret("SOME_TEST_KEY", "explicit") == "explicit"


def test_get_secret_prefers_environment(monkeypatch):
    """Переменная окружения важнее .env — ключи живут в одном месте (окружение)."""
    with tempfile.TemporaryDirectory() as tmp:
        env_file = os.path.join(tmp, ".env")
        with open(env_file, "w", encoding="utf-8") as f:
            f.write("SOME_TEST_KEY=from-dotenv\n")
        monkeypatch.setenv("SOME_TEST_KEY", "from-env")
        assert su.get_secret("SOME_TEST_KEY", env_path=env_file) == "from-env"


def test_get_secret_falls_back_to_dotenv(monkeypatch):
    """Если переменной окружения нет — берём из .env (переносимая сборка)."""
    with tempfile.TemporaryDirectory() as tmp:
        env_file = os.path.join(tmp, ".env")
        with open(env_file, "w", encoding="utf-8") as f:
            f.write("SOME_TEST_KEY=from-dotenv\n")
        monkeypatch.delenv("SOME_TEST_KEY", raising=False)
        assert su.get_secret("SOME_TEST_KEY", env_path=env_file) == "from-dotenv"


def test_secret_source_reports_environment(monkeypatch):
    with tempfile.TemporaryDirectory() as tmp:
        env_file = os.path.join(tmp, ".env")
        with open(env_file, "w", encoding="utf-8") as f:
            f.write("SOME_TEST_KEY=from-dotenv\n")
        monkeypatch.setenv("SOME_TEST_KEY", "from-env")
        source, value = su.secret_source("SOME_TEST_KEY", env_path=env_file)
        assert source == "env"
        assert value == "from-env"


def test_get_secret_falls_back_to_environment(monkeypatch):
    monkeypatch.setenv("SOME_TEST_KEY", "from-env")
    assert su.get_secret("SOME_TEST_KEY", env_path="/nonexistent/.env") == "from-env"


def test_read_dotenv_does_not_touch_environ(monkeypatch):
    monkeypatch.delenv("SOME_TEST_KEY", raising=False)
    with tempfile.TemporaryDirectory() as tmp:
        env_file = os.path.join(tmp, ".env")
        with open(env_file, "w", encoding="utf-8") as f:
            f.write("# comment\nSOME_TEST_KEY=value\n\nOTHER=2\n")
        values = su.read_dotenv(env_file)
    assert values["SOME_TEST_KEY"] == "value"
    assert values["OTHER"] == "2"
    assert "SOME_TEST_KEY" not in os.environ


def test_subprocess_env_has_no_api_keys():
    env = su.subprocess_env()
    assert not any(k.upper().endswith("_API_KEY") for k in env)


# --- H1: снимок настроек не читает tkinter из фонового потока ---
def test_synth_settings_is_a_plain_snapshot():
    fields = g.SynthSettings.__dataclass_fields__
    for required in ("processing_mode", "source_path", "output_dir", "backend", "max_workers"):
        assert required in fields


def test_worker_signature_takes_settings():
    import inspect
    params = list(inspect.signature(g.TTSApp.run_synthesis_worker).parameters)
    assert params[:2] == ["self", "settings"]


# --- HeyGen: распознавание модели, формат на проводе, голоса ---
def test_is_heygen_model():
    assert g._is_heygen_model("heygen/heygen-voice-1-turbo:free")
    assert g._is_heygen_model("  HeyGen/heygen-voice-1")
    assert not g._is_heygen_model("fish-audio/s2.1-pro-free:free")
    assert not g._is_heygen_model("fish-audio/s3-pro:free")
    assert not g._is_heygen_model("")
    assert not g._is_heygen_model("other/heygen-wrapper")


def test_openrouter_models_include_s3_pro():
    assert "fish-audio/s3-pro:free" in g.OPENROUTER_MODELS
    for slug in g.OPENROUTER_MODELS:
        assert slug in g.OPENROUTER_MODEL_TITLES


def test_cloud_wire_format_heygen_is_wav():
    # HeyGen отдаёт только pcm → чанк на диске wav (иначе сигнатура не сойдётся)
    assert g._cloud_wire_format("openrouter", False, "heygen/heygen-voice-1") == "wav"
    assert g._cloud_wire_format("openrouter", True, "heygen/heygen-voice-1") == "wav"
    # Fish через OpenRouter — по-прежнему mp3 на проводе
    assert g._cloud_wire_format("openrouter", False, "fish-audio/s2.1-pro-free:free") == "mp3"
    assert g._cloud_wire_format("openrouter", True, "fish-audio/s2.1-pro-free:free") == "mp3"
    assert g._cloud_wire_format("openrouter", False, "fish-audio/s3-pro:free") == "mp3"
    assert g._cloud_wire_format("openrouter", True, "fish-audio/s3-pro:free") == "mp3"
    # прямой Fish — как и раньше
    assert g._cloud_wire_format("fish", False) == "mp3"
    assert g._cloud_wire_format("fish", True) == "wav"


def test_heygen_voice_labels_map_to_api_slugs():
    """Подписи в GUI должны извлекаться в реальные ID модели."""
    for label in g.HEYGEN_VOICES_RU:
        slug = g._extract_heygen_voice(label)
        assert slug in o.HEYGEN_VOICES, f"{label} → {slug!r} нет в HEYGEN_VOICES"
    assert g._extract_heygen_voice("Надин — жен. (nadine)") == "nadine"
    assert g._extract_heygen_voice("") == ""


def test_heygen_voice_normalization_rejects_unknown():
    assert o.normalize_heygen_voice("Надин (nadine)") == "nadine"
    assert o.normalize_heygen_voice("gareth") == "gareth"
    assert o.normalize_heygen_voice("") == ""
    # неизвестный голос → пусто, синтез уйдёт на дефолтный, а не получит 400
    assert o.normalize_heygen_voice("Мусор (nope)") == ""


def test_wire_format_helper():
    assert o.wire_format("heygen/heygen-voice-1", "mp3") == "pcm"
    assert o.wire_format("fish-audio/s1", "mp3") == "mp3"


def test_heygen_pcm_wrapped_into_wav():
    import io
    import wave
    pcm = b"\x00\x01" * 1000
    data = o._pcm_to_wav(pcm, 44100, 1)
    assert data[:4] == b"RIFF" and data[8:12] == b"WAVE"
    with wave.open(io.BytesIO(data), "rb") as w:
        assert (w.getnchannels(), w.getframerate(), w.getsampwidth()) == (1, 44100, 2)
        assert w.getnframes() == 1000
    # параметры берутся из Content-Type, иначе — 44.1 кГц mono
    assert o._pcm_params("audio/pcm;rate=24000;channels=2") == (24000, 2)
    assert o._pcm_params("") == (o.HEYGEN_SAMPLE_RATE, 1)


def test_heygen_garbage_response_is_retryable():
    """200 с JSON-телом не должен стать «аудио»."""
    try:
        o._pcm_response_to_wav(b'{"error":"quota"}', "audio/pcm")
    except o._RetryableResponseError:
        pass
    else:
        raise AssertionError("JSON-тело принято за PCM")
    # нечётная длина — тоже не PCM (16-битные сэмплы)
    try:
        o._pcm_response_to_wav(b"\x01\x02\x03", "audio/pcm")
    except o._RetryableResponseError:
        pass
    else:
        raise AssertionError("обрезанный сэмпл принят за PCM")


def test_heygen_char_limit_checked_before_network():
    """5001 символ → локальная ошибка, без запроса к API (проверка идёт до ключа)."""
    try:
        o.synthesize_chunk("а" * (o.HEYGEN_MAX_CHARS + 1),
                           api_key="sk-or-v1-test",
                           model="heygen/heygen-voice-1-turbo:free")
    except ValueError as e:
        assert "5000" in str(e)
    else:
        raise AssertionError("превышение лимита символов не отловлено")


def test_ref_audio_size_guard():
    old = o.MAX_REF_AUDIO_BYTES
    o.MAX_REF_AUDIO_BYTES = 4
    try:
        try:
            o.synthesize_chunk("тест", api_key="sk-or-v1-test",
                               model="heygen/heygen-voice-1-turbo:free",
                               ref_audio=b"12345")
        except ValueError as e:
            assert "Образец" in str(e)
        else:
            raise AssertionError("слишком большой образец не отловлен")
    finally:
        o.MAX_REF_AUDIO_BYTES = old


def test_cache_dir_separates_voices_by_ref_sample():
    """Разный образец → разный каталог кэша, иначе докачка подменит голос."""
    class _Stub:
        cloud_cache_subdir = ".cloud_cache"
    make = g.TTSApp._get_cloud_cache_dir
    a = make(_Stub(), "out", "book", "", "heygen/heygen-voice-1", "wav", "aaaa1111")
    b = make(_Stub(), "out", "book", "", "heygen/heygen-voice-1", "wav", "bbbb2222")
    c = make(_Stub(), "out", "book", "", "heygen/heygen-voice-1", "wav")
    assert a != b and a != c and b != c
    assert a.endswith("_aaaa1111") and c.endswith("_wav")


if __name__ == "__main__":
    failures = []
    for name, func in sorted(globals().items()):
        if name.startswith("test_") and callable(func):
            try:
                func()
                print(f"OK   {name}")
            except AssertionError as exc:
                print(f"FAIL {name}: {exc}")
                failures.append(name)
    print()
    if failures:
        print(f"ПРОВАЛЕНО: {len(failures)} -> {failures}")
        sys.exit(1)
    print("Все тесты пройдены.")
