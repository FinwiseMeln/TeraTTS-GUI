#!/usr/bin/env python3
"""Standalone ONNX Runtime command-line inference for the encoder-free release."""

from __future__ import annotations

import json
import math
import os
import re
import unicodedata
import warnings
import wave
from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import onnxruntime as ort

try:  # Local CLI import and Hugging Face remote-code package import.
    from .teratts_ruaccent import RUAccent, clear_ruaccent_cache, get_cached_ruaccent
except ImportError:  # pragma: no cover - exercised by ``python teratts.py``.
    from teratts_ruaccent import RUAccent, clear_ruaccent_cache, get_cached_ruaccent

try:
    from .text_normalizer import expand_russian_constructs, normalize_stress_marks
except ImportError:  # pragma: no cover
    from text_normalizer import expand_russian_constructs, normalize_stress_marks

SAMPLE_RATE = 44_100
SAMPLES_PER_COMPRESSED_FRAME = 3_072
VOCODER_CONTEXT_FRAMES = 20
DEFAULT_STREAM_CHUNK_FRAMES = 16
# Внутреннее ускорение модели: итоговая скорость = пользовательский
# duration_scale с учётом этого коэффициента (SPEED делит длительность).
SPEED = 1.05
SEED = 1234
# Небольшой запас хвоста (35 мс), чтобы финальные согласные («-ть», «-сь», «-к») не срезались.
TAIL_MARGIN_SECONDS = 0.035
# Плавное сглаживание краёв чанка (6 мс косинусного micro-fade) против щелчков на стыках.
EDGE_FADE_SAMPLES = round(0.006 * SAMPLE_RATE)

# Максимальная длина текста для одного вызова синтеза.  Латент и waveform
# аллоцируются целиком (≈176 КБ на секунду аудио), поэтому без предела очень
# длинный текст приводит к OOM.  GUI режет текст на чанки по ~300 символов;
# этот лимит защищает публичный API generate_speech()/generate_speech_stream().
MAX_TEXT_CHARS = 5_000
RUSSIAN_TAG = re.compile(r"<ru>(.*?)</ru>", flags=re.DOTALL)
LANGUAGE_TAG = re.compile(r"<(ru|en)>(.*?)</\1>", flags=re.DOTALL)
LANGUAGE_TAG_TOKEN = re.compile(r"<(/?)([a-z]{2})>")
TAGGED_NUMBER = re.compile(r"(?<![\d.])[-−]?\d+(?:[.,]\d+)?(?![\w])")
PUNCTUATION_NEEDS_SPACE = re.compile(r"[,.!?;:…](?=[^\s<])")
NUMBER_NEEDS_SPACE = re.compile(r"(?<=\d)(?=[A-Za-zА-Яа-яЁё])")
# Типографские символы, отсутствующие в unicode_indexer.json, приводим к
# поддерживаемым эквивалентам без потери смысла и лишних RuntimeWarning.
_TYPOGRAPHY_TRANSLATION = str.maketrans(
    {
        "\u00ad": "",   # мягкий перенос (soft hyphen)
        "\u200b": "",   # zero-width space
        "\u200c": "",   # ZWNJ
        "\u200d": "",   # ZWJ
        "\ufeff": "",   # BOM
        "\u00a0": " ",  # неразрывный пробел
        "\u202f": " ",  # узкий неразрывный пробел
        "\u2009": " ",  # тонкий пробел
        "\u2019": "'",  # правый типографский апостроф ’
        "\u2018": "'",  # левый типографский апостроф ‘
        "\u201b": "'",  # ‛
        "\u02bc": "'",  # модификатор-апостроф ʼ
        "\u00b4": "'",  # акут ´
        "\u201c": '"',  # “
        "\u201d": '"',  # ”
        "\u201e": '"',  # „
        "\u201f": '"',  # ‟
        "\u2039": "«",  # ‹
        "\u203a": "»",  # ›
        "\u2010": "-",  # дефис ‐
        "\u2011": "-",  # неразрывный дефис ‑
        "\u2012": "-",  # цифровое тире ‒
        "\u2015": "-",  # горизонтальная черта ―
    }
)


def prepare_raw_text(raw_text: str) -> tuple[str, str]:
    model_text = unicodedata.normalize("NFKD", raw_text)
    return model_text, model_text.replace("+", "")


def _add_punctuation_spaces(text: str) -> str:
    """Separate punctuation without splitting decimal literals or closing tags."""
    # Троеточие (… или 2+ точки) сводится к одной точке с пробелом: символ
    # U+2026 отсутствует в словаре модели и был бы выброшен фильтром,
    # а ". . ." читалось бы как три отдельных точки.
    text = re.sub(r"\u2026+|[.…]{2,}", ".", text)

    def space_after(match: re.Match[str]) -> str:
        punctuation = match.group(0)
        index = match.start()
        previous = text[index - 1] if index else ""
        following = text[index + 1] if index + 1 < len(text) else ""
        if punctuation in ".," and previous.isdigit() and following.isdigit():
            return punctuation
        return punctuation + " "

    return PUNCTUATION_NEEDS_SPACE.sub(space_after, text)


def _clean_spans(text: str) -> str:
    """Normalize characters, dates, abbreviations, units, and symbols inside language tags."""

    def _clean_content(content: str, language: str) -> str:
        # Markdown links "[text](url)" keep their label; bare "[n]" refs too.
        content = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", content)
        content = re.sub(r"\[(\d+)\]", r"\1", content)
        content = re.sub(r"[\[\]#>*`~_]", "", content)
        content = content.translate(_TYPOGRAPHY_TRANSLATION)

        if language == "ru":
            content = expand_russian_constructs(content, expand_numbers=True)
            content = (
                content.replace("\u2014", "-")
                .replace("\u2013", "-")
                .replace("\u2212", "-")
                .replace("\u2192", " - ")
            )
        else:
            content = re.sub(r"([A-Za-z])(\d)", r"\1 \2", content)
            content = (
                content.replace("\u2014", "-")
                .replace("\u2013", "-")
                .replace("\u2212", "-")
                .replace("\u2192", " - ")
            )
            content = re.sub(r"(\d+)\s*%", r"\1 percent", content)
            content = re.sub(r"([-−+]?\d+)\s*°\s*[CFcf]?\b", r"\1 degrees", content)
            content = re.sub(r"\$\s*(\d+(?:[.,]\d+)?)", r"\1 dollars", content)
            content = re.sub(r"€\s*(\d+(?:[.,]\d+)?)", r"\1 euros", content)
            content = re.sub(r"(\d+(?:[.,]\d+)?)\s*€", r"\1 euros", content)
            content = re.sub(r"№\s*(\d+)", r"number \1", content)
            content = re.sub(r"(\d+)\s*/\s*(\d+)", r"\1 out of \2", content)
            content = re.sub(r"/\s*min\b", " per minute", content)
            content = content.replace("/", " ")
            content = content.replace("=", " equals ")
            content = re.sub(r"(?<=\d)\s*\+\s*(?=\d)", " plus ", content)
        return content

    def expand_span(match: re.Match[str]) -> str:
        language, content = match.groups()
        return f"<{language}>{_clean_content(content, language)}</{language}>"

    return LANGUAGE_TAG.sub(expand_span, text)


def validate_language_tags(text: str) -> None:
    """Require balanced ``<ru>`` / ``<en>`` spans for all public synthesis."""
    tokens = list(LANGUAGE_TAG_TOKEN.finditer(text))
    if not tokens or not LANGUAGE_TAG.search(text):
        raise ValueError(
            "text must contain a language tag: wrap text in <ru>...</ru> or <en>...</en>"
        )
    stack: list[str] = []
    for token in tokens:
        closing, language = token.groups()
        if language not in {"ru", "en"}:
            raise ValueError(f"unsupported language tag <{language}>; use <ru> or <en>")
        if not closing:
            stack.append(language)
        elif not stack or stack.pop() != language:
            raise ValueError("language tags must be balanced: use <ru>...</ru> or <en>...</en>")
    if stack:
        raise ValueError("language tags must be balanced: use <ru>...</ru> or <en>...</en>")
    # Angle brackets that did not form a valid tag would be accepted by the
    # character vocabulary but are not meaningful model input.
    if "<" in LANGUAGE_TAG_TOKEN.sub("", text) or ">" in LANGUAGE_TAG_TOKEN.sub("", text):
        raise ValueError("invalid language tags; use only <ru>...</ru> or <en>...</en>")


def _skip_unsupported_characters(
    text: str,
    indexer: "UnicodeIndexer",
    *,
    preserve_digits: bool = False,
) -> str:
    """Return supported text and issue one clear warning for skipped characters."""
    kept: list[str] = []
    skipped: list[str] = []
    for character in text:
        encoded = unicodedata.normalize("NFKD", character)
        supported = bool(encoded) and all(
            (indexer.table[ord(item)] if ord(item) < 65_536 else -1) >= 0
            for item in encoded
        )
        # preserve_digits только для ASCII 0-9, иначе арабские/fullwidth проскочат и упадут позже
        is_ascii_digit = preserve_digits and character in "0123456789"
        if not supported and not is_ascii_digit:
            skipped.append(character)
        else:
            kept.append(character)
    if skipped:
        labels = ", ".join(
            f"{character!r} (U+{ord(character):04X})" for character in sorted(set(skipped))
        )
        warnings.warn(
            f"skipped unsupported characters not present in the TeraTTS vocabulary: {labels}",
            RuntimeWarning,
            stacklevel=2,
        )
    return "".join(kept)


def normalize_input_text(raw_text: str, indexer: "UnicodeIndexer") -> str:
    """Normalize spacing and skip unsupported vocabulary characters with a warning."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise ValueError("text must not be empty; use <ru>...</ru> or <en>...</en>")
    # Сохраняем комбинируемые знаки ударения U+0301 до фильтра неподдерживаемых символов
    raw_text = normalize_stress_marks(raw_text)
    text = unicodedata.normalize("NFC", raw_text)
    validate_language_tags(text)
    # Удаляем URL-адреса до расстановки пробелов после знаков препинания
    text = re.sub(r"https?://[^\s<>]+", "", text)
    text = re.sub(r"\bwww\.[^\s<>]+", "", text)
    # Сначала раскрываем даты, время, сокращения, единицы и числа в <ru>/<en>,
    # чтобы _add_punctuation_spaces не рвал «14:30», «1995 г.», «и т.д.» и «27.11.2026».
    text = _clean_spans(text)
    text = _add_punctuation_spaces(text)
    text = NUMBER_NEEDS_SPACE.sub(" ", text)
    # Digits are retained only long enough for tagged ``num2words`` expansion;
    # any remaining unsupported digits are skipped after that expansion.
    text = _skip_unsupported_characters(text, indexer, preserve_digits=True)
    # Удаление неподдерживаемых символов оставляет двойные пробелы — сжимаем их.
    text = re.sub(r" {2,}", " ", text)
    validate_language_tags(text)
    return text


def load_ruaccent(
    *,
    model_size: str = "turbo3.1",
    device: str = "CPU",
    workdir: Path | None = None,
    mode: str = "full",
) -> object:
    """Load the bundled RUAccent-derived ONNX models (cached across calls)."""
    if workdir is None:
        raise ValueError("load_ruaccent requires the release's ruaccent asset directory")
    return get_cached_ruaccent(
        str(Path(workdir).resolve()),
        model_size=model_size,
        device=device,
        mode=mode,
    )


def add_russian_stress(text: str, accentizer: object | None) -> str:
    """Fill stress marks in ``<ru>`` spans while preserving manual per-word markers."""
    if accentizer is None:
        return text

    def accent(match: re.Match[str]) -> str:
        content = match.group(1)
        content = normalize_stress_marks(content)
        # Наш встроенный RUAccent сохраняет ручные '+' на отдельных словах,
        # расставляя ударения и 'ё' на всех остальных словах фрагмента!
        if isinstance(accentizer, RUAccent):
            return f"<ru>{accentizer.process_all(content)}</ru>"
        if "+" in content:
            return f"<ru>{content}</ru>"
        # duck-typed акцентолог: у сторонних реализаций бывает только process_all
        process_all = accentizer.process_all  # type: ignore[attr-defined]
        return f"<ru>{process_all(content)}</ru>"

    return RUSSIAN_TAG.sub(accent, text)


def expand_tagged_numbers(text: str) -> str:
    """Spell out numeric literals inside ``<ru>`` and ``<en>`` text spans.

    Language tags are intentionally required: this avoids guessing a language
    for bare text or for identifiers such as versions and file names.
    """
    spans = list(LANGUAGE_TAG.finditer(text))
    if not any(TAGGED_NUMBER.search(match.group(2)) for match in spans):
        return text
    try:
        from num2words import num2words
    except ImportError as error:
        raise RuntimeError(
            "number expansion requires num2words; install the model requirements"
        ) from error

    def _parse_literal(lit: str, lang: str) -> int | float:
        lit = lit.replace("−", "-").replace("\xa0", "").replace(" ", "")
        if lang == "ru":
            if "," in lit:
                # запятая — десятичная, точки — тысячи
                lit = lit.replace(".", "")
                lit = lit.replace(",", ".")
            elif "." in lit:
                parts = lit.split(".")
                # Разделителем тысяч без запятой считаем только 2+ группы по 3 цифры (1.000.000),
                # иначе 1.250 или 3.14 — десятичное число!
                if (
                    len(parts) >= 3
                    and parts[0].lstrip("-").isdigit()
                    and all(len(p) == 3 and p.isdigit() for p in parts[1:])
                ):
                    lit = lit.replace(".", "")
        else:
            # en: запятые — тысячи
            lit = lit.replace(",", "")
        if "." in lit:
            return float(lit)
        return int(lit)

    def expand_span(match: re.Match[str]) -> str:
        language, content = match.groups()

        def expand_number(number: re.Match[str]) -> str:
            literal = number.group(0)
            value = _parse_literal(literal, language)
            words = str(num2words(value, lang=language))
            if language == "ru":
                words = re.sub(r"\bодна\s+(тысяч[аиуе]\b)", r"\1", words)
            return words

        return f"<{language}>{TAGGED_NUMBER.sub(expand_number, content)}</{language}>"

    return LANGUAGE_TAG.sub(expand_span, text)


def normalize_text(loaded: "LoadedTTS", text: str) -> str:
    """Return the exact text tensorized by the text encoder for an utterance."""
    normalized_input = normalize_input_text(text, loaded.indexer)
    expanded_text = _skip_unsupported_characters(
        expand_tagged_numbers(normalized_input), loaded.indexer
    )
    model_text, _ = prepare_raw_text(add_russian_stress(expanded_text, loaded.accentizer))
    return model_text


class UnicodeIndexer:
    def __init__(self, indexer_path: Path):
        self.table = json.loads(indexer_path.read_text(encoding="utf-8"))
        if len(self.table) != 65_536:
            raise ValueError("unicode_indexer.json must have 65,536 entries")

    def batch(self, text: str) -> tuple[np.ndarray, np.ndarray]:
        ids = []
        for character in text:
            token = self.table[ord(character)] if ord(character) < 65_536 else -1
            if token < 0:
                raise ValueError(
                    f"unsupported character {character!r} (U+{ord(character):04X})"
                )
            ids.append(token)
        if not ids:
            raise ValueError("text produced no tokens")
        values = np.asarray(ids, dtype=np.int64)[None, :]
        return values, np.ones((1, 1, values.shape[1]), dtype=np.float32)


def _apply_edge_fade(samples: np.ndarray, fade_samples: int = EDGE_FADE_SAMPLES) -> np.ndarray:
    """Применяет мягкий полукосинусный micro-fade по краям чанка для бесшовной склейки."""
    if samples.size < 4 or fade_samples <= 0:
        return samples
    n = min(fade_samples, samples.size // 4)
    if n < 2:
        return samples
    out = samples.astype(np.float32, copy=True)
    ramp = (0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, n, dtype=np.float32))))
    out[:n] *= ramp
    out[-n:] *= ramp[::-1]
    return out


def write_wav(path: Path, samples: np.ndarray) -> None:
    pcm16 = np.clip(samples, -1.0, 1.0)
    pcm16 = np.rint(pcm16 * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(SAMPLE_RATE)
        output.writeframes(pcm16.tobytes())


def play_stream(
    chunks: Iterator[np.ndarray], *, device: int | str | None = None
) -> None:
    """Play streamed mono float32 chunks through a Windows/Linux/macOS device."""
    try:
        import sounddevice as sd
    except ImportError as error:
        raise RuntimeError(
            "stream playback requires sounddevice; install the project's audio extra"
        ) from error

    with sd.RawOutputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="int16",
        device=device,
    ) as output:
        for chunk in chunks:
            pcm16 = np.rint(np.clip(chunk, -1.0, 1.0) * 32767.0).astype("<i2")
            output.write(pcm16.tobytes())


def _cpu_thread_count(
    execution_providers: tuple[str, ...], threads: int | None
) -> int | None:
    """Choose CPU inference parallelism, defaulting to physical-core scale."""
    if "CPUExecutionProvider" not in execution_providers:
        return None
    if threads is not None:
        if threads < 1:
            raise ValueError("threads must be positive")
        return threads

    available = os.cpu_count() or 1
    return max(1, available // 2)


_CUDA_DLLS_PREPARED = False


def _ensure_cuda_dlls() -> None:
    """Preload CUDA 12 / cuDNN 9 DLLs on Windows before creating CUDA sessions."""
    global _CUDA_DLLS_PREPARED
    if _CUDA_DLLS_PREPARED:
        return
    _CUDA_DLLS_PREPARED = True

    if os.name == "nt":
        candidate_bins: list[Path] = []
        cuda_12_4 = os.environ.get("CUDA_PATH_V12_4")
        if cuda_12_4:
            candidate_bins.append(Path(cuda_12_4) / "bin")
        cuda_root = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA")
        if cuda_root.is_dir():
            for entry in sorted(cuda_root.glob("v12.*"), reverse=True):
                candidate_bins.append(entry / "bin")

        current_path = os.environ.get("PATH", "")
        added_paths: list[str] = []
        for bin_dir in candidate_bins:
            if bin_dir.is_dir():
                bin_str = str(bin_dir)
                if bin_str not in current_path:
                    added_paths.append(bin_str)
                if hasattr(os, "add_dll_directory"):
                    try:
                        os.add_dll_directory(bin_str)
                    except OSError:
                        pass
        if added_paths:
            os.environ["PATH"] = os.pathsep.join(added_paths) + os.pathsep + current_path

    preload = getattr(ort, "preload_dlls", None)
    if callable(preload):
        try:
            preload(cuda=True, cudnn=True)
        except Exception:
            pass


def is_cuda_available() -> bool:
    """Return True if ONNX Runtime can use CUDAExecutionProvider."""
    _ensure_cuda_dlls()
    return "CUDAExecutionProvider" in ort.get_available_providers()


@lru_cache(maxsize=12)
def _cached_session(
    model_path: str,
    execution_providers: tuple[str, ...],
    cpu_threads: int | None,
    revision: tuple[int, int],
) -> ort.InferenceSession:
    del revision  # It is part of the cache key so replaced model files reload.
    options = ort.SessionOptions()
    if cpu_threads is not None:
        options.intra_op_num_threads = cpu_threads
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return ort.InferenceSession(model_path, sess_options=options, providers=list(execution_providers))


def session(
    models: Path,
    name: str,
    execution_providers: list[str],
    *,
    threads: int | None = None,
) -> ort.InferenceSession:
    """Load a reusable session, reloading automatically after a file swap."""
    model_path = (models / name).resolve()
    if not model_path.is_file():
        raise FileNotFoundError(f"Модель не найдена: {model_path} (ожидался {name})")
    try:
        stamp = model_path.stat()
    except OSError as e:
        raise FileNotFoundError(f"Не удалось прочитать модель {model_path}: {e}") from e
    providers = tuple(execution_providers)
    try:
        return _cached_session(
            str(model_path),
            providers,
            _cpu_thread_count(providers, threads),
            (stamp.st_mtime_ns, stamp.st_size),
        )
    except Exception:
        # не кэшировать полумертвую сессию
        _cached_session.cache_clear()
        raise


def clear_session_cache() -> None:
    """Release cached ONNX and RUAccent sessions, useful before an in-place model swap."""
    _cached_session.cache_clear()
    clear_ruaccent_cache()


@dataclass(frozen=True)
class LoadedTTS:
    """Reusable encoder-free TTS runtime loaded from one release directory."""

    release: Path
    model: str
    text_encoder: ort.InferenceSession
    duration_predictor: ort.InferenceSession
    sampler: ort.InferenceSession
    vocoder: ort.InferenceSession
    indexer: UnicodeIndexer
    accentizer: object | None


def load_model(
    release: Path,
    *,
    model: str = "distilled",
    provider: str = "CPUExecutionProvider",
    threads: int | None = None,
    russian_stress: bool = True,
    ruaccent_model_size: str = "turbo3.1",
    ruaccent_device: str = "CPU",
    ruaccent_workdir: Path | None = None,
    ruaccent_mode: str = "full",
) -> LoadedTTS:
    """Load reusable ONNX sessions; call once before generating many utterances."""
    if model not in {"teacher", "distilled"}:
        raise ValueError("model must be 'teacher' or 'distilled'")
    release = release.resolve()
    models = release / "models"
    if provider == "CUDAExecutionProvider":
        _ensure_cuda_dlls()
    if provider not in ort.get_available_providers():
        warnings.warn(
            f"Провайдер {provider} недоступен, fallback на CPUExecutionProvider",
            RuntimeWarning,
            stacklevel=2,
        )
        provider = "CPUExecutionProvider"
    providers = (
        ["CUDAExecutionProvider", "CPUExecutionProvider"]
        if provider == "CUDAExecutionProvider"
        else [provider]
    )
    sampler_name = (
        "sampler_teacher_8step.onnx"
        if model == "teacher"
        else "sampler_distilled_cfg3_8step.onnx"
    )
    return LoadedTTS(
        release=release,
        model=model,
        text_encoder=session(models, "text_encoder.onnx", providers, threads=threads),
        duration_predictor=session(
            models, "duration_predictor.onnx", providers, threads=threads
        ),
        sampler=session(models, sampler_name, providers, threads=threads),
        vocoder=session(models, "vocoder.onnx", providers, threads=threads),
        indexer=UnicodeIndexer(release / "unicode_indexer.json"),
        accentizer=(
            load_ruaccent(
                model_size=ruaccent_model_size,
                device=ruaccent_device,
                workdir=ruaccent_workdir or release / "ruaccent",
                mode=ruaccent_mode,
            )
            if russian_stress
            else None
        ),
    )


def iter_vocoder_audio(
    vocoder: ort.InferenceSession,
    latent: np.ndarray,
    *,
    chunk_frames: int = DEFAULT_STREAM_CHUNK_FRAMES,
    maximum_samples: int | None = None,
) -> Iterator[np.ndarray]:
    """Decode a latent in causal overlap-save chunks."""
    if latent.ndim != 3 or latent.shape[:2] != (1, 144):
        raise ValueError("streaming expects latent shape [1, 144, frames]")
    if chunk_frames < 1:
        raise ValueError("chunk_frames must be positive")
    if latent.shape[2] < 1:
        raise ValueError("latent must have at least 1 frame")

    total_frames = latent.shape[-1]
    full_samples = total_frames * SAMPLES_PER_COMPRESSED_FRAME
    if maximum_samples is None:
        maximum_samples = full_samples
    maximum_samples = max(0, min(int(maximum_samples), full_samples))

    emitted = 0
    for start in range(0, total_frames, chunk_frames):
        end = min(start + chunk_frames, total_frames)
        input_start = max(0, start - VOCODER_CONTEXT_FRAMES)
        decoded = vocoder.run(None, {"latent": latent[..., input_start:end]})[0]
        if decoded.ndim != 2 or decoded.shape[0] != 1:
            raise ValueError("vocoder returned an unexpected waveform shape")
        decoded = decoded[0]
        discard = (start - input_start) * SAMPLES_PER_COMPRESSED_FRAME
        new_samples = (end - start) * SAMPLES_PER_COMPRESSED_FRAME
        chunk = decoded[discard : discard + new_samples]
        if chunk.shape[0] != new_samples:
            raise ValueError("vocoder returned fewer samples than its latent input requires")

        remaining = maximum_samples - emitted
        if remaining <= 0:
            break
        chunk = chunk[:remaining]
        if chunk.size:
            emitted += chunk.size
            yield chunk


def _generate_latent(
    loaded: LoadedTTS,
    text: str,
    voice: str,
    duration_scale: float,
    *,
    guidance: float,
    seed: int,
) -> tuple[ort.InferenceSession, np.ndarray, int]:
    if not math.isfinite(guidance) or guidance < 0:
        raise ValueError("guidance must be finite and non-negative")
    if not math.isfinite(duration_scale) or duration_scale <= 0:
        raise ValueError("duration_scale must be finite and positive")
    if len(text) > MAX_TEXT_CHARS:
        raise ValueError(
            f"text is too long: {len(text)} characters (limit {MAX_TEXT_CHARS}); "
            "split the text into chunks before synthesis"
        )
    voice_dir = loaded.release / "styles" / voice
    if not voice_dir.is_dir():
        choices = ", ".join(
            path.name
            for path in sorted((loaded.release / "styles").glob("*"))
            if path.is_dir()
        )
        raise ValueError(f"unknown voice {voice!r}; choices: {choices or '(none)'}")
    try:
        style_ttl = np.load(voice_dir / "style_ttl.npy", allow_pickle=False).astype(np.float32, copy=False)
        style_dp = np.load(voice_dir / "style_dp.npy", allow_pickle=False).astype(np.float32, copy=False)
    except FileNotFoundError as e:
        raise FileNotFoundError(f"Файлы стиля голоса {voice!r} не найдены в {voice_dir}: {e}") from e
    if style_ttl.shape != (1, 50, 256) or style_dp.shape != (1, 8, 16):
        raise ValueError("style assets have unexpected shapes")

    model_text = normalize_text(loaded, text)
    duration_text = model_text.replace("+", "")
    text_ids, text_mask = loaded.indexer.batch(model_text)
    duration_ids, duration_mask = loaded.indexer.batch(duration_text)
    text_emb = loaded.text_encoder.run(
        None,
        {
            "text_ids": text_ids,
            "style_ttl": style_ttl,
            "text_mask": text_mask,
        },
    )[0]
    raw_duration = loaded.duration_predictor.run(
        None,
        {
            "text_ids": duration_ids,
            "style_dp": style_dp,
            "text_mask": duration_mask,
        },
    )[0]
    duration_seconds = float(raw_duration[0]) * duration_scale / SPEED
    if not math.isfinite(duration_seconds) or duration_seconds <= 0:
        raise ValueError("duration predictor returned a non-positive duration")
    padded_seconds = duration_seconds + TAIL_MARGIN_SECONDS
    latent_length = max(
        1, math.ceil(padded_seconds * SAMPLE_RATE / SAMPLES_PER_COMPRESSED_FRAME)
    )
    latent_mask = np.ones((1, 1, latent_length), dtype=np.float32)
    latent = (
        np.random.default_rng(seed)
        .standard_normal((1, 144, latent_length))
        .astype(np.float32)
    )
    # Фильтруем входы sampler по фактически объявленным (distilled без guidance)
    sampler_inputs = {
        "initial_latent": latent,
        "text_emb": text_emb,
        "style_ttl": style_ttl,
        "latent_mask": latent_mask,
        "text_mask": text_mask,
        "guidance": np.asarray([guidance], dtype=np.float32),
    }
    required = {i.name for i in loaded.sampler.get_inputs()}
    sampler_inputs = {k: v for k, v in sampler_inputs.items() if k in required}
    latent = loaded.sampler.run(None, sampler_inputs)[0]
    maximum_samples = min(
        latent_length * SAMPLES_PER_COMPRESSED_FRAME,
        round(padded_seconds * SAMPLE_RATE),
    )
    return loaded.vocoder, latent, maximum_samples


def generate_speech_stream(
    loaded: LoadedTTS,
    text: str,
    voice: str,
    *,
    duration_scale: float = 1.0,
    guidance: float = 3.0,
    seed: int = SEED,
    chunk_frames: int = DEFAULT_STREAM_CHUNK_FRAMES,
) -> Iterator[np.ndarray]:
    """Generate the latent, then yield vocoder audio as it becomes available."""
    vocoder, latent, maximum_samples = _generate_latent(
        loaded,
        text,
        voice,
        duration_scale,
        guidance=guidance,
        seed=seed,
    )
    yield from iter_vocoder_audio(
        vocoder,
        latent,
        chunk_frames=chunk_frames,
        maximum_samples=maximum_samples,
    )


def generate_speech(
    loaded: LoadedTTS,
    text: str,
    voice: str,
    *,
    duration_scale: float = 1.0,
    guidance: float = 3.0,
    seed: int = SEED,
) -> np.ndarray:
    """Generate and fully decode one utterance, trimmed with micro-fade edges."""
    vocoder, latent, maximum_samples = _generate_latent(
        loaded,
        text,
        voice,
        duration_scale,
        guidance=guidance,
        seed=seed,
    )
    waveform = vocoder.run(None, {"latent": latent})[0]
    if waveform.ndim != 2 or waveform.shape[0] != 1:
        raise ValueError("vocoder returned an unexpected waveform shape")
    return _apply_edge_fade(waveform[0, :maximum_samples])


def synthesize_stream(
    release: Path,
    text: str,
    voice: str,
    model: str,
    duration_scale: float,
    provider: str,
    *,
    guidance: float = 3.0,
    seed: int = SEED,
    chunk_frames: int = DEFAULT_STREAM_CHUNK_FRAMES,
    threads: int | None = None,
) -> Iterator[np.ndarray]:
    """Compatibility wrapper around :func:`load_model` and streaming generation."""
    loaded = load_model(release, model=model, provider=provider, threads=threads)
    yield from generate_speech_stream(
        loaded,
        text,
        voice,
        duration_scale=duration_scale,
        guidance=guidance,
        seed=seed,
        chunk_frames=chunk_frames,
    )


def synthesize(
    release: Path,
    text: str,
    voice: str,
    model: str,
    duration_scale: float,
    provider: str,
    *,
    guidance: float = 3.0,
    seed: int = SEED,
    threads: int | None = None,
) -> np.ndarray:
    """Compatibility wrapper around :func:`load_model` and full generation."""
    loaded = load_model(release, model=model, provider=provider, threads=threads)
    return generate_speech(
        loaded,
        text,
        voice,
        duration_scale=duration_scale,
        guidance=guidance,
        seed=seed,
    )
