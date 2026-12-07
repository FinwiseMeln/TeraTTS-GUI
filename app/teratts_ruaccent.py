"""Local ONNX Russian stress annotator adapted from RUAccent.

This is a deliberately small, self-contained adaptation of RUAccent's MIT
licensed runtime. Model weights and dictionaries are stored below
``release/ruaccent`` so using TeraTTS never downloads a second model repo.
"""

from __future__ import annotations

import gzip
import json
import os
import re
import threading
from functools import lru_cache
from pathlib import Path

import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer

_RUS_VOWELS = "аеёиоуыэюяАЕЁИОУЫЭЮЯ"
_UNSTRESSED_PARTICLES = {"то", "либо", "нибудь", "ка", "таки", "де", "с"}


def _fix_capital(source: str, target: str) -> str:
    if len(source) != len(target):
        return target
    return "".join(b.upper() if a.isupper() else b.lower() for a, b in zip(source, target, strict=True))


def _apply_case_with_stress(source: str, accented: str) -> str:
    """Переносит регистр букв из ``source`` на ``accented`` с учётом маркеров ``+``."""
    plain = accented.replace("+", "")
    if len(plain) != len(source):
        return accented
    cased_chars = [b.upper() if a.isupper() else b.lower() for a, b in zip(source, plain, strict=True)]
    out: list[str] = []
    letter_idx = 0
    for ch in accented:
        if ch == "+":
            out.append("+")
        else:
            out.append(cased_chars[letter_idx])
            letter_idx += 1
    return "".join(out)


def _normalize_manual_stress_in_text(text: str) -> str:
    """Приводит U+0301 и пост-гласный `+` к `+` перед ударной гласной, убирая висячие `+`."""
    if "\u0301" in text:
        text = re.sub(rf"([{_RUS_VOWELS}])\u0301", r"+\1", text)
    if "+" in text:
        # Ошибочный за+мок / замо+к -> з+амок / зам+ок
        text = re.sub(rf"([{_RUS_VOWELS}])\+(?![{_RUS_VOWELS}])", r"+\1", text)
        # Удаляем любые висячие плюсы не перед русской гласной
        text = re.sub(rf"\+(?![{_RUS_VOWELS}])", "", text)
    return text


def _softmax(values: np.ndarray, axis: int = -1) -> np.ndarray:
    values = values - np.max(values, axis=axis, keepdims=True)
    exponent = np.exp(values)
    return exponent / exponent.sum(axis=axis, keepdims=True)


def _session(path: Path, device: str) -> ort.InferenceSession:
    is_cuda = device.upper() == "CUDA"
    providers = (
        ["CUDAExecutionProvider", "CPUExecutionProvider"]
        if is_cuda
        else ["CPUExecutionProvider"]
    )
    options = ort.SessionOptions()
    if not is_cuda:
        options.intra_op_num_threads = max(1, (os.cpu_count() or 1) // 2)
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return ort.InferenceSession(str(path / "model.onnx"), sess_options=options, providers=providers)


def _session_inputs(session: ort.InferenceSession, values: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Pass only inputs that a particular exported graph declares."""
    required = {input_.name for input_ in session.get_inputs()}
    return {name: value for name, value in values.items() if name in required}


_DICTIONARY_CACHE: dict[str, dict[str, dict]] = {}
_DICTIONARY_LOCK = threading.Lock()


def _load_dictionaries(root: Path) -> dict[str, dict]:
    """Load and cache the gzip dictionaries once per process (zero-copy sharing)."""
    root_key = str(root.resolve())
    with _DICTIONARY_LOCK:
        if root_key not in _DICTIONARY_CACHE:
            dictionary = root / "dictionary"
            with gzip.open(dictionary / "accents.json.gz", "rt", encoding="utf-8") as f:
                accents = json.load(f)
            with gzip.open(dictionary / "omographs.json.gz", "rt", encoding="utf-8") as f:
                omographs = json.load(f)
            with gzip.open(dictionary / "yo_words.json.gz", "rt", encoding="utf-8") as f:
                yo_words = json.load(f)
            with gzip.open(dictionary / "yo_homographs.json.gz", "rt", encoding="utf-8") as f:
                yo_homographs = json.load(f)
            omographs["коса"] = ["к+оса", "кос+а"]
            accents.update({"о": "+о", "О": "+О"})
            _DICTIONARY_CACHE[root_key] = {
                "accents": accents,
                "omographs": omographs,
                "yo_words": yo_words,
                "yo_homographs": yo_homographs,
            }
        # Словари после загрузки используются только на чтение — deepcopy не нужен
        return _DICTIONARY_CACHE[root_key]


class _CharAccentModel:
    max_word_chars = 64

    def __init__(self, path: Path, device: str) -> None:
        self.session = _session(path, device)
        self.id2label = json.loads((path / "config.json").read_text(encoding="utf-8"))["id2label"]
        self.vocab = {
            token.rstrip("\n"): index
            for index, token in enumerate((path / "vocab.txt").read_text(encoding="utf-8").splitlines())
        }
        self.pad = self.vocab["[pad]"]
        self.unknown = self.vocab["[unk]"]
        self.bos = self.vocab["[bos]"]
        self.eos = self.vocab["[eos]"]

    def put_accent(self, word: str) -> str:
        if len(word) > self.max_word_chars:
            return word
        ids = [self.bos] + [self.vocab.get(char, self.unknown) for char in word.lower()] + [self.eos]
        ids_array = np.asarray([ids], dtype=np.int64)
        inputs = _session_inputs(
            self.session,
            {
                "input_ids": ids_array,
                "attention_mask": np.ones_like(ids_array),
                "token_type_ids": np.zeros_like(ids_array),
            },
        )
        logits = self.session.run(None, inputs)[0]
        scores = _softmax(logits)[0]
        rendered = list(word)
        for position, (label, score) in enumerate(zip(np.argmax(scores, axis=-1), np.max(scores, axis=-1), strict=True)):
            character = position - 1
            if not 0 <= character < len(rendered):
                continue
            name = self.id2label[str(int(label))]
            if name not in {"NO", "STRESS_SECONDARY"} and float(score) >= 0.55:
                rendered[character] = "+" + rendered[character]
        return "".join(rendered)


class _TokenClassifier:
    max_tokens = 512

    def __init__(self, path: Path, device: str) -> None:
        self.session = _session(path, device)
        self.id2label = json.loads((path / "config.json").read_text(encoding="utf-8"))["id2label"]
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)

    def classify_words(self, text: str) -> list[dict[str, object]]:
        encoded = self.tokenizer(
            text,
            max_length=self.max_tokens,
            truncation=True,
            return_offsets_mapping=True,
            return_special_tokens_mask=True,
            return_tensors="np",
        )
        offsets = encoded.pop("offset_mapping")[0]
        special = encoded.pop("special_tokens_mask")[0]
        token_ids = encoded["input_ids"][0]
        inputs = _session_inputs(
            self.session, {name: value.astype(np.int64) for name, value in encoded.items()}
        )
        scores = _softmax(self.session.run(None, inputs)[0])[0]
        pieces: list[dict[str, object]] = []
        for index, token_scores in enumerate(scores):
            if special[index]:
                continue
            start, end = (int(value) for value in offsets[index])
            token = self.tokenizer.convert_ids_to_tokens(int(token_ids[index]))
            reference = text[start:end]
            prefix = getattr(self.tokenizer._tokenizer.model, "continuing_subword_prefix", None)
            subword = len(token) != len(reference) if prefix else (start > 0 and text[start - 1 : start] != " ")
            if int(token_ids[index]) == self.tokenizer.unk_token_id:
                token, subword = reference, False
            pieces.append(
                {
                    "token": token,
                    "scores": token_scores,
                    "start": start,
                    "end": end,
                    "subword": subword,
                }
            )

        groups: list[list[dict[str, object]]] = []
        for piece in pieces:
            if groups and bool(piece["subword"]):
                groups[-1].append(piece)
            else:
                groups.append([piece])
        output = []
        for group in groups:
            averaged = np.mean(np.stack([item["scores"] for item in group]), axis=0)
            label = int(np.argmax(averaged))
            output.append(
                {
                    "entity": self.id2label[str(label)],
                    "score": float(averaged[label]),
                    "word": self.tokenizer.convert_tokens_to_string([str(item["token"]) for item in group]),
                    "start": group[0]["start"],
                    "end": group[-1]["end"],
                }
            )
        return output


class _OmographModel:
    def __init__(self, path: Path, device: str) -> None:
        self.session = _session(path, device)
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)

    def choose(self, sentence: str, variants: list[str]) -> str:
        prepared = re.sub(r"\s+(?=(?:[,.?!:;…]))", "", sentence)
        encoded = self.tokenizer(
            [prepared] * len(variants), variants, max_length=512, truncation=True, padding=True, return_tensors="np"
        )
        inputs = _session_inputs(
            self.session, {name: value.astype(np.int64) for name, value in encoded.items()}
        )
        probabilities = _softmax(self.session.run(None, inputs)[0], axis=-1)
        return variants[int(np.argmax(probabilities[:, 1]))]


def _entity_for_span(items: list[dict[str, object]], start: int, end: int) -> str | None:
    """Находит метку классификатора строго по символьным координатам слова (без сдвига индексов)."""
    best_entity: str | None = None
    best_overlap = 0
    for item in items:
        s = int(item["start"])  # type: ignore[arg-type]
        e = int(item["end"])  # type: ignore[arg-type]
        if s >= end:
            break
        if e <= start:
            continue
        if s == start and e == end:
            return str(item["entity"])
        overlap = min(end, e) - max(start, s)
        if overlap > best_overlap:
            best_overlap = overlap
            best_entity = str(item["entity"])
    return best_entity


class RUAccent:
    """Local, ONNX-only RUAccent-compatible ``process_all`` implementation."""

    # Сохраняем + для поддержки ручных/пользовательских ударений внутри текста
    _normalize = re.compile(r"[^a-zA-Z0-9\sа-яА-ЯёЁ+—–.,!?:;'\"(){}\[\]«»„“”\-…\u0301]")
    _cyr_word = re.compile(r"(?:\+?[а-яА-ЯёЁ])+(?:-(?:\+?[а-яА-ЯёЁ])+)*")
    _sentence = re.compile(r"[^.!?…]+[.!?…]*[\"»“]*")
    max_sentence_chars = 800

    def __init__(
        self,
        root: Path,
        *,
        model_size: str = "turbo3.1",
        device: str = "CPU",
        mode: str = "full",
    ) -> None:
        root = root.resolve()
        if model_size != "turbo3.1":
            raise ValueError("the bundled RUAccent model is turbo3.1")
        if mode not in {"full", "dictionary"}:
            raise ValueError("RUAccent mode must be 'full' or 'dictionary'")
        self.mode = mode
        self._lock = threading.Lock()
        shared = _load_dictionaries(root)
        self.accents = shared["accents"]
        self.omographs = shared["omographs"]
        self.yo_words = shared["yo_words"]
        self.yo_homographs = shared["yo_homographs"]
        if mode == "full":
            self.accent_model = _CharAccentModel(root / "nn" / "nn_accent", device)
            self.omograph_model = _OmographModel(root / "nn" / "nn_omograph" / model_size, device)
            self.stress_usage = _TokenClassifier(root / "nn" / "nn_stress_usage_predictor", device)
            self.yo_classifier = _TokenClassifier(root / "nn" / "nn_yo_homograph_resolver", device)

    @staticmethod
    def _vowels(word: str) -> int:
        return sum(letter in _RUS_VOWELS for letter in word)

    def _dictionary_word(self, match: re.Match[str]) -> str:
        """Apply deterministic ``ё`` and accent dictionary entries, preserving manual ``+``."""
        word = match.group(0)
        if "+" in word:
            return word
        normalized = _fix_capital(word, self.yo_words.get(word.lower(), word))
        accented = self.accents.get(normalized.lower(), normalized.lower())
        if accented == normalized.lower():
            return normalized
        return _apply_case_with_stress(normalized, accented)

    def _process_dictionary(self, text: str) -> str:
        return self._cyr_word.sub(self._dictionary_word, text)

    def process_all(self, text: str) -> str:
        text = self._normalize.sub("", text)
        text = _normalize_manual_stress_in_text(text)
        if self.mode == "dictionary":
            return self._process_dictionary(text)
        output: list[str] = []
        cursor = 0
        for match in self._sentence.finditer(text):
            output.append(text[cursor : match.start()])
            cursor = match.end()
            for piece in self._split_long_sentence(match.group(0)):
                with self._lock:
                    output.append(self._process_sentence(piece))
        output.append(text[cursor:])
        return "".join(output)

    def _split_long_sentence(self, sentence: str) -> list[str]:
        if len(sentence) <= self.max_sentence_chars:
            return [sentence]
        pieces: list[str] = []
        remaining = sentence
        while len(remaining) > self.max_sentence_chars:
            cut = remaining.rfind(" ", 0, self.max_sentence_chars)
            if cut <= 0:
                cut = self.max_sentence_chars
            pieces.append(remaining[:cut])
            remaining = remaining[cut:]
        if remaining:
            pieces.append(remaining)
        return pieces

    def _accent_single_part(
        self,
        part: str,
        clean_sentence: str,
        c_start: int,
        c_end: int,
        usage_items: list[dict[str, object]],
        yo_items: list[dict[str, object]],
    ) -> str:
        """Обрабатывает одиночную кириллическую основу по её точным координатам в clean_sentence."""
        lowered = part.lower()
        converted = _fix_capital(part, self.yo_words.get(lowered, part))
        if yo_items and _entity_for_span(yo_items, c_start, c_end) == "YO":
            converted = _fix_capital(part, self.yo_homographs.get(lowered, converted))

        conv_lower = converted.lower()
        variants = self.omographs.get(conv_lower)
        if variants:
            ctx = f"{clean_sentence[:c_start]} <w>{converted}</w> {clean_sentence[c_end:]}"
            chosen = self.omograph_model.choose(ctx, variants)
            return _apply_case_with_stress(converted, chosen)

        usage = _entity_for_span(usage_items, c_start, c_end)
        if usage != "STRESS":
            return converted

        accented = self.accents.get(conv_lower, conv_lower)
        if accented != conv_lower:
            return _apply_case_with_stress(converted, accented)
        if self._vowels(conv_lower) > 1:
            return self.accent_model.put_accent(converted)
        return converted

    def _process_sentence(self, sentence: str) -> str:
        matches = list(self._cyr_word.finditer(sentence))
        if not matches:
            return sentence

        # Строим чистую копию предложения без '+' для нейросетевых токенизаторов
        # и таблицу перевода индекса символа sentence -> индекс в clean_sentence.
        clean_chars: list[str] = []
        raw_to_clean: list[int] = []
        clean_pos = 0
        for ch in sentence:
            raw_to_clean.append(clean_pos)
            if ch != "+":
                clean_chars.append(ch)
                clean_pos += 1
        raw_to_clean.append(clean_pos)
        clean_sentence = "".join(clean_chars)

        usage_items = self.stress_usage.classify_words(clean_sentence)
        yo_items = (
            self.yo_classifier.classify_words(clean_sentence.lower())
            if "е" in clean_sentence.lower()
            else []
        )

        out: list[str] = []
        last_raw_end = 0

        for m in matches:
            raw_start, raw_end = m.start(), m.end()
            out.append(sentence[last_raw_end:raw_start])
            last_raw_end = raw_end

            raw_word = m.group(0)
            # Если слово уже размечено вручную / словарём пользователя — сохраняем его как есть!
            if "+" in raw_word:
                out.append(raw_word)
                continue

            c_start = raw_to_clean[raw_start]
            c_end = raw_to_clean[raw_end]

            # Дефисное слово («по-моему», «когда-нибудь», «из-за», «по-русски»):
            # сначала проверяем целиком по словарям RUAccent!
            if "-" in raw_word:
                w_low = raw_word.lower()
                whole_yo = _fix_capital(raw_word, self.yo_words.get(w_low, raw_word))
                whole_low = whole_yo.lower()

                variants = self.omographs.get(whole_low)
                if variants:
                    ctx = f"{clean_sentence[:c_start]} <w>{whole_yo}</w> {clean_sentence[c_end:]}"
                    chosen = self.omograph_model.choose(ctx, variants)
                    out.append(_apply_case_with_stress(whole_yo, chosen))
                    continue

                if whole_low in self.accents:
                    # Проверяем, требует ли хотя бы одна часть дефисного слова ударения в данном контексте
                    any_stress = False
                    sub_offset = c_start
                    for sub in whole_yo.split("-"):
                        if _entity_for_span(usage_items, sub_offset, sub_offset + len(sub)) == "STRESS":
                            any_stress = True
                            break
                        sub_offset += len(sub) + 1
                    if any_stress:
                        out.append(_apply_case_with_stress(whole_yo, self.accents[whole_low]))
                    else:
                        out.append(whole_yo)
                    continue

                # Редкое составное дефисное слово вне словаря: обрабатываем части по отдельности,
                # не ставя ложное ударение на безударные постфиксы (-то, -либо, -нибудь, -ка, -таки).
                sub_parts = raw_word.split("-")
                rendered_parts: list[str] = []
                sub_offset = c_start
                for idx_p, sub in enumerate(sub_parts):
                    sub_end = sub_offset + len(sub)
                    if idx_p > 0 and sub.lower() in _UNSTRESSED_PARTICLES:
                        rendered_parts.append(sub)
                    else:
                        rendered_parts.append(
                            self._accent_single_part(sub, clean_sentence, sub_offset, sub_end, usage_items, yo_items)
                        )
                    sub_offset = sub_end + 1
                out.append("-".join(rendered_parts))
                continue

            out.append(self._accent_single_part(raw_word, clean_sentence, c_start, c_end, usage_items, yo_items))

        out.append(sentence[last_raw_end:])
        return "".join(out)


@lru_cache(maxsize=4)
def get_cached_ruaccent(
    workdir_str: str,
    model_size: str = "turbo3.1",
    device: str = "CPU",
    mode: str = "full",
) -> RUAccent:
    """Кэшированный экземпляр RUAccent (экономит ~5 с при повторных запусках синтеза)."""
    return RUAccent(Path(workdir_str), model_size=model_size, device=device, mode=mode)


def clear_ruaccent_cache() -> None:
    get_cached_ruaccent.cache_clear()
