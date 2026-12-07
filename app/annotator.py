"""ИИ-аннотатор: расстановка тегов эмоций и пауз для облачного TTS (Fish S2.1 Free).

Конвейер для каждого абзаца:
  1. текст уходит в текстовую LLM через OpenRouter с инструкцией только ДОБАВЛЯТЬ теги;
  2. проверка: после удаления всех тегов ответ должен совпасть с исходным абзацем
     (с нормализацией пробелов). Иначе абзац считается испорченным и помечается.
  3. принятые абзацы собираются в размеченный текст, испорченные остаются исходными.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import httpx

import openrouter_tts as o
from secrets_utils import sanitize_secrets

CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_MODEL = "nvidia/nemotron-3-super-120b-a12b:free"

# Теги, которые аннотатор имеет право добавлять.
SQUARE_TAG = re.compile(r"\[[^\[\]\n]{1,80}\]")
PAIRED_TAG = re.compile(r"</?(whisper|emphasis|soft|fast|slow|stress|forceful)>")

PROMPT_TEMPLATE = (
    "Ты готовишь текст для озвучки аудиокниги. Добавь теги эмоций и пауз в квадратных скобках "
    "(например [тихо], [раздражённо], [пауза]) и парные теги <whisper>...</whisper> или "
    "<emphasis>...</emphasis> только там, где это уместно по смыслу. Ставь теги редко: "
    "в повествовании по умолчанию нейтральный тон.\n"
    "Строго запрещено менять, добавлять или удалять слова, цифры, знаки препинания, кавычки и тире. "
    "Разрешено только вставлять теги. Верни только размеченный текст, без пояснений и без кавычек вокруг.\n\n"
    "Текст:\n{text}"
)


# Английские теги из документации Fish (docs.fish.audio, drama-3): на них модель
# опирается лучше всего. Список фиксированный, модель не может придумать свои.
PROMPT_TEMPLATE_EN = (
    "You prepare Russian audiobook text for speech synthesis. Insert direction tags where a delivery "
    "change is natural. Tags in square brackets are direction, not words.\n"
    "Event tags (use the word as is): [laughs], [chuckles], [sighs], [gasps], [pause], [clears throat], "
    "[hesitates].\n"
    "Span tags wrap the words they affect: <whisper>...</whisper>, <slow>...</slow>, <emphasis>...</emphasis>.\n"
    "Mood tags in square brackets describe the delivery, for example: [with bright eager excitement], "
    "[icy calm], [heavy, deflated sadness], [sarcastic and deadpan], [breathless and terrified], "
    "[furious, barely holding it together], [warm, gentle bedtime voice].\n"
    "Place a point tag right before the words it applies to. Use at most one tag per paragraph, and "
    "most paragraphs should get no tag at all.\n"
    "Strictly forbidden: changing, adding or removing any word, number, punctuation mark, quote or dash. "
    "Only insert the tags. Return only the annotated text, with no explanations and no surrounding quotes.\n\n"
    "Text:\n{text}"
)


def strip_tags(text: str) -> str:
    """Удаляет все теги, которые аннотатор мог добавить."""
    text = SQUARE_TAG.sub("", text)
    text = PAIRED_TAG.sub("", text)
    return text


def normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def is_faithful(original: str, annotated: str) -> bool:
    """Размеченный текст корректен, если после удаления тегов он совпадает с исходником."""
    return normalize_ws(strip_tags(annotated)) == normalize_ws(original)


@dataclass
class ParagraphResult:
    index: int
    original: str
    annotated: Optional[str]
    accepted: bool
    reason: str = ""


@dataclass
class AnnotationReport:
    model: str
    results: list[ParagraphResult] = field(default_factory=list)
    # M: сбои на уровне блоков. Без этого причина терялась: если блок не разобрался,
    # но поштучный повтор удался, в *.report.json не оставалось никакого следа.
    block_errors: list[str] = field(default_factory=list)

    @property
    def accepted_count(self) -> int:
        return sum(1 for r in self.results if r.accepted)

    def to_json(self) -> str:
        return json.dumps(
            {
                "model": self.model,
                "total": len(self.results),
                "accepted": self.accepted_count,
                "rejected": [
                    {"index": r.index, "reason": r.reason, "original": r.original[:200]}
                    for r in self.results if not r.accepted
                ],
                "block_errors": list(self.block_errors),
            },
            ensure_ascii=False,
            indent=2,
        )


def _ask(model: str, prompt: str, api_key: str, timeout: int = 240, retries: int = 3) -> str:
    """Один запрос к чату OpenRouter. Возвращает content; бросает при исчерпании попыток."""
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.2,
        "max_tokens": 6000,
        "reasoning": {"enabled": False},
    }
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    last_error: Optional[Exception] = None
    for attempt in range(retries):
        o._global_limiter.acquire()
        try:
            r = httpx.post(CHAT_URL, json=body, headers=headers, timeout=timeout)
            if r.status_code == 200:
                content = r.json()["choices"][0]["message"].get("content")
                if not content:
                    raise RuntimeError("пустой content от модели")
                return content.strip()
            if r.status_code in (429, 502, 503):
                # F-04: тело ошибки может эхом содержать Authorization — маскируем
                # ДО того, как текст уйдёт в отчёт на диск.
                last_error = RuntimeError(f"HTTP {r.status_code}: {sanitize_secrets(r.text[:200])}")
                time.sleep(10 * (attempt + 1))
                continue
            raise RuntimeError(f"HTTP {r.status_code}: {sanitize_secrets(r.text[:200])}")
        except httpx.TransportError as e:
            last_error = e
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"исчерпаны попытки: {sanitize_secrets(str(last_error))}")


def split_paragraphs(text: str) -> list[str]:
    return [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]


BLOCK_CHARS = 2500  # размер блока для одного запроса, как у облачного синтеза
BLOCK_SEP = "\n###\n"


def make_blocks(paragraphs: list[str], limit: int = BLOCK_CHARS) -> list[list[int]]:
    """Группирует индексы абзацев в блоки не длиннее limit символов (абзац целиком в один блок)."""
    blocks: list[list[int]] = []
    current: list[int] = []
    size = 0
    for i, p in enumerate(paragraphs):
        add = len(p) + (len(BLOCK_SEP) if current else 0)
        if current and size + add > limit:
            blocks.append(current)
            current, size = [], 0
            add = len(p)
        current.append(i)
        size += add
    if current:
        blocks.append(current)
    return blocks


def _parse_block(answer: str, expected: int) -> Optional[list[str]]:
    """Делит ответ модели по разделителю ###. None, если число частей не совпало."""
    parts = [p.strip() for p in re.split(r"^\s*###\s*$", answer, flags=re.MULTILINE)]
    if len(parts) != expected:
        return None
    return parts


def annotate_text(
    text: str,
    model: str = DEFAULT_MODEL,
    api_key: Optional[str] = None,
    min_chars: int = 1,
    progress=None,
    prompt_template: str = PROMPT_TEMPLATE,
) -> tuple[str, AnnotationReport]:
    """Размечает текст абзац за абзацем. Возвращает (итоговый текст, отчёт)."""
    key = o.get_api_key(api_key or "")
    if not key:
        raise ValueError("OPENROUTER_API_KEY не задан")
    report = AnnotationReport(model=model)
    paragraphs = split_paragraphs(text)
    final: list[str] = list(paragraphs)  # по умолчанию исходные абзацы
    results: dict[int, ParagraphResult] = {}
    blocks = make_blocks(paragraphs)
    done = 0

    def _record(i: int, para: str, annotated: Optional[str], reason: str) -> None:
        nonlocal done
        ok = annotated is not None and is_faithful(para, annotated)
        if ok:
            final[i] = annotated
        # F-04: reason попадает в *.report.json на диск — маскируем на всякий случай,
        # даже если текст ошибки пришёл из неожиданного места.
        res = ParagraphResult(index=i, original=para, annotated=annotated, accepted=ok,
                              reason="" if ok else sanitize_secrets(reason or "текст изменён моделью"))
        results[i] = res
        done += 1
        if progress:
            progress(done, len(paragraphs), res)

    for block in blocks:
        block_paras = [paragraphs[i] for i in block]
        if len(block) == 1:
            i = block[0]
            try:
                _record(i, paragraphs[i], _ask(model, prompt_template.format(text=paragraphs[i]), key), "")
            except Exception as e:
                _record(i, paragraphs[i], None, f"ошибка: {str(e)[:150]}")
            continue
        joined = BLOCK_SEP.join(block_paras)
        # M: инициализируем заранее — _parse_block может вернуть None и БЕЗ исключения
        block_error = f"блок {block}: ответ модели не разобран на {len(block)} частей"
        try:
            answer = _ask(model, prompt_template.format(text=joined), key)
            parts = _parse_block(answer, len(block))
            if parts is None:
                report.block_errors.append(sanitize_secrets(block_error))
        except Exception as e:
            parts = None
            # причина отказа блока идёт в отдельный список отчёта: поштучный повтор
            # может успеть и перезаписать reason у абзаца, но сбой блока не исчезнет
            block_error = f"блок {block}: {str(e)[:150]}"
            report.block_errors.append(sanitize_secrets(block_error))
        if parts is None:
            # блок не разобрался — повторяем каждый абзац отдельно
            for i in block:
                try:
                    _record(i, paragraphs[i], _ask(model, prompt_template.format(text=paragraphs[i]), key), "")
                except Exception as e:
                    _record(i, paragraphs[i], None, f"ошибка: {str(e)[:150]} | {block_error}")
            continue
        # H-fix: zip по блоку и разобранным частям — длины проверены в _parse_block
        for i, part in zip(block, parts, strict=True):
            _record(i, paragraphs[i], part, "")
    report.results = [results[i] for i in sorted(results)]
    return "\n\n".join(final), report


if __name__ == "__main__":
    import sys

    src = Path(sys.argv[1])
    dst = Path(sys.argv[2])
    text = src.read_text(encoding="utf-8")

    def show(done, total, r):
        status = "OK " if r.accepted else "NO "
        print(f"{status}{done}/{total} {r.reason}", flush=True)

    use_en = "--en" in sys.argv
    template = PROMPT_TEMPLATE_EN if use_en else PROMPT_TEMPLATE
    annotated, report = annotate_text(text, progress=show, prompt_template=template)
    dst.write_text(annotated, encoding="utf-8")
    dst.with_suffix(".report.json").write_text(report.to_json(), encoding="utf-8")
    print(f"принято {report.accepted_count}/{len(report.results)}")
