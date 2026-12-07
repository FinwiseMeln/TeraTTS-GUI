# -*- coding: utf-8 -*-
"""Замер локального CPU-синтеза TeraTTS тем же путём, что и GUI.

Пишет результаты в bench_cpu_results.json рядом с этим файлом.
RTF = время синтеза / длительность аудио (меньше = быстрее реального времени).
"""
import json
import os
import platform
import sys
import time
from pathlib import Path

APP = Path(__file__).resolve().parent  # скрипт лежит в каталоге app/
sys.path.insert(0, str(APP))
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

import teratts as tt  # noqa: E402
import teratts_gui as g  # noqa: E402  (нужен для chunk_text и лимитов)

OUT = Path(__file__).resolve().parent / "bench_cpu_results.json"
RELEASE = Path(g.RELEASE_DIR)
VOICE = "ru_m5"
SAMPLES = {
    "short_phrase": "Привет, это проверка локального синтеза.",
    "one_paragraph": ("Иван вышел из дома в семь тридцать утра. «Опять опоздаю», — подумал он. "
                      "Жена крикнула из кухни: «Возьми зонт!» Он только отмахнулся и хлопнул дверью."),
    "chunk_576b": None,  # заполнится первым чанком из 1.txt
}


def load_source_chunks(limit_bytes: int) -> list[str]:
    src_path = APP.parent / "1.txt"
    if not src_path.is_file():
        return [SAMPLES["one_paragraph"]]
    src = src_path.read_text(encoding="utf-8")
    return [c["text"] if isinstance(c, dict) else c
            for c in g.chunk_text(src, limit_bytes, return_dict=False)]


def measure(synth, text: str, label: str) -> dict:
    tagged = f"<ru>{text}</ru>"
    t0 = time.perf_counter()
    wav = tt.generate_speech(synth, tagged, VOICE, duration_scale=1.0, guidance=3.0, seed=1234)
    elapsed = time.perf_counter() - t0
    dur = len(wav) / tt.SAMPLE_RATE
    return {
        "label": label,
        "chars": len(text),
        "bytes_utf8": len(text.encode("utf-8")),
        "audio_s": round(dur, 3),
        "synth_s": round(elapsed, 3),
        "rtf": round(elapsed / dur, 3) if dur else None,
    }


def main() -> None:
    result = {
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "machine": {"cpu": platform.processor() or "i7-8700K", "os": platform.platform(),
                    "logical_cores": os.cpu_count()},
        "model": "distilled",
        "voice": VOICE,
        "runs": [],
    }
    t0 = time.perf_counter()
    synth = tt.load_model(RELEASE, model="distilled", threads=None, russian_stress=True)
    result["load_model_s"] = round(time.perf_counter() - t0, 3)
    result["threads_used"] = tt._cpu_thread_count(("CPUExecutionProvider",), None)

    # прогрев: первый вызов ORT обычно медленнее
    measure(synth, SAMPLES["short_phrase"], "warmup")

    texts = dict(SAMPLES)
    chunks = load_source_chunks(g.compute_max_chunk_bytes(1.0))
    texts["chunk_576b"] = chunks[0]
    for label, text in texts.items():
        if text is None:
            continue
        result["runs"].append(measure(synth, text, label))
        print(label, result["runs"][-1], flush=True)

    # Полный отрывок 1.txt по чанкам GUI (лимит 576 байт, как при синтезе локально)
    total_audio = total_synth = 0.0
    t_all = time.perf_counter()
    for i, c in enumerate(chunks, 1):
        r = measure(synth, c, f"full_chunk_{i}")
        total_audio += r["audio_s"]
        total_synth += r["synth_s"]
    result["full_text"] = {
        "chunks": len(chunks),
        "audio_s": round(total_audio, 1),
        "synth_s": round(total_synth, 1),
        "wall_s": round(time.perf_counter() - t_all, 1),
        "rtf": round(total_synth / total_audio, 3) if total_audio else None,
    }
    print("full", result["full_text"], flush=True)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", OUT)


if __name__ == "__main__":
    main()
