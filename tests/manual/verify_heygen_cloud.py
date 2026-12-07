# -*- coding: utf-8 -*-
"""Проверка облачного бэкенда HeyGen (живые запросы к OpenRouter).

Запуск:
    venv\\Scripts\\python.exe tests\\manual\\verify_heygen_cloud.py            # штатный голос
    venv\\Scripts\\python.exe tests\\manual\\verify_heygen_cloud.py образец.mp3  # клонирование

Что проверяется:
  1. переключение модели в GUI (голоса, потолок чанка, видимость полей);
  2. полный путь run_synthesis_worker: нарезка → воркеры → WAV-чанки → сборка;
  3. формат на проводе (pcm → wav), имя кэша, разбор подписи голоса в слаг.

Требует OPENROUTER_API_KEY (env / .env) и тратит запросы бесплатной модели.
"""
import hashlib
import os
import sys
import tempfile

APP_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "app")
sys.path.insert(0, os.path.abspath(APP_DIR))
os.chdir(os.path.abspath(APP_DIR))

import teratts_gui as g  # noqa: E402

HEY = "heygen/heygen-voice-1-turbo:free"
ref_path = sys.argv[1] if len(sys.argv) > 1 else ""
problems = []


def check(condition, message):
    if not condition:
        problems.append(message)


app = g.TTSApp()
app.withdraw()
app.update()

# ---------------- 1. Переключение модели ----------------
app.backend_var.set("openrouter")
app.on_backend_change()
app.openrouter_model_var.set(HEY)
app.on_cloud_model_change(HEY)
app.update()
check(list(app.cloud_voice_combo.cget("values")) == list(g.HEYGEN_VOICES_RU),
      "список голосов не переключился на HeyGen")
check(float(app.cloud_chars_slider.cget("to")) == g.HEYGEN_CHUNK_SLIDER_MAX,
      "потолок чанка не поднят до 5000")
check(str(app.ref_audio_entry.cget("state")) == "normal",
      "поле образца голоса недоступно")
check(app.ref_audio_entry.winfo_ismapped(), "строка образца не показана")
check(not app.custom_voice_entry.winfo_ismapped(), "строка Fish ID должна быть скрыта")

# ---------------- 2. Полный путь ----------------
work = tempfile.mkdtemp(prefix="heygen_verify_")
for sub in ("src", "out", "temp"):
    os.makedirs(os.path.join(work, sub), exist_ok=True)
txt = os.path.join(work, "src", "глава.txt")
with open(txt, "w", encoding="utf-8") as f:
    f.write("Первое предложение главы для проверки полного пути.\n\n"
            "Второй абзац, чтобы чанков было больше одного.\n")

app.openrouter_voice_var.set(g.HEYGEN_VOICES_RU[0])   # «Надин (nadine, ж)»
app.ref_audio_var.set(ref_path)
app.processing_mode.set("single")
app.source_path.set(txt)
app.output_dir_path.set(os.path.join(work, "out"))
app.temp_dir_path.set(os.path.join(work, "temp"))
app.max_workers_var.set(2)
app.use_wav_var.set(False)
app.update()

settings = app._collect_settings()
print(f"модель: {settings.openrouter_model}")
print(f"голос:  {settings.openrouter_voice}")
print(f"образец: {settings.ref_audio or '— (штатный голос)'}")
print()

app.run_synthesis_worker(settings)

logs = []
while not app.log_queue.empty():
    msg, tag = app.log_queue.get_nowait()
    logs.append(msg.rstrip())
    if tag == "stderr" and msg.strip():
        problems.append(f"stderr: {msg.strip()}")
for line in logs:
    if line.strip():
        print(" ", line[:140])

final = os.path.join(work, "out", "глава.mp3")
check(os.path.isfile(final), f"нет итогового файла {final}")
if os.path.isfile(final):
    print(f"\nитог: {os.path.getsize(final)/1024:.0f} КБ")

joined = "\n".join(logs)
if ref_path:
    check("клонирование" in joined, "в логе нет упоминания клонирования")
else:
    check("-> nadine" in joined, "подпись голоса не разобралась в слаг nadine")

# ---------------- 3. Кэш: формат и ключ ----------------
cache_root = os.path.join(work, "out", ".cloud_cache")
cache_dirs = os.listdir(cache_root) if os.path.isdir(cache_root) else []
print("кэш:", cache_dirs)
check(any(d.endswith("_wav") or "_wav_" in d for d in cache_dirs),
      f"чанки не в WAV (формат на проводе не переключился): {cache_dirs}")
if ref_path:
    tag = hashlib.sha1(open(ref_path, "rb").read()).hexdigest()[:8]
    check(any(d.endswith(tag) for d in cache_dirs),
          f"в ключе кэша нет хеша образца {tag}")
else:
    check(any("nadine" in d for d in cache_dirs),
          f"в ключе кэша нет слага голоса: {cache_dirs}")

app.destroy()
print()
if problems:
    print("❌ " + "\n❌ ".join(problems))
    sys.exit(1)
print("✅ HeyGen через OpenRouter работает: модель, голос, формат, кэш")