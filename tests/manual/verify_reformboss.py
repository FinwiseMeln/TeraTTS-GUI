# -*- coding: utf-8 -*-
"""Проверка бэкенда Reformboss (ElevenLabs).

Запуск:
    venv\\Scripts\\python.exe tests\\manual\\verify_reformboss.py

Проверяет:
  1. Переключение бэкенда в GUI на Reformboss (ElevenLabs);
  2. Голоса, потолок чанка, видимость полей;
  3. Полный локальный цикл через mock-синтез (нарезка -> воркер -> MP3 -> сборка с тишиной).
"""
import os
import sys
import tempfile
from unittest.mock import patch

APP_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "app")
sys.path.insert(0, os.path.abspath(APP_DIR))
os.chdir(os.path.abspath(APP_DIR))

import teratts_gui as g
import reformboss_tts as rb

problems = []


def check(condition, message):
    if not condition:
        problems.append(message)


app = g.TTSApp()
app.withdraw()
app.update()

# 1. Переключение бэкенда
app.backend_var.set("reformboss")
app.on_backend_change()
app.update()

check(list(app.cloud_voice_combo.cget("values")) == list(rb.REFORMBOSS_VOICES_RU),
      "Список голосов не переключился на Reformboss")
check(app.custom_voice_entry.winfo_ismapped(), "Строка своего голоса/ID должна быть показана")
check(not app.ref_audio_entry.winfo_ismapped(), "Строка образца аудио должна быть скрыта")
check(app._key_env_name() == "REFORMBOSS_API_KEY", "Имя переменной ключа должно быть REFORMBOSS_API_KEY")

# 2. Полный путь синтеза книги (с mock-ответом audio/mp3)
work = tempfile.mkdtemp(prefix="reformboss_verify_")
for sub in ("src", "out", "temp"):
    os.makedirs(os.path.join(work, sub), exist_ok=True)
txt = os.path.join(work, "src", "глава.txt")
with open(txt, "w", encoding="utf-8") as f:
    f.write("Первый абзац книги для проверки озвучивания модели ElevenLabs.\n\n"
            "Второй абзац книги с диалогом: — Это работает великолепно!\n")

app.openrouter_voice_var.set(rb.REFORMBOSS_VOICES_RU[0])
app.processing_mode.set("single")
app.source_path.set(txt)
app.output_dir_path.set(os.path.join(work, "out"))
app.temp_dir_path.set(os.path.join(work, "temp"))
app.max_workers_var.set(2)
app.use_wav_var.set(False)

# Создаём валидный минимальный MP3 через ffmpeg для полной проверки сборки
tmp_audio = os.path.join(work, "test_chunk.mp3")
import subprocess
subprocess.run(
    ["ffmpeg", "-y", "-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono", "-t", "0.5", "-c:a", "libmp3lame", "-b:a", "128k", tmp_audio],
    check=True, capture_output=True
)
real_mp3 = open(tmp_audio, "rb").read()

with patch("cloud_worker._reformboss_synth", return_value=real_mp3), \
     patch("reformboss_tts.synthesize_chunk", return_value=real_mp3):
    app._process_single_file_cloud(
        input_file_path=txt,
        max_workers=2,
        use_wav=False,
        mp3_preset="-V2",
        temp_root_dir=os.path.join(work, "temp"),
        max_chars=2500,
        api_key="sk-mock-key",
        model="eleven-tts",
        voice="1",
        provider="reformboss",
        output_dir=os.path.join(work, "out"),
    )

while not app.log_queue.empty():
    msg, stream = app.log_queue.get()
    print(f"[{stream}] {msg.strip()}")

for root, _dirs, files in os.walk(work):
    for f in files:
        if f.endswith(".txt") and "error_logs" in root:
            print(f"=== {f} ===")
            print(open(os.path.join(root, f), encoding="utf-8").read())

final_files = [f for f in os.listdir(os.path.join(work, "out")) if f.endswith(".mp3")]
check(len(final_files) == 1, f"Ожидался 1 итоговый MP3-файл, найдено: {final_files}")

app.destroy()
import shutil
shutil.rmtree(work, ignore_errors=True)

if problems:
    print("❌ Обнаружены проблемы:")
    for p in problems:
        print(f"  - {p}")
    sys.exit(1)
else:
    print("✅ Все проверки интеграции Reformboss (ElevenLabs) успешно пройдены!")
