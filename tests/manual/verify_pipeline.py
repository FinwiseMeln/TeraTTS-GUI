"""Сквозная проверка пайплайна GUI после рефакторинга (H1): файл -> чанки -> воркер -> mp3."""
import sys
import time
from pathlib import Path

APP = Path(__file__).resolve().parents[2] / "app"
sys.path.insert(0, str(APP))

import teratts_gui as g

TMP = Path(__file__).resolve().parents[2] / "tmp"
src = TMP / "e2e_input.txt"
outdir = TMP / "e2e_out"
outdir.mkdir(parents=True, exist_ok=True)
src.write_text(
    "Это первая строка для проверки локального синтеза.\n\n"
    "А это вторая строка, тоже со знаками препинания: «Кавычки», тире — и цифры 15,5 процента.\n",
    encoding="utf-8",
)

app = g.TTSApp()
app.update_idletasks()

app.source_path.set(str(src))
app.output_dir_path.set(str(outdir))
app.temp_dir_path.set(str(TMP / "e2e_temp"))
app.backend_var.set("local")
app.selected_speaker_name.set("ru_f1")
app.processing_mode.set("single")
app.use_wav_var.set(False)
app.max_workers_var.set(2)

settings = app._collect_settings()
print(f"[snapshot] backend={settings.backend} workers={settings.max_workers} "
      f"speaker={settings.speaker} seed={settings.seed}")

t0 = time.time()
app.run_synthesis_worker(settings)
print(f"[pipeline] отработал за {time.time() - t0:.1f} с")

# Проверяем результат
produced = sorted(outdir.glob("*.mp3"))
print(f"[result] файлов в выходной папке: {[p.name for p in produced]}")
ok = True
if not produced:
    print("FAIL: mp3 не создан")
    ok = False
else:
    f = produced[0]
    size = f.stat().st_size
    head = f.read_bytes()[:3]
    print(f"[result] {f.name}: {size} байт, сигнатура={head!r}")
    if size < 1000:
        print("FAIL: файл подозрительно маленький")
        ok = False
    if head not in (b"ID3", b"\xff") and not (len(head) > 1 and head[0] == 0xFF):
        print("FAIL: не mp3-сигнатура")
        ok = False

# Сборка логов: убеждаемся, что в логе нет тревожных сообщений
logs = []
while not app.log_queue.empty():
    logs.append(app.log_queue.get_nowait()[0])
text = "".join(logs)
for bad in ("КРИТИЧЕСКАЯ ОШИБКА", "Traceback", "ОШИБКА [Cloud]"):
    if bad in text:
        print(f"FAIL: в логе есть {bad!r}")
        ok = False
print("[logs] строк в логе:", len(logs))
for line in logs:
    if "Запуск обработки" in line or "готов" in line or "Готово" in line:
        print("   ", line.strip())

app.destroy()
print("\nИТОГ:", "пайплайн GUI работает" if ok else "ЕСТЬ ОШИБКИ")
sys.exit(0 if ok else 1)
