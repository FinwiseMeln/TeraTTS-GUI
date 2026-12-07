"""CloudWorker — воркер для облачного синтеза (OpenRouter, Fish Audio API или Reformboss)."""
from __future__ import annotations

import os
import queue
import re
import threading
from pathlib import Path

try:
    from openrouter_tts import synthesize_chunk as _or_synth
except ImportError:
    _or_synth = None  # type: ignore
try:
    from fish_tts import synthesize_chunk as _fish_synth
except ImportError:
    _fish_synth = None  # type: ignore
try:
    from reformboss_tts import synthesize_chunk as _reformboss_synth
except ImportError:
    _reformboss_synth = None  # type: ignore

try:
    from secrets_utils import sanitize_secrets as _sanitize_secrets
except ImportError:  # pragma: no cover
    _SECRET_RE = re.compile(
        r"(?i)bearer\s+[A-Za-z0-9._~+\-/]+=*"
        r"|sk-or-v1-[0-9a-fA-F]+"
        r"|sk-fish-[A-Za-z0-9_\-]+"
        r"|sk-[A-Za-z0-9_\-]{16,}"
    )

    def _sanitize_secrets(text: str) -> str:
        if not text:
            return text
        return _SECRET_RE.sub("***", text)


class CloudWorker(threading.Thread):
    """Пул воркеров для облачного синтеза. Пишет mp3/wav напрямую."""

    def __init__(
        self,
        api_key: str,
        model: str,
        voice: str,
        response_format: str,
        task_queue: queue.Queue,
        progress_queue: queue.Queue,
        log_queue: queue.Queue,
        error_log_dir: str,
        stop_event: threading.Event | None = None,
        provider: str = "openrouter",
        ref_audio: bytes | None = None,
        ref_transcript: str | None = None,
        mp3_bitrate: int = 192,
    ):
        super().__init__(daemon=True)
        self.api_key = api_key
        self.model = model
        self.voice = voice
        self.response_format = response_format
        self.task_queue = task_queue
        self.progress_queue = progress_queue
        self.log_queue = log_queue
        self.error_log_dir = error_log_dir
        self.stop_event = stop_event
        self.provider = provider
        self.ref_audio = ref_audio
        self.ref_transcript = ref_transcript
        self.mp3_bitrate = mp3_bitrate

    def run(self):
        while True:
            task = self.task_queue.get()
            if task is None:
                self.task_queue.task_done()
                break
            try:
                self._process_task(task)
            finally:
                self.task_queue.task_done()

    def _process_task(self, task):
        if len(task) == 7:
            chunk_index, total_chunks, chunk, is_last_in_paragraph, txt_path, out_path, report_progress = task
        else:
            chunk_index, total_chunks, chunk, is_last_in_paragraph, txt_path, out_path = task
            report_progress = True

        if self.stop_event is not None and self.stop_event.is_set():
            self.log_queue.put((f"  ⏹ [Cloud] Чанк {chunk_index} пропущен (остановка).\n", "stderr"))
            return

        try:
            os.makedirs(os.path.dirname(txt_path), exist_ok=True)
            with open(txt_path, "w", encoding="utf-8") as f:
                f.write(chunk)
        except Exception as e:
            self.log_queue.put((f"❌ Ошибка записи {txt_path}: {e}\n", "stderr"))

        preview = chunk[:60].replace("\n", " ").replace("\r", " ")
        self.log_queue.put((f"  ---> [Cloud] {chunk_index}/{total_chunks}: \"{preview}...\"\n", "stdout"))

        try:
            synth_kwargs: dict = {"stop_event": self.stop_event}
            if self.provider == "fish":
                if _fish_synth is None:
                    raise RuntimeError("fish_tts не загружен (нет httpx?)")
                synth_fn = _fish_synth
                synth_kwargs["mp3_bitrate"] = self.mp3_bitrate
            elif self.provider == "reformboss":
                if _reformboss_synth is None:
                    raise RuntimeError("reformboss_tts не загружен (нет httpx?)")
                synth_fn = _reformboss_synth
            else:
                if _or_synth is None:
                    raise RuntimeError("openrouter_tts не загружен (нет httpx?)")
                synth_fn = _or_synth
                if self.ref_audio:
                    synth_kwargs["ref_audio"] = self.ref_audio
                    if self.ref_transcript:
                        synth_kwargs["ref_transcript"] = self.ref_transcript

            audio_bytes = synth_fn(
                text=chunk,
                api_key=self.api_key,
                model=self.model,
                voice=self.voice,
                response_format=self.response_format,
                **synth_kwargs,
            )
            Path(out_path).write_bytes(audio_bytes)
            if is_last_in_paragraph:
                marker = Path(str(out_path) + ".last")
                try:
                    marker.touch()
                except OSError as marker_error:
                    self.log_queue.put((f"  ⚠ [Cloud] Не создан маркер абзаца {marker}: {marker_error}\n", "stderr"))
        except Exception as e:
            if self.stop_event is not None and self.stop_event.is_set():
                self.log_queue.put((f"  ⏹ [Cloud] Чанк {chunk_index} прерван пользователем.\n", "stderr"))
                return
            err_text = _sanitize_secrets(str(e))
            self.log_queue.put((f"  ❌ ОШИБКА [Cloud] чанк {chunk_index}: {err_text}\n", "stderr"))
            try:
                os.makedirs(self.error_log_dir, exist_ok=True)
                log_file = os.path.join(self.error_log_dir, f"chunk_{chunk_index}.txt")
                with open(log_file, "w", encoding="utf-8") as f:
                    f.write("--- ОШИБКА СИНТЕЗА (Cloud) ---\n\n")
                    f.write(f"Чанк {chunk_index}/{total_chunks}:\n{chunk}\n\n")
                    f.write(f"Полная ошибка:\n{err_text}\n")
                    f.flush()
                    try:
                        os.fsync(f.fileno())
                    except OSError:
                        pass
                self.log_queue.put((f"  ---> Проблемный чанк сохранён: {log_file}\n", "stdout"))
            except Exception as log_e:
                self.log_queue.put((f"  ❌ Не удалось сохранить лог: {log_e}\n", "stderr"))

        if report_progress and total_chunks > 0:
            self.progress_queue.put(("progress_item", 1 / total_chunks))
