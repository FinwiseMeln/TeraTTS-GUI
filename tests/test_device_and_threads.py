import os
import queue
import sys


APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app"))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

import teratts
import teratts_gui


def test_cpu_thread_count_defaults_to_half_logical_cores(monkeypatch):
    monkeypatch.setattr(os, "cpu_count", lambda: 12)
    assert teratts._cpu_thread_count(("CPUExecutionProvider",), None) == 6
    assert teratts._cpu_thread_count(("CUDAExecutionProvider",), None) is None


def test_resolve_local_provider_modes():
    resolve = teratts_gui.TTSApp._resolve_local_provider
    assert resolve("auto", cuda_available=True) == ("CUDAExecutionProvider", "CUDA")
    assert resolve("auto", cuda_available=False) == ("CPUExecutionProvider", "CPU")
    assert resolve("cuda", cuda_available=True) == ("CUDAExecutionProvider", "CUDA")
    assert resolve("cuda", cuda_available=False) == ("CPUExecutionProvider", "CPU")
    assert resolve("cpu", cuda_available=True) == ("CPUExecutionProvider", "CPU")
    assert resolve("cpu", cuda_available=False) == ("CPUExecutionProvider", "CPU")


def _make_dummy_settings(**overrides) -> teratts_gui.SynthSettings:
    defaults = dict(
        processing_mode="single",
        source_path="book.txt",
        output_dir="output",
        temp_dir="temp",
        backend="local",
        max_workers=2,
        mp3_preset="-V2",
        use_wav=False,
        openrouter_key="",
        openrouter_model="",
        fish_model="",
        reformboss_model="",
        openrouter_voice="",
        ref_audio="",
        cloud_chars=2500,
        custom_voice_id="",
        speaker="ru_m5",
        lang="Russian",
        speed=1.0,
        guidance=2.0,
        seed=1234,
        model_name="distilled",
        ru_stress=True,
        auto_lang=False,
        device="auto",
    )
    defaults.update(overrides)
    return teratts_gui.SynthSettings(**defaults)


def test_create_model_instance_uses_auto_threads_on_cpu(monkeypatch):
    captured = {}

    def fake_load_model(release, **kwargs):
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(teratts_gui, "teratts_load_model", fake_load_model)
    monkeypatch.setattr(teratts_gui, "teratts_is_cuda_available", lambda: False)

    app = teratts_gui.TTSApp.__new__(teratts_gui.TTSApp)
    app.log_queue = queue.Queue()

    result = app._create_model_instance(_make_dummy_settings(device="auto", max_workers=2))
    assert len(result) == 1
    assert captured["provider"] == "CPUExecutionProvider"
    assert captured["threads"] is None
    assert captured["ruaccent_device"] == "CPU"


def test_create_model_instance_uses_cuda_when_available(monkeypatch):
    captured = {}

    def fake_load_model(release, **kwargs):
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(teratts_gui, "teratts_load_model", fake_load_model)
    monkeypatch.setattr(teratts_gui, "teratts_is_cuda_available", lambda: True)

    app = teratts_gui.TTSApp.__new__(teratts_gui.TTSApp)
    app.log_queue = queue.Queue()

    result = app._create_model_instance(_make_dummy_settings(device="auto"))
    assert len(result) == 1
    assert captured["provider"] == "CUDAExecutionProvider"
    assert captured["ruaccent_device"] == "CUDA"


def test_create_model_instance_falls_back_to_cpu_on_cuda_error(monkeypatch):
    calls = []

    def fake_load_model(release, **kwargs):
        calls.append(kwargs)
        if kwargs["provider"] == "CUDAExecutionProvider":
            raise RuntimeError("CUDA init failed")
        return object()

    monkeypatch.setattr(teratts_gui, "teratts_load_model", fake_load_model)
    monkeypatch.setattr(teratts_gui, "teratts_is_cuda_available", lambda: True)

    app = teratts_gui.TTSApp.__new__(teratts_gui.TTSApp)
    app.log_queue = queue.Queue()

    result = app._create_model_instance(_make_dummy_settings(device="auto"))
    assert len(result) == 1
    assert [c["provider"] for c in calls] == ["CUDAExecutionProvider", "CPUExecutionProvider"]
    assert calls[1]["threads"] is None
    assert calls[1]["ruaccent_device"] == "CPU"
