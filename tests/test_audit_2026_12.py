"""Регрессионные тесты по итогам аудита и перехода на структуру app/ (2026-12-06)."""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import queue
import threading
from unittest.mock import MagicMock, patch

import pytest

import fish_tts
import secrets_utils as su
import teratts_gui as g

ROOT = Path(__file__).resolve().parent.parent


def test_variant_a_layout_single_help_and_requirements():
    assert not (ROOT / "TeraTTS-GUI").exists(), "Вложенная папка TeraTTS-GUI должна быть удалена"
    assert (ROOT / "app" / "teratts_gui.py").is_file()
    assert (ROOT / "HELP.html").is_file()
    assert not (ROOT / "app" / "HELP.html").exists()
    assert not (ROOT / "app" / "help").exists()
    assert (ROOT / "requirements.txt").is_file()
    assert not (ROOT / "app" / "requirements.txt").exists()
    assert Path(g.ROOT_DIRECTORY).resolve() == ROOT.resolve()
    assert Path(g.SETTINGS_FILE).resolve() == (ROOT / "settings_teratts.json").resolve()
    assert su.default_env_path().resolve() == (ROOT / ".env").resolve()
    assert fish_tts.FISH_CLONES_CACHE_PATH.resolve() == (ROOT / "fish_clones_cache.json").resolve()


def test_find_release_dir_points_to_root_when_models_present():
    if (ROOT / "models" / "text_encoder.onnx").is_file() and (ROOT / "unicode_indexer.json").is_file():
        assert Path(g.find_release_dir()).resolve() == ROOT.resolve()


def test_update_models_split_targets():
    spec = importlib.util.spec_from_file_location("update_models", ROOT / "update_models.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert "unicode_indexer.json" in mod.UPDATE_DATA_FILES
    assert "config.json" in mod.UPDATE_DATA_FILES
    assert "modeling_teratts.py" in mod.UPDATE_CODE_FILES
    assert "configuration_teratts.py" in mod.UPDATE_CODE_FILES
    src = (ROOT / "update_models.py").read_text(encoding="utf-8")
    assert "TeraTTS-GUI" not in src


def test_sanitize_secrets_extended_patterns_and_extra():
    raw = "x-api-key: deadbeef0123456789abcd; xi-api-key=cafebabe9876543210ff; ghp_AbCdEfGhIjKlMnOpQrStUvWxYz123456"
    masked = su.sanitize_secrets(raw)
    assert "deadbeef0123456789abcd" not in masked
    assert "cafebabe9876543210ff" not in masked
    assert "ghp_AbCdEfGhIjKlMnOpQrStUvWxYz123456" not in masked
    # Обычные слова со словом token не затираются
    assert su.sanitize_secrets("invalid token format") == "invalid token format"
    # Сырой hex-ключ без префикса маскируется через extra_secrets
    bare = "0123456789abcdef0123456789abcdef"
    assert bare not in su.sanitize_secrets(f"echo: {bare}", extra_secrets=(bare,))


def test_get_secret_and_secret_source_validator_fallback_consistent(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text("MY_TEST_KEY=fallback-nonmatching-value\n", encoding="utf-8")
    monkeypatch.delenv("MY_TEST_KEY", raising=False)
    monkeypatch.setattr(su, "_user_env_value", lambda _name: "")
    val = su.get_secret("MY_TEST_KEY", env_path=env_file, validator=lambda v: v.startswith("sk-or-v1-"))
    src, sval = su.secret_source("MY_TEST_KEY", env_path=env_file, validator=lambda v: v.startswith("sk-or-v1-"))
    assert val == "fallback-nonmatching-value"
    assert (src, sval) == (".env", "fallback-nonmatching-value")


def test_crash_handler_sanitizes_secrets(tmp_path):
    log = tmp_path / "crash.log"
    seen: list[str] = []
    old_hook = os.sys.excepthook
    old_thook = threading.excepthook
    try:
        g.install_crash_handlers(str(log), on_fatal=seen.append)
        try:
            raise RuntimeError("HTTP 401 Authorization: Bearer sk-or-v1-aabbccddeeff001122334455")
        except RuntimeError as exc:
            os.sys.excepthook(type(exc), exc, exc.__traceback__)
    finally:
        os.sys.excepthook = old_hook
        threading.excepthook = old_thook
    body = log.read_text(encoding="utf-8")
    assert "aabbccddeeff001122334455" not in body
    assert "***" in body
    assert seen and "aabbccddeeff001122334455" not in seen[0]


def test_fish_clone_missing_id_sanitizes_response(tmp_path):
    sample = tmp_path / "ref.wav"
    sample.write_bytes(b"RIFF" + b"\x00" * 32)
    fake_key = "a1b2c3d4e5f60718293a4b5c6d7e8f90"
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {"error": f"bad key {fake_key}"}
    mock_client = MagicMock()
    mock_client.__enter__.return_value.post.return_value = mock_resp
    with patch.object(fish_tts.httpx, "Client", return_value=mock_client):
        with pytest.raises(RuntimeError) as exc_info:
            fish_tts.clone_voice_from_file(sample, api_key=fake_key, cache_path=tmp_path / "cache.json")
    assert fake_key not in str(exc_info.value)
    assert "***" in str(exc_info.value)


def test_validate_mci_path_rejects_quotes_and_newlines():
    with pytest.raises(ValueError):
        g._validate_mci_path('foo"bar.mp3')
    with pytest.raises(ValueError):
        g._validate_mci_path("foo\nbar.mp3")
    assert os.path.isabs(g._validate_mci_path("sample.mp3"))


def test_merge_cloud_voices_does_not_touch_qt_state():
    dummy = g.TTSApp.__new__(g.TTSApp)
    dummy._voices_lock = threading.Lock()
    dummy.cloud_voice_values = []
    dummy.cloud_voice_combo = object()
    dummy.ui_queue = queue.Queue()
    dummy._active_voice_family = lambda: (_ for _ in ()).throw(AssertionError('UI called from worker'))
    added = dummy._merge_cloud_voices(["Тест (aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa)"])
    assert added >= 1
    kind, combo, values = dummy.ui_queue.get_nowait()
    assert kind == "combo_values"
    assert combo is dummy.cloud_voice_combo
    assert any('aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa' in v for v in values)
def test_license_and_ci_present():
    assert (ROOT / "LICENSE").is_file()
    assert "MIT License" in (ROOT / "LICENSE").read_text(encoding="utf-8")
    assert (ROOT / ".github" / "workflows" / "ci.yml").is_file()


def test_update_models_check_works_without_models_dir(tmp_path):
    spec = importlib.util.spec_from_file_location("update_models", ROOT / "update_models.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    fake_api = MagicMock()
    fake_api.return_value.model_info.return_value = MagicMock(sha="abcdef1234567890abcdef1234567890abcdef12")
    with patch.dict("sys.modules", {"huggingface_hub": MagicMock(HfApi=fake_api, snapshot_download=MagicMock())}):
        with patch("sys.argv", ["update_models.py", "--check", "--root", str(tmp_path)]):
            rc = mod.main()
    assert rc == 0


def test_update_models_install_fresh_clone(tmp_path):
    (tmp_path / "app").mkdir()
    spec = importlib.util.spec_from_file_location("update_models", ROOT / "update_models.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    sha = "1234567890abcdef1234567890abcdef12345678"
    fake_api = MagicMock()
    fake_api.return_value.model_info.return_value = MagicMock(sha=sha)

    def _fake_download(*, local_dir, **_kwargs):
        base = Path(local_dir)
        (base / "models").mkdir()
        (base / "models" / "text_encoder.onnx").write_bytes(b"onnx")
        (base / "ruaccent").mkdir()
        (base / "styles").mkdir()
        (base / "unicode_indexer.json").write_text("[]", encoding="utf-8")
        (base / "config.json").write_text("{}", encoding="utf-8")
        (base / "modeling_teratts.py").write_text("# m\n", encoding="utf-8")
        (base / "configuration_teratts.py").write_text("# c\n", encoding="utf-8")

    with patch.dict("sys.modules", {"huggingface_hub": MagicMock(HfApi=fake_api, snapshot_download=_fake_download)}):
        with patch("sys.argv", ["update_models.py", "--install", "--yes", "--root", str(tmp_path)]):
            rc = mod.main()
    assert rc == 0
    assert (tmp_path / "models" / "text_encoder.onnx").is_file()
    assert (tmp_path / "unicode_indexer.json").is_file()
    assert (tmp_path / "app" / "modeling_teratts.py").is_file()
    assert (tmp_path / "model_revision.txt").read_text(encoding="utf-8").strip() == sha


def test_no_personal_or_hardcoded_local_paths_in_python_files():
    bad = []
    for p in [*sorted((ROOT / "app").glob("*.py")), *sorted((ROOT / "tests").rglob("*.py")), ROOT / "update_models.py"]:
        if p.name == "test_audit_2026_12.py":
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        for needle in ("C:\\TeraTTS-GUI", "C:/TeraTTS-GUI", "E:\\Fish Audio", "E:/Fish Audio", "C:\\Users\\"):
            if needle in txt:
                bad.append(f"{p.relative_to(ROOT)} contains {needle!r}")
    assert not bad, bad

def test_normalize_typography_no_unsupported_warning():
    import warnings
    from app.teratts import UnicodeIndexer, normalize_input_text

    indexer = UnicodeIndexer(ROOT / "unicode_indexer.json")
    samples = [
        ("<ru>О\u2019Коннор и д\u02bcАртаньян сказали \u201eпривет\u201c\u2026</ru>",
         "<ru>О'Коннор и д'Артаньян сказали \"привет\".</ru>"),
        ("<ru>Пауза\u2026продолжение\u00a0и\u2011дефис \u2018тест\u2019</ru>",
         "<ru>Пауза. продолжение и-дефис 'тест'</ru>"),
        ("<en>Don\u2019t stop \u201cnow\u201d\u2026</en>",
         "<en>Don't stop \"now\".</en>"),
    ]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        for raw, expected in samples:
            assert normalize_input_text(raw, indexer) == expected
    assert caught == [], [str(w.message) for w in caught]


def test_show_fatal_error_does_not_block_in_headless(monkeypatch, capsys):
    """В offscreen/CI/pytest-среде _show_fatal_error пишет в stderr и не открывает модальный QMessageBox."""
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    with patch.object(g.QMessageBox, "critical", side_effect=AssertionError("QMessageBox called in headless")):
        g._show_fatal_error("Ошибка импорта", "onnxruntime отсутствует")
    err = capsys.readouterr().err
    assert "Ошибка импорта" in err
    assert "onnxruntime отсутствует" in err
