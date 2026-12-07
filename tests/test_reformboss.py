# -*- coding: utf-8 -*-
"""Тесты для модуля reformboss_tts и интеграции бэкенда Reformboss (ElevenLabs)."""
import os
import sys
import unittest
from unittest.mock import MagicMock, patch

APP_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "app")
sys.path.insert(0, os.path.abspath(APP_DIR))

# Гарантия путей Tcl/Tk на Windows
tcl_dir = os.path.join(sys.base_prefix, "tcl", "tcl8.6")
tk_dir = os.path.join(sys.base_prefix, "tcl", "tk8.6")
if os.path.isdir(tcl_dir):
    os.environ["TCL_LIBRARY"] = tcl_dir
if os.path.isdir(tk_dir):
    os.environ["TK_LIBRARY"] = tk_dir

import reformboss_tts as rb
import teratts_gui as g


class TestReformbossVoiceExtraction(unittest.TestCase):
    def test_preset_extraction(self):
        self.assertEqual(rb.extract_voice_id("Brian (Брайан — глубокий бархатный мужской бас-баритон)"), "Brian")
        self.assertEqual(rb.extract_voice_id("George (Джордж — солидный мужской голос)"), "George")
        self.assertEqual(rb.extract_voice_id("Daniel (Дэниел — авторитетный мужской диктор)"), "Daniel")
        self.assertEqual(rb.extract_voice_id("Rachel (Рэйчел — женский, спокойный рассказчик)"), "Rachel")
        self.assertEqual(rb.extract_voice_id("Sarah (Сара — женский)"), "Sarah")

    def test_custom_and_fallback(self):
        self.assertEqual(rb.extract_voice_id("Вставить свой голос / ID... (custom)"), "")
        self.assertEqual(rb.extract_voice_id(""), rb.REFORMBOSS_DEFAULT_VOICE)
        self.assertEqual(rb.extract_voice_id("Adam"), "Adam")
        self.assertEqual(rb.extract_voice_id("eleven_multilingual_v2_custom"), "eleven_multilingual_v2_custom")


class TestReformbossAudioValidation(unittest.TestCase):
    def test_id3_signature(self):
        valid_id3 = b"ID3\x04\x00\x00" + b"\x00" * 20
        self.assertTrue(rb._looks_like_audio(valid_id3, "mp3"))

    def test_adts_sync_signature(self):
        valid_sync = b"\xFF\xFB\x90\x00" + b"\x00" * 20
        self.assertTrue(rb._looks_like_audio(valid_sync, "mp3"))

    def test_json_error_rejected(self):
        json_err = b'{"error": {"message": "Invalid API key"}}'
        self.assertFalse(rb._looks_like_audio(json_err, "mp3"))
        self.assertFalse(rb._looks_like_audio(b"", "mp3"))


class TestReformbossSynthesize(unittest.TestCase):
    def test_empty_text_raises(self):
        with self.assertRaises(ValueError):
            rb.synthesize_chunk("", api_key="sk-test")

    def test_missing_key_raises(self):
        with patch("reformboss_tts.get_api_key", return_value=""):
            with self.assertRaises(ValueError):
                rb.synthesize_chunk("Привет мир", api_key="")

    @patch("httpx.Client")
    def test_synthesize_success(self, mock_client_cls):
        mock_client = MagicMock()
        mock_client_cls.return_value.__enter__.return_value = mock_client

        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.headers = {"content-length": "100"}
        valid_mp3 = b"ID3\x04\x00\x00" + b"\x00" * 94
        mock_resp.iter_bytes.return_value = [valid_mp3]

        mock_client.stream.return_value.__enter__.return_value = mock_resp

        audio = rb.synthesize_chunk("Текст книги для озвучки", api_key="sk-test123", voice="1")
        self.assertEqual(audio, valid_mp3)


class TestReformbossGUIIntegration(unittest.TestCase):
    def test_gui_backend_switching(self):
        app = g.TTSApp()
        app.withdraw()
        app.update()

        # Переключаем бэкенд на Reformboss
        app.backend_var.set("reformboss")
        app.on_backend_change()
        app.update()

        # Проверяем, что голоса переключились на Reformboss
        voice_values = list(app.cloud_voice_combo.cget("values"))
        self.assertEqual(voice_values, list(rb.REFORMBOSS_VOICES_RU))

        # Проверяем, что поле образца клонирования скрыто, а поле своего голоса отображается
        self.assertTrue(app.custom_voice_entry.winfo_ismapped())
        self.assertFalse(app.ref_audio_entry.winfo_ismapped())

        # Проверяем имя ключа для Reformboss
        self.assertEqual(app._key_env_name(), "REFORMBOSS_API_KEY")

        app.destroy()


if __name__ == "__main__":
    unittest.main()
