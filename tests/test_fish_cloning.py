"""Тесты функционала клонирования голоса для Fish Audio."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

APP_DIR = Path(__file__).resolve().parent.parent / "app"
sys.path.insert(0, str(APP_DIR))

import fish_tts
import teratts_gui


class TestFishCloning(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.cache_file = Path(self.temp_dir.name) / "test_clones_cache.json"

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_cache_save_and_load(self):
        cache = {"hash123": {"id": "model_abc", "title": "test"}}
        fish_tts._save_clones_cache(cache, self.cache_file)
        loaded = fish_tts._load_clones_cache(self.cache_file)
        self.assertEqual(loaded, cache)

    def test_clone_voice_from_file_uses_cache(self):
        sample_audio = Path(self.temp_dir.name) / "sample.wav"
        sample_audio.write_bytes(b"RIFF....WAVEfmt ....data....")

        import hashlib
        audio_hash = hashlib.sha256(sample_audio.read_bytes()).hexdigest()

        cache = {audio_hash: {"id": "cached_model_id_123", "title": "MyClone"}}
        fish_tts._save_clones_cache(cache, self.cache_file)

        with patch("httpx.Client") as mock_client:
            res_id = fish_tts.clone_voice_from_file(
                sample_audio,
                api_key="dummy_key",
                cache_path=self.cache_file
            )
            mock_client.assert_not_called()
            self.assertEqual(res_id, "cached_model_id_123")

    def test_clone_voice_from_file_api_call(self):
        sample_audio = Path(self.temp_dir.name) / "new_sample.wav"
        sample_audio.write_bytes(b"RIFF1234WAVEfmt new voice data")

        mock_resp = MagicMock()
        mock_resp.status_code = 201
        mock_resp.json.return_value = {"_id": "new_created_model_999"}

        with patch("httpx.Client") as mock_client_cls:
            mock_client = MagicMock()
            mock_client.__enter__.return_value = mock_client
            mock_client.post.return_value = mock_resp
            mock_client_cls.return_value = mock_client

            res_id = fish_tts.clone_voice_from_file(
                sample_audio,
                api_key="test_key_xyz",
                cache_path=self.cache_file
            )

            self.assertEqual(res_id, "new_created_model_999")
            mock_client.post.assert_called_once()
            args, kwargs = mock_client.post.call_args
            self.assertEqual(args[0], fish_tts.FISH_MODEL_URL)
            self.assertEqual(kwargs["data"]["train_mode"], "fast")
            self.assertEqual(kwargs["data"]["type"], "tts")
            self.assertEqual(kwargs["headers"]["Authorization"], "Bearer test_key_xyz")

        loaded = fish_tts._load_clones_cache(self.cache_file)
        import hashlib
        h = hashlib.sha256(sample_audio.read_bytes()).hexdigest()
        self.assertIn(h, loaded)
        self.assertEqual(loaded[h]["id"], "new_created_model_999")

    def test_fetch_russian_voices_prioritizes_official(self):
        official_items = [
            {"_id": "11111111111111111111111111111111", "title": "Артём Artyom", "author": {"_id": fish_tts.OFFICIAL_AUTHOR_ID}},
            {"_id": "22222222222222222222222222222222", "title": "Кира Kira", "author": {"_id": fish_tts.OFFICIAL_AUTHOR_ID}},
        ]
        community_items = [
            {"_id": "33333333333333333333333333333333", "title": "Меллстрой", "author": {"_id": "user1", "nickname": "User"}},
            {"_id": "11111111111111111111111111111111", "title": "Артём Artyom", "author": {"_id": fish_tts.OFFICIAL_AUTHOR_ID}},
        ]

        def fake_list_voices(**kwargs):
            if kwargs.get("author_id") == fish_tts.OFFICIAL_AUTHOR_ID:
                return official_items
            if kwargs.get("page_number") == 1:
                return community_items
            return []

        with patch.object(fish_tts, "list_voices", side_effect=fake_list_voices):
            res = fish_tts.fetch_russian_voices(pages=2)

        self.assertEqual(res, [
            "[Fish Official] Артём Artyom (11111111111111111111111111111111)",
            "[Fish Official] Кира Kira (22222222222222222222222222222222)",
            "Меллстрой (33333333333333333333333333333333)",
        ])


class TestGUIState(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = teratts_gui.TTSApp()
        cls.app.withdraw()

    @classmethod
    def tearDownClass(cls):
        try:
            cls.app.destroy()
        except Exception:
            pass

    def test_ui_controls_visibility_for_fish(self):
        self.app.backend_var.set("fish")
        self.app._update_cloud_controls_state()

        self.assertEqual(self.app.ref_audio_entry.winfo_manager(), "grid")
        self.assertEqual(self.app.ref_audio_button.winfo_manager(), "grid")
        self.assertEqual(self.app.custom_voice_entry.winfo_manager(), "grid")

        hint = self.app._cloud_hint_text()
        self.assertIn("Fish Audio", hint)
        self.assertIn("образец WAV/MP3", hint)

    def test_ui_controls_visibility_for_heygen(self):
        self.app.backend_var.set("openrouter")
        self.app.openrouter_model_var.set("heygen/heygen-voice-1-turbo:free")
        self.app._update_cloud_controls_state()

        self.assertEqual(self.app.ref_audio_entry.winfo_manager(), "grid")
        self.assertEqual(self.app.custom_voice_entry.winfo_manager(), "")

    def test_ui_controls_visibility_for_openrouter_fish(self):
        self.app.backend_var.set("openrouter")
        combo_values = self.app.openrouter_model_combo.cget("values")
        self.assertIn("fish-audio/s2.1-pro-free:free", combo_values)
        self.assertIn("fish-audio/s3-pro:free", combo_values)

        for model_slug in ("fish-audio/s2.1-pro-free:free", "fish-audio/s3-pro:free"):
            self.app.openrouter_model_var.set(model_slug)
            self.app.on_cloud_model_change(log=False)

            self.assertEqual(self.app.openrouter_model_combo.currentText(), model_slug)
            self.assertEqual(self.app.ref_audio_entry.winfo_manager(), "")
            self.assertEqual(self.app.custom_voice_entry.winfo_manager(), "grid")
            self.assertFalse(self.app.fish_catalog_button.isHidden())
            self.assertFalse(self.app.fish_voices_button.isHidden())

    def test_voices_bound_to_provider_and_isolated(self):
        from PySide6.QtCore import Qt

        self.assertGreaterEqual(self.app.cloud_voice_combo.maxVisibleItems(), 20)
        completer = self.app.cloud_voice_combo.completer()
        self.assertIsNotNone(completer)
        self.assertEqual(completer.filterMode(), Qt.MatchFlag.MatchContains)

        # Fish: официальные голоса вверху списка, после default
        self.app.backend_var.set("openrouter")
        self.app.openrouter_model_var.set("fish-audio/s3-pro:free")
        self.app.on_backend_change()
        fish_vals = self.app.cloud_voice_combo.cget("values")
        self.assertEqual(fish_vals[0], "default (Fish авто)")
        self.assertTrue(fish_vals[1].startswith("[Fish Official] "))
        self.assertEqual(fish_vals[-1], "Вставить свой ID... (custom)")

        # Выбираем официальный голос Fish
        self.app.openrouter_voice_var.set(fish_vals[2])
        self.app.on_cloud_voice_change(fish_vals[2])

        # Переключаемся на HeyGen — только голоса HeyGen, кнопки Fish скрыты
        self.app.openrouter_model_var.set("heygen/heygen-voice-1-turbo:free")
        self.app.on_cloud_model_change(log=False)
        self.assertEqual(self.app.cloud_voice_combo.cget("values"), teratts_gui.HEYGEN_VOICES_RU)
        self.assertTrue(self.app.fish_catalog_button.isHidden())
        self.assertTrue(self.app.fish_voices_button.isHidden())

        # Переключаемся на Reformboss — только голоса Reformboss, кнопки Fish скрыты
        self.app.backend_var.set("reformboss")
        self.app.on_backend_change()
        rb_vals = self.app.cloud_voice_combo.cget("values")
        self.assertEqual(rb_vals, teratts_gui.REFORMBOSS_VOICES_RU)
        self.assertTrue(self.app.fish_catalog_button.isHidden())
        self.assertTrue(self.app.fish_voices_button.isHidden())

        # Фоновое обновление Fish-голосов не должно перетирать Reformboss
        self.app._merge_cloud_voices(["Новый голос (aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa)"])
        self.app._process_ui_queue()
        self.assertEqual(self.app.cloud_voice_combo.cget("values"), teratts_gui.REFORMBOSS_VOICES_RU)

        # Возврат на прямой Fish — возвращаются голоса Fish и ранее выбранный голос
        self.app.backend_var.set("fish")
        self.app.on_backend_change()
        self.assertFalse(self.app.fish_catalog_button.isHidden())
        self.assertFalse(self.app.fish_voices_button.isHidden())
        self.assertEqual(self.app.openrouter_voice_var.get(), fish_vals[2])


if __name__ == "__main__":
    unittest.main()
