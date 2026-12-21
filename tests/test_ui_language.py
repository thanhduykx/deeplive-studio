import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image
from PySide6.QtWidgets import QApplication, QGroupBox

from modules import globals as settings, ui
from modules.gettext import LanguageManager


class LocaleTest(unittest.TestCase):
    def test_switch_back_to_english_resets_translations(self):
        languages = LanguageManager("vi")
        self.assertEqual(languages._("Ready"), "Sẵn sàng")
        self.assertEqual(languages._("Target selected: ảnh.png"), "Tệp đích: ảnh.png")
        self.assertFalse(languages.load_language("../unknown"))
        self.assertEqual(languages.current_language, "vi")
        self.assertTrue(languages.load_language("en"))
        self.assertEqual(languages._("Ready"), "Ready")
        self.assertEqual(languages._("Target selected: ảnh.png"), "Target selected: ảnh.png")


class LanguageWidgetTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_language_change_preserves_media_and_settings(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(vars(settings)), \
                patch.object(ui, "get_available_cameras", return_value=([0], ["Test camera"])), \
                patch.object(ui, "_LANG", LanguageManager("en")), \
                patch.object(ui, "_PREVIEW", None), patch.object(ui, "_WEBCAM_PREVIEW", None), \
                patch.object(ui, "_MAPPER", None), patch.object(ui, "_LIVE_MAPPER", None):
            previous_dir = os.getcwd()
            os.chdir(directory)
            try:
                settings.source_path = None
                settings.target_path = None
                settings.map_faces = False
                settings.fp_ui = {"face_enhancer": False}
                window = ui.MainWindow(lambda: None, lambda: None)
                self.addCleanup(window.deleteLater)
                source = str(Path(directory) / "ảnh nguồn.png")
                target = str(Path(directory) / "đích.png")
                Image.new("RGB", (24, 24), "blue").save(source)
                Image.new("RGB", (24, 24), "red").save(target)
                window._load_source(source)
                window._load_target(target)
                window.s_transparency.setValue(45)
                window.cb_enhancer.setCurrentIndex(window.cb_enhancer.findData("GFPGAN"))
                window.cb_video_encoder.setCurrentIndex(window.cb_video_encoder.findData("libx265"))
                window.s_video_quality.setValue(24)
                window.set_status("Target selected: đích.png")

                window.cb_language.setCurrentIndex(window.cb_language.findData("vi"))
                self.assertEqual(window.btn_start.text(), "Xuất kết quả")
                self.assertEqual(window.statusBar().currentMessage(), "Tệp đích: đích.png")
                self.assertIn("Khuôn mặt nguồn", [group.title() for group in window.findChildren(QGroupBox)])
                self.assertEqual(window.cb_enhancer.itemText(0), "Không dùng")
                self.assertEqual(window.cb_enhancer.currentData(), "GFPGAN")
                self.assertEqual(window.cb_video_encoder.currentData(), "libx265")
                self.assertEqual(window.s_video_quality.value(), 24)
                self.assertEqual(ui._read_switch_states()["video_quality"], 24)
                self.assertEqual(window.source_filename.text(), "ảnh nguồn.png")
                self.assertEqual(settings.source_path, source)
                self.assertEqual(window.s_transparency.value(), 45)
                self.assertEqual(ui._read_switch_states()["language"], "vi")

                window.cb_language.setCurrentIndex(window.cb_language.findData("en"))
                self.assertEqual(window.btn_start.text(), "Start")
                self.assertEqual(window.cb_enhancer.itemText(0), "None")
                self.assertEqual(window.statusBar().currentMessage(), "Target selected: đích.png")
                window._clear_media(True)
                self.assertIsNone(settings.target_path)
                self.assertFalse(window.btn_start.isEnabled())
                self.assertEqual(window.target_filename.text(), "No file selected")
                window.close()
            finally:
                os.chdir(previous_dir)

    def test_export_uses_background_thread(self):
        started = threading.Event()
        finish = threading.Event()

        def export():
            started.set()
            finish.wait(3)

        with tempfile.TemporaryDirectory() as directory, patch.dict(vars(settings)), \
                patch.object(ui, "get_available_cameras", return_value=([], [])), \
                patch.object(ui, "_LANG", LanguageManager("en")), \
                patch.object(ui, "load_switch_states"), patch.object(ui, "save_switch_states"), \
                patch.object(ui, "_PREVIEW", None), patch.object(ui, "_WEBCAM_PREVIEW", None):
            folder = Path(directory)
            settings.source_path = str(folder / "source.png")
            settings.target_path = str(folder / "target.png")
            Image.new("RGB", (24, 24)).save(settings.source_path)
            Image.new("RGB", (24, 24)).save(settings.target_path)
            window = ui.MainWindow(export, lambda: None)
            self.addCleanup(window.deleteLater)
            with patch.object(ui.QFileDialog, "getSaveFileName", return_value=(str(folder / "result.png"), "")):
                try:
                    window._select_output_and_start()
                    self.assertTrue(started.wait(1))
                    self.assertTrue(window._processing)
                    self.assertFalse(window._workspace.isEnabled())
                finally:
                    finish.set()
                    if window._export_worker is not None:
                        window._export_worker.wait(3000)
                    deadline = time.monotonic() + 2
                    while window._processing and time.monotonic() < deadline:
                        self.app.processEvents()
                        time.sleep(0.01)
            self.assertFalse(window._processing)
            self.assertTrue(window._workspace.isEnabled())
            window.close()


if __name__ == "__main__":
    unittest.main()
