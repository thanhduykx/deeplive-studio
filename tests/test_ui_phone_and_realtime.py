"""Tests for realtime tracking integration and Local Phone QR UI in modules.ui."""

import json
import os
import queue
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import MagicMock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

import modules.globals  # noqa: E402
import modules.ui as ui  # noqa: E402
from modules.gettext import LanguageManager  # noqa: E402
from modules.phone_bridge import PHONE_CAMERA_INDEX  # noqa: E402

_APP = None


def setUpModule():
    global _APP
    _APP = QApplication.instance() or QApplication([])


def _frame(w: int = 32, h: int = 24, val: int = 0) -> np.ndarray:
    return np.full((h, w, 3), val, dtype=np.uint8)


class GlobalsAndPersistenceTest(unittest.TestCase):
    def test_defaults_and_switch_state_persistence(self):
        self.assertTrue(hasattr(modules.globals, "live_smooth_tracking"))
        self.assertTrue(hasattr(modules.globals, "phone_stream_output"))

        orig_cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmpdir:
            os.chdir(tmpdir)
            try:
                modules.globals.live_smooth_tracking = False
                ui.save_switch_states()
                self.assertTrue(os.path.exists("switch_states.json"))
                modules.globals.live_smooth_tracking = True
                ui.load_switch_states()
                self.assertFalse(modules.globals.live_smooth_tracking)
            finally:
                os.chdir(orig_cwd)
                modules.globals.live_smooth_tracking = True


class CameraRefreshPhoneBridgeTest(unittest.TestCase):
    def test_phone_camera_only_added_when_bridge_running(self):
        fake_bridge = MagicMock()
        fake_bridge.is_running = False
        with patch.object(ui, "load_switch_states"), \
             patch.object(ui, "save_switch_states"), \
             patch.object(ui, "get_available_cameras", return_value=([0], ["Cam 0"])), \
             patch.object(ui, "get_phone_bridge", return_value=fake_bridge):
            win = ui.MainWindow(lambda: None, lambda: None)
            self.addCleanup(win.deleteLater)
            self.assertEqual(win._camera_indices, [0])

            fake_bridge.is_running = True
            win._refresh_cameras()
            self.assertEqual(win._camera_indices, [0, PHONE_CAMERA_INDEX])


class WebcamPreviewWindowRealtimeTest(unittest.TestCase):
    def test_phone_camera_index_uses_phone_capturer_and_tick_drains_queue(self):
        class _FakePhoneCap:
            def __init__(self, idx):
                self.idx = idx
                self.actual_width = 320
                self.actual_height = 240
                self.actual_fps = 30.0
                self.released = False

            def start(self, w=0, h=0, fps=0):
                return True

            def read(self):
                time.sleep(0.02)
                return True, _frame(320, 240, 10)

            def release(self):
                self.released = True

        with patch.object(ui, "PhoneVideoCapturer", _FakePhoneCap), \
             patch.object(ui, "get_frame_processors_modules", lambda *_: []), \
             patch.object(ui, "detect_one_face_fast", lambda *_: None), \
             patch.object(ui, "detect_many_faces_fast", lambda *_: None):
            win = ui.WebcamPreviewWindow(PHONE_CAMERA_INDEX)
            self.addCleanup(win.deleteLater)
            try:
                self.assertIsInstance(win._cap, _FakePhoneCap)
                self.assertEqual(win._cap.idx, PHONE_CAMERA_INDEX)

                # Stop background workers cleanly before manually testing _tick()
                win._stop_event.set()
                win._capture_worker.wait(2000)
                win._processing_worker.wait(2000)
                win._stop_event.clear()

                while not win._processed_queue.empty():
                    win._processed_queue.get_nowait()

                win._image_label.resize(320, 240)
                win._processed_queue.put(_frame(320, 240, 1))
                win._processed_queue.put(_frame(320, 240, 99))

                with patch.object(ui, "fit_image_to_size", wraps=ui.fit_image_to_size) as fit_spy:
                    win._tick()
                    # Fits within 2px of 320x240 label -> fit_image_to_size skipped
                    fit_spy.assert_not_called()
                    self.assertTrue(win._processed_queue.empty())
            finally:
                win.close()


class ProcessingWorkerRealtimeTest(unittest.TestCase):
    def test_tracker_fp_ui_refresh_and_phone_push(self):
        events = []

        class _FakeTracker:
            def update_from_detection(self, frame, faces):
                events.append(("update", faces))
                return faces

            def track_frame(self, frame, faces):
                events.append(("track", faces))
                return faces

            def reset(self):
                events.append(("reset", None))

        fake_bridge = MagicMock()
        fake_bridge.is_running = True

        face = object()
        detections = iter([face, None])
        cq = queue.Queue(maxsize=4)
        pq = queue.Queue(maxsize=4)
        stop = threading.Event()

        fp_calls = []

        def fake_get_fps(names):
            fp_calls.append(dict(modules.globals.fp_ui))
            return []

        with patch.multiple(
            modules.globals,
            map_faces=False,
            many_faces=False,
            mouth_mask=False,
            source_path=None,
            live_smooth_tracking=True,
            phone_stream_output=True,
            show_fps=True,
            live_mirror=False,
        ), patch.object(ui, "LiveFaceTracker", _FakeTracker), \
             patch.object(ui, "get_phone_bridge", return_value=fake_bridge), \
             patch.object(ui, "get_frame_processors_modules", fake_get_fps), \
             patch.object(ui, "detect_one_face_fast", lambda *_: next(detections, None)):
            # camera_fps=30 -> det_interval=2 (frames 1=track? no face yet, 2=det, 3=track, 4=det->None->reset)
            worker = ui._ProcessingWorker(cq, pq, stop, 30.0)
            worker.start()
            try:
                for i in range(4):
                    if i == 2:
                        modules.globals.fp_ui["face_enhancer"] = True
                    cq.put(_frame(64, 48), timeout=2)
                    pq.get(timeout=2)
            finally:
                modules.globals.fp_ui["face_enhancer"] = False
                stop.set()
                worker.wait(5000)

        self.assertIn(("update", face), events)
        self.assertIn(("track", face), events)
        self.assertIn(("reset", None), events)
        self.assertGreaterEqual(len(fp_calls), 2)
        self.assertEqual(fake_bridge.push_processed_frame.call_count, 4)


class PhoneConnectDialogAndLocalizationTest(unittest.TestCase):
    def test_dialog_lifecycle_and_vi_translations(self):
        fake_bridge = MagicMock()
        fake_bridge.is_running = True
        fake_bridge.get_connect_url.side_effect = (
            lambda ip=None, prefer_https=True: (
                f"https://{ip or '192.168.1.10'}:8765/?t=abc"
                if prefer_https
                else f"http://{ip or '192.168.1.10'}:8766/?t=abc"
            )
        )
        fake_bridge.get_status.return_value = {
            "running": True,
            "clients": 1,
            "streaming_camera": False,
            "phone_fps": 0.0,
            "phone_resolution": "",
        }

        with patch.object(ui, "get_phone_bridge", return_value=fake_bridge), \
             patch.object(ui, "list_lan_ips", return_value=["192.168.1.10"]):
            dlg = ui.PhoneConnectDialog()
            self.addCleanup(dlg.deleteLater)
            dlg.show()
            QApplication.processEvents()
            self.assertGreaterEqual(dlg.width(), 420)
            self.assertEqual(dlg.url_label.text(), "https://192.168.1.10:8765/?t=abc")
            self.assertTrue(dlg.http_url_label.isVisible())
            self.assertFalse(dlg.qr_label.pixmap().isNull())
            self.assertEqual(dlg.qr_label.pixmap().width(), 240)
            self.assertGreater(dlg.url_label.geometry().top(), dlg.qr_label.geometry().bottom())
            self.assertGreater(dlg.http_url_label.geometry().top(), dlg.url_label.geometry().bottom())
            self.assertGreater(dlg.hint_label.geometry().top(), dlg.http_url_label.geometry().bottom())

            dlg.btn_new_qr.click()
            fake_bridge.regenerate_token.assert_called_once()

            dlg.btn_stop.click()
            fake_bridge.stop.assert_called_once()

    def test_vi_locale_has_all_new_keys(self):
        vi_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "locales",
            "vi.json",
        )
        with open(vi_path, "r", encoding="utf-8") as f:
            vi = json.load(f)
        required_keys = [
            "Smooth tracking",
            "Connect phone (QR)",
            "Phone Camera (QR Local)",
            "LAN IP:",
            "Scan QR on your phone",
            "Copy link",
            "New QR",
            "Stop server",
            "Start Live with Phone",
        ]
        for key in required_keys:
            self.assertIn(key, vi)
            self.assertTrue(vi[key].strip())

        lm = LanguageManager("vi")
        self.assertEqual(lm._("Connect phone (QR)"), vi["Connect phone (QR)"])


if __name__ == "__main__":
    unittest.main()
