import os
import sys
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np
from insightface.app.common import Face

import modules.globals
from modules.capturer import fix_blueish_cast, get_video_frame
from modules.live_tracker import LiveFaceTracker, OneEuroFilter


def _make_textured_frame(height: int = 480, width: int = 640, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = rng.integers(40, 210, size=(height, width, 3), dtype=np.uint8)
    # Smooth slightly then add sharp local features so PyrLK has strong corners.
    frame = cv2.GaussianBlur(base, (5, 5), 1.0)
    for y in range(100, 380, 18):
        for x in range(180, 460, 18):
            cv2.circle(frame, (x, y), 3, (255, 255, 255), -1)
            cv2.circle(frame, (x + 5, y + 5), 2, (15, 15, 15), -1)
    return frame


def _shift_frame(frame: np.ndarray, dx: float, dy: float) -> np.ndarray:
    m = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
    return cv2.warpAffine(
        frame, m, (frame.shape[1], frame.shape[0]), borderMode=cv2.BORDER_REFLECT
    )


def _sample_face(offset_x: float = 0.0, offset_y: float = 0.0) -> Face:
    kps = np.array(
        [
            [270.0 + offset_x, 200.0 + offset_y],
            [350.0 + offset_x, 200.0 + offset_y],
            [310.0 + offset_x, 245.0 + offset_y],
            [280.0 + offset_x, 290.0 + offset_y],
            [340.0 + offset_x, 290.0 + offset_y],
        ],
        dtype=np.float32,
    )
    bbox = np.array(
        [230.0 + offset_x, 160.0 + offset_y, 390.0 + offset_x, 330.0 + offset_y],
        dtype=np.float32,
    )
    lmk = np.tile(np.array([[310.0 + offset_x, 245.0 + offset_y]], dtype=np.float32), (106, 1))
    return Face(bbox=bbox, kps=kps, det_score=0.99, landmark_2d_106=lmk)


class OneEuroFilterTest(unittest.TestCase):
    def test_jitter_reduction_stationary_kps(self):
        rng = np.random.default_rng(42)
        base_kps = _sample_face().kps
        filt = OneEuroFilter(min_cutoff=1.5, beta=0.045, d_cutoff=1.0)

        raw_samples = []
        filtered_samples = []
        for i in range(180):
            noisy = base_kps + rng.normal(0.0, 1.5, size=base_kps.shape).astype(np.float32)
            raw_samples.append(noisy)
            filtered_samples.append(filt(noisy, t=i / 60.0))

        raw_std = float(np.std(np.stack(raw_samples[20:], axis=0), axis=0).mean())
        filt_std = float(np.std(np.stack(filtered_samples[20:], axis=0), axis=0).mean())
        reduction = 1.0 - (filt_std / raw_std)
        self.assertGreater(
            reduction,
            0.65,
            f"Expected >65% jitter std reduction, got {reduction:.2%}",
        )

    def test_auto_reset_on_large_jump(self):
        filt = OneEuroFilter()
        kps1 = _sample_face(0.0, 0.0).kps  # IOD = 80 px
        filt(kps1, t=0.0)

        # Jump by 200 px (> 1.8 * 80 = 144 px) -> must snap immediately.
        kps2 = _sample_face(200.0, 0.0).kps
        out = filt(kps2, t=1.0 / 30.0)
        np.testing.assert_allclose(out, kps2, atol=1e-4)


class LiveFaceTrackerTest(unittest.TestCase):
    def test_mock_passthrough_untouched(self):
        tracker = LiveFaceTracker()
        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        sentinel = object()

        for payload in (None, "A", sentinel, ["A", "B"], [sentinel], []):
            self.assertIs(tracker.update_from_detection(frame, payload), payload)
            self.assertIs(tracker.track_frame(frame, payload), payload)

    def test_synthetic_motion_tracking_accuracy(self):
        tracker = LiveFaceTracker(smoothing=False, optical_flow=True)
        frame0 = _make_textured_frame()
        face0 = _sample_face()

        cached = tracker.update_from_detection(frame0, face0)
        self.assertIsInstance(cached, Face)

        step_dx, step_dy = 4.0, 3.0
        for step in range(1, 4):
            total_dx = step * step_dx
            total_dy = step * step_dy
            frame_i = _shift_frame(frame0, total_dx, total_dy)
            cached = tracker.track_frame(frame_i, cached)

            expected_kps = _sample_face(total_dx, total_dy).kps
            mean_err = float(np.mean(np.linalg.norm(cached.kps - expected_kps, axis=-1)))
            self.assertLess(
                mean_err,
                2.5,
                f"Step {step} kps tracking error {mean_err:.3f}px >= 2.5px",
            )

            expected_lmk = _sample_face(total_dx, total_dy).landmark_2d_106
            lmk_err = float(
                np.mean(np.linalg.norm(cached.landmark_2d_106 - expected_lmk, axis=-1))
            )
            self.assertLess(lmk_err, 2.5)

    def test_list_input_preserves_type_and_clones(self):
        tracker = LiveFaceTracker()
        frame0 = _make_textured_frame()
        face0 = _sample_face()

        out = tracker.update_from_detection(frame0, [face0])
        self.assertIsInstance(out, list)
        self.assertEqual(len(out), 1)
        self.assertIsNot(out[0], face0)

        frame1 = _shift_frame(frame0, 3.0, -2.0)
        tracked = tracker.track_frame(frame1, out)
        self.assertIsInstance(tracked, list)
        self.assertEqual(len(tracked), 1)
        self.assertIsNot(tracked[0], out[0])

    def test_resolution_change_resets_and_sets_needs_redetect(self):
        tracker = LiveFaceTracker(smoothing=False, optical_flow=True)
        frame0 = _make_textured_frame(height=240, width=320)
        face0 = _sample_face()

        cached = tracker.update_from_detection(frame0, face0)
        self.assertFalse(tracker.needs_redetect)

        frame_rotated = _make_textured_frame(height=320, width=240)
        tracker.track_frame(frame_rotated, cached)
        self.assertTrue(tracker.needs_redetect)

        tracker.update_from_detection(frame_rotated, face0)
        self.assertFalse(tracker.needs_redetect)

    def test_tracking_failure_sets_needs_redetect(self):
        tracker = LiveFaceTracker(smoothing=False, optical_flow=True)
        frame0 = _make_textured_frame()
        face0 = _sample_face()
        cached = tracker.update_from_detection(frame0, face0)

        with patch(
            "modules.live_tracker.cv2.calcOpticalFlowPyrLK",
            return_value=(None, np.zeros((5, 1), dtype=np.uint8), None),
        ):
            tracker.track_frame(frame0, cached)
        self.assertTrue(tracker.needs_redetect)

    def test_smoothing_enabled_does_not_drift_raw_optical_flow(self):
        tracker = LiveFaceTracker(smoothing=True, optical_flow=True)
        frame0 = _make_textured_frame()
        face0 = _sample_face()

        cached = tracker.update_from_detection(frame0, face0)
        for step in range(1, 7):
            dx, dy = step * 3.5, step * 2.0
            frame_i = _shift_frame(frame0, dx, dy)
            cached = tracker.track_frame(frame_i, cached)

        # Even with smoothing=True, internal raw_kps should track the true shift accurately.
        expected_kps = _sample_face(6 * 3.5, 6 * 2.0).kps
        raw_kps = tracker._tracks[0][0]
        raw_err = float(np.mean(np.linalg.norm(raw_kps - expected_kps, axis=-1)))
        self.assertLess(raw_err, 3.0, f"Raw optical flow drifted: {raw_err:.2f}px")


class CapturerColorCorrectionTest(unittest.TestCase):
    def test_fix_blueish_cast_no_rb_swap(self):
        # Pure red-dominant BGR frame must remain red-dominant (R > B).
        red_bgr = np.zeros((32, 32, 3), dtype=np.uint8)
        red_bgr[:, :, 0] = 20   # B
        red_bgr[:, :, 1] = 40   # G
        red_bgr[:, :, 2] = 200  # R

        fixed = fix_blueish_cast(red_bgr)
        self.assertGreater(float(fixed[:, :, 2].mean()), float(fixed[:, :, 0].mean()))
        self.assertEqual(int(fixed[0, 0, 2]), 200)

        # Blue-cast frame should have its B channel attenuated.
        blue_cast = np.zeros((32, 32, 3), dtype=np.uint8)
        blue_cast[:, :, 0] = 210
        blue_cast[:, :, 1] = 120
        blue_cast[:, :, 2] = 110
        fixed_blue = fix_blueish_cast(blue_cast)
        self.assertLess(float(fixed_blue[:, :, 0].mean()), 210.0)

    def test_get_video_frame_color_correction_preserves_bgr(self):
        red_bgr = np.zeros((16, 16, 3), dtype=np.uint8)
        red_bgr[:, :, 0] = 10
        red_bgr[:, :, 1] = 20
        red_bgr[:, :, 2] = 220

        mock_cap = MagicMock()
        mock_cap.get.return_value = 5
        mock_cap.read.return_value = (True, red_bgr.copy())

        prev_cc = modules.globals.color_correction
        modules.globals.color_correction = True
        try:
            with patch("modules.capturer.cv2.VideoCapture", return_value=mock_cap):
                out = get_video_frame("dummy.mp4", frame_number=1)
        finally:
            modules.globals.color_correction = prev_cc

        self.assertIsNotNone(out)
        # Must NOT have called CAP_PROP_CONVERT_RGB
        set_props = [call.args[0] for call in mock_cap.set.call_args_list]
        self.assertNotIn(cv2.CAP_PROP_CONVERT_RGB, set_props)
        # Red channel must remain dominant (not swapped to Blue).
        self.assertGreater(float(out[:, :, 2].mean()), float(out[:, :, 0].mean()))


if __name__ == "__main__":
    unittest.main()
