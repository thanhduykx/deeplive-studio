from typing import Any
import cv2
import numpy as np
import modules.globals  # Import the globals to check the color correction toggle


def fix_blueish_cast(frame: np.ndarray) -> np.ndarray:
    """Gently balance B/G channel gains toward luminance mean in BGR space."""
    if frame is None or frame.ndim != 3 or frame.shape[2] < 3 or frame.size == 0:
        return frame

    b_mean = float(np.mean(frame[:, :, 0]))
    g_mean = float(np.mean(frame[:, :, 1]))
    r_mean = float(np.mean(frame[:, :, 2]))
    lum_mean = (b_mean + g_mean + r_mean) / 3.0
    if lum_mean < 1.0:
        return frame

    b_gain = float(np.clip(lum_mean / max(b_mean, 1.0), 0.82, 1.18))
    g_gain = float(np.clip(lum_mean / max(g_mean, 1.0), 0.82, 1.18))

    corrected = frame.astype(np.float32, copy=True)
    corrected[:, :, 0] *= b_gain
    corrected[:, :, 1] *= g_gain
    return np.clip(corrected, 0, 255).astype(frame.dtype)


def get_video_frame(video_path: str, frame_number: int = 0) -> Any:
    capture = cv2.VideoCapture(video_path)

    # Set MJPEG format to ensure correct color space handling
    capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))

    frame_total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if frame_total <= 0:
        capture.release()
        return None

    target_index = 0 if frame_number <= 1 else min(frame_total - 1, frame_number - 1)
    capture.set(cv2.CAP_PROP_POS_FRAMES, target_index)
    has_frame, frame = capture.read()

    if has_frame and modules.globals.color_correction:
        frame = fix_blueish_cast(frame)

    capture.release()
    return frame if has_frame else None


def get_video_frame_total(video_path: str) -> int:
    capture = cv2.VideoCapture(video_path)
    video_frame_total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    capture.release()
    return video_frame_total
