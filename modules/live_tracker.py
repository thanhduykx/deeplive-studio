import copy
import math
import time
from typing import Any, List, Optional, Tuple

import cv2
import numpy as np

from insightface.app.common import Face


def _smoothing_factor(t_e: float, cutoff: Any) -> Any:
    r = 2.0 * math.pi * cutoff * t_e
    return r / (r + 1.0)


def _exponential_smoothing(a: Any, x: np.ndarray, x_prev: np.ndarray) -> np.ndarray:
    return a * x + (1.0 - a) * x_prev


class OneEuroFilter:
    """Velocity-adaptive low-pass filter for (N, 2) float32 landmark arrays.

    Eliminates sub-pixel jitter when still while keeping near-zero lag during
    fast motion. Automatically resets when landmarks jump by more than
    1.8 * inter-ocular distance.
    """

    def __init__(
        self,
        min_cutoff: float = 1.5,
        beta: float = 0.045,
        d_cutoff: float = 1.0,
    ) -> None:
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._x_prev: Optional[np.ndarray] = None
        self._dx_prev: Optional[np.ndarray] = None
        self._t_prev: Optional[float] = None

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = None
        self._t_prev = None

    def __call__(self, x: np.ndarray, t: Optional[float] = None) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float32)
        now = time.perf_counter() if t is None else float(t)

        if (
            self._x_prev is None
            or self._dx_prev is None
            or self._t_prev is None
            or self._x_prev.shape != arr.shape
        ):
            self._x_prev = arr.copy()
            self._dx_prev = np.zeros_like(arr, dtype=np.float32)
            self._t_prev = now
            return arr.copy()

        # Auto-reset on large jumps (> 1.8 * inter-ocular distance) to avoid
        # dragging landmarks across scene cuts or face swaps.
        if arr.ndim == 2 and arr.shape[0] >= 2 and arr.shape[1] >= 2:
            iod = float(np.linalg.norm(arr[1] - arr[0]))
            if iod < 1e-3:
                iod = float(np.linalg.norm(self._x_prev[1] - self._x_prev[0]))
            if iod > 1e-3:
                jump = float(np.mean(np.linalg.norm(arr - self._x_prev, axis=-1)))
                if jump > 1.8 * iod:
                    self._x_prev = arr.copy()
                    self._dx_prev = np.zeros_like(arr, dtype=np.float32)
                    self._t_prev = now
                    return arr.copy()

        dt = now - self._t_prev
        if dt <= 1e-6:
            dt = 1.0 / 30.0
        elif dt > 0.5:
            dt = 0.5

        a_d = _smoothing_factor(dt, self.d_cutoff)
        dx = (arr - self._x_prev) / dt
        dx_hat = _exponential_smoothing(a_d, dx, self._dx_prev)

        speed = np.linalg.norm(dx_hat, axis=-1, keepdims=True)
        cutoff = self.min_cutoff + self.beta * speed
        a = _smoothing_factor(dt, cutoff)
        x_hat = _exponential_smoothing(a, arr, self._x_prev).astype(np.float32)

        self._x_prev = x_hat.copy()
        self._dx_prev = dx_hat.astype(np.float32, copy=False)
        self._t_prev = now
        return x_hat


def _is_valid_face(face: Any) -> bool:
    if face is None:
        return False
    kps = getattr(face, "kps", None)
    return isinstance(kps, np.ndarray) and kps.shape == (5, 2)


def _extract_face_list(faces: Any) -> Tuple[bool, List[Any], bool]:
    """Return (is_valid, face_list, was_sequence)."""
    if faces is None:
        return False, [], False
    if isinstance(faces, (list, tuple)):
        face_list = list(faces)
        if not face_list or not all(_is_valid_face(f) for f in face_list):
            return False, [], True
        return True, face_list, True
    if not _is_valid_face(faces):
        return False, [], False
    return True, [faces], False


def _clone_face(face: Any) -> Any:
    if isinstance(face, dict):
        cloned = Face()
        for k, v in face.items():
            cloned[k] = v.copy() if isinstance(v, np.ndarray) else v
        return cloned
    return copy.copy(face)


def _to_gray_small(frame: np.ndarray, target_size: Optional[Tuple[int, int]] = None) -> Tuple[np.ndarray, float]:
    h, w = frame.shape[:2]
    if target_size is not None:
        tw, th = target_size
        scale = tw / float(w) if w > 0 else 1.0
        small = (
            cv2.resize(frame, (tw, th), interpolation=cv2.INTER_LINEAR)
            if (w != tw or h != th)
            else frame
        )
    else:
        max_dim = max(h, w)
        scale = 640.0 / max_dim if max_dim > 640 else 1.0
        if scale < 1.0:
            tw = max(1, int(round(w * scale)))
            th = max(1, int(round(h * scale)))
            small = cv2.resize(frame, (tw, th), interpolation=cv2.INTER_LINEAR)
        else:
            small = frame
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small.copy()
    return gray, scale


def _apply_affine_2d(pts: np.ndarray, m: np.ndarray) -> np.ndarray:
    return (pts @ m[:, :2].T + m[:, 2]).astype(np.float32)


def _transform_bbox(bbox: np.ndarray, m: np.ndarray, shift: np.ndarray) -> np.ndarray:
    x1, y1, x2, y2 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
    corners = np.array(
        [[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32
    )
    warped = _apply_affine_2d(corners, m) + shift
    return np.array(
        [
            float(np.min(warped[:, 0])),
            float(np.min(warped[:, 1])),
            float(np.max(warped[:, 0])),
            float(np.max(warped[:, 1])),
        ],
        dtype=np.float32,
    )


class LiveFaceTracker:
    """Combines per-face OneEuroFilter smoothing with PyrLK optical flow tracking."""

    def __init__(self, smoothing: bool = True, optical_flow: bool = True) -> None:
        self.smoothing = bool(smoothing)
        self.optical_flow = bool(optical_flow)
        self._prev_gray: Optional[np.ndarray] = None
        self._frame_shape: Optional[Tuple[int, int]] = None
        self._flow_scale: float = 1.0
        self._tracks: List[Tuple[np.ndarray, np.ndarray, OneEuroFilter]] = []
        self.needs_redetect: bool = False

    def reset(self) -> None:
        self._prev_gray = None
        self._frame_shape = None
        self._flow_scale = 1.0
        self._tracks.clear()
        self.needs_redetect = False

    def _find_best_track(self, kps: np.ndarray, used_indices: set) -> Tuple[int, np.ndarray]:
        eye_center = ((kps[0] + kps[1]) * 0.5).astype(np.float32)
        iod = float(np.linalg.norm(kps[1] - kps[0]))
        max_dist = max(iod * 2.5, 80.0)

        best_idx = -1
        best_dist = max_dist
        for idx, (_, prev_center, _) in enumerate(self._tracks):
            if idx in used_indices:
                continue
            dist = float(np.linalg.norm(eye_center - prev_center))
            if dist < best_dist:
                best_dist = dist
                best_idx = idx
        return best_idx, eye_center

    def _match_and_filter(self, kps: np.ndarray, used_indices: set) -> Tuple[np.ndarray, int]:
        best_idx, eye_center = self._find_best_track(kps, used_indices)
        raw_copy = kps.astype(np.float32, copy=True)

        if best_idx >= 0:
            used_indices.add(best_idx)
            _, _, filt = self._tracks[best_idx]
            self._tracks[best_idx] = (raw_copy, eye_center, filt)
        else:
            filt = OneEuroFilter()
            best_idx = len(self._tracks)
            self._tracks.append((raw_copy, eye_center, filt))
            used_indices.add(best_idx)

        if self.smoothing:
            filtered = filt(kps)
        else:
            filtered = raw_copy.copy()
        return filtered, best_idx

    def update_from_detection(self, frame: np.ndarray, faces: Any) -> Any:
        valid, face_list, was_seq = _extract_face_list(faces)
        if not valid:
            return faces

        gray, scale = _to_gray_small(frame)
        self._prev_gray = gray
        self._frame_shape = frame.shape[:2]
        self._flow_scale = scale
        self.needs_redetect = False

        used_indices: set = set()
        updated_faces: List[Any] = []
        for face in face_list:
            orig_kps = face.kps.astype(np.float32)
            filtered_kps, _ = self._match_and_filter(orig_kps, used_indices)

            cloned = _clone_face(face)
            cloned.kps = filtered_kps
            bbox = getattr(cloned, "bbox", None)
            if isinstance(bbox, np.ndarray) and bbox.shape == (4,):
                delta = np.mean(filtered_kps - orig_kps, axis=0)
                new_bbox = bbox.astype(np.float32, copy=True)
                new_bbox[0] += delta[0]
                new_bbox[2] += delta[0]
                new_bbox[1] += delta[1]
                new_bbox[3] += delta[1]
                cloned.bbox = new_bbox
            updated_faces.append(cloned)

        # Prune tracks that were not matched in this detection pass.
        self._tracks = [self._tracks[i] for i in sorted(used_indices)]
        return updated_faces if was_seq else updated_faces[0]

    def track_frame(self, frame: np.ndarray, cached_faces: Any) -> Any:
        valid, face_list, was_seq = _extract_face_list(cached_faces)
        if not valid:
            return cached_faces
        if not self.optical_flow or self._prev_gray is None:
            return cached_faces

        if self._frame_shape is not None and frame.shape[:2] != self._frame_shape:
            self.reset()
            self.needs_redetect = True
            return cached_faces

        prev_h, prev_w = self._prev_gray.shape[:2]
        curr_gray, scale = _to_gray_small(frame, target_size=(prev_w, prev_h))
        self._flow_scale = scale

        used_indices: set = set()
        raw_used_indices: set = set()
        tracked_faces: List[Any] = []
        any_tracked = False
        all_tracked = True
        for face in face_list:
            face_kps = face.kps.astype(np.float32)
            raw_idx, _ = self._find_best_track(face_kps, raw_used_indices)
            if raw_idx >= 0:
                raw_used_indices.add(raw_idx)
                orig_kps = self._tracks[raw_idx][0]
            else:
                orig_kps = face_kps

            pts_prev = (orig_kps * scale).reshape(-1, 1, 2)
            pts_next, status, _ = cv2.calcOpticalFlowPyrLK(
                self._prev_gray,
                curr_gray,
                pts_prev,
                None,
                winSize=(15, 15),
                maxLevel=2,
            )

            cloned = _clone_face(face)
            valid_mask = status is not None and status.ravel() == 1
            face_tracked = False
            if isinstance(valid_mask, np.ndarray) and int(np.sum(valid_mask)) >= 3:
                kps_next = pts_next.reshape(-1, 2) / scale
                m, _ = cv2.estimateAffinePartial2D(
                    orig_kps[valid_mask], kps_next[valid_mask], method=cv2.LMEDS
                )
                if m is not None:
                    aff_scale = math.hypot(float(m[0, 0]), float(m[0, 1]))
                    if 0.75 <= aff_scale <= 1.33:
                        transformed_kps = _apply_affine_2d(orig_kps, m)
                        filtered_kps, _ = self._match_and_filter(transformed_kps, used_indices)
                        smooth_delta = np.mean(filtered_kps - transformed_kps, axis=0)

                        cloned.kps = filtered_kps
                        bbox = getattr(cloned, "bbox", None)
                        if isinstance(bbox, np.ndarray) and bbox.shape == (4,):
                            cloned.bbox = _transform_bbox(bbox, m, smooth_delta)

                        lmk = getattr(cloned, "landmark_2d_106", None)
                        if isinstance(lmk, np.ndarray) and lmk.ndim == 2 and lmk.shape[1] >= 2:
                            new_lmk = lmk.astype(np.float32, copy=True)
                            new_lmk[:, :2] = _apply_affine_2d(new_lmk[:, :2], m) + smooth_delta
                            cloned.landmark_2d_106 = new_lmk
                        face_tracked = True

            if face_tracked:
                any_tracked = True
            else:
                all_tracked = False
            tracked_faces.append(cloned)

        if any_tracked:
            self._prev_gray = curr_gray
        if not all_tracked:
            self.needs_redetect = True
        return tracked_faces if was_seq else tracked_faces[0]
