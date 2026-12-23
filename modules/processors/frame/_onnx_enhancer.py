"""Shared ONNX-based face enhancement utilities for GPEN-BFR models.

Provides session creation, pre/post processing, and the core
enhance-face-via-ONNX pipeline.
"""

import os
import platform
import threading
from typing import Any

import cv2
import numpy as np
import onnxruntime

import modules.globals
from modules.platform_info import OPENVINO_PROVIDER_CONFIG

IS_APPLE_SILICON = platform.system() == "Darwin" and platform.machine() == "arm64"

# Limit concurrent ONNX calls to avoid VRAM exhaustion on multi-face frames
THREAD_SEMAPHORE = threading.Semaphore(min(max(1, (os.cpu_count() or 1)), 8))

# Reusable CUDA IO binding / OrtValue cache keyed by (id(session), shape)
_IO_BINDING_CACHE: dict[tuple[int, tuple[int, ...]], dict[str, Any]] = {}
_IO_BINDING_CACHE_LOCK = threading.Lock()

# Cached smooth super-ellipse feathered uint8 alpha masks keyed by input_size
_ENHANCER_MASK_CACHE: dict[int, np.ndarray] = {}
_ENHANCER_MASK_LOCK = threading.Lock()


def build_provider_config(providers=None):
    """Wrap raw provider name strings with optimised CUDA / CoreML options.

    Providers that are already ``(name, options_dict)`` tuples are passed
    through unchanged.  Non-CUDA providers are left as bare strings.
    """
    if providers is None:
        providers = modules.globals.execution_providers

    config = []
    for p in providers:
        if isinstance(p, tuple):
            # Already configured – pass through
            config.append(p)
        elif p == "CUDAExecutionProvider":
            # Use bare provider — ONNX Runtime's defaults are fastest on
            # modern GPUs (Blackwell/sm_120).  Custom options like
            # EXHAUSTIVE cudnn_conv_algo_search hurt performance on these
            # architectures.
            config.append(p)
        elif p == "CoreMLExecutionProvider" and IS_APPLE_SILICON:
            config.append((
                "CoreMLExecutionProvider",
                {
                    "ModelFormat": "MLProgram",
                    "MLComputeUnits": "ALL",
                    "AllowLowPrecisionAccumulationOnGPU": 1,
                },
            ))
        elif p == "OpenVINOExecutionProvider":
            # AUTO lets OpenVINO select the best device
            config.append(OPENVINO_PROVIDER_CONFIG)
        else:
            config.append(p)
    return config


def run_inference(session: onnxruntime.InferenceSession,
                  input_name: str,
                  input_tensor: "np.ndarray") -> "np.ndarray":
    """Run ONNX inference, using cached CUDA IO binding when available.

    Reuses preallocated ``OrtValue`` and ``io_binding`` buffers keyed by
    ``(id(session), input_tensor.shape)`` with a per-session lock, updating
    the device buffer via ``update_inplace``.  Falls back to ``session.run``
    for non-CUDA providers or if binding fails.
    """
    if "CUDAExecutionProvider" in session.get_providers():
        key = (id(session), tuple(input_tensor.shape))
        with _IO_BINDING_CACHE_LOCK:
            entry = _IO_BINDING_CACHE.get(key)
            if entry is None:
                entry = {
                    "lock": threading.Lock(),
                    "io_binding": None,
                    "ort_input": None,
                    "output_name": session.get_outputs()[0].name,
                }
                _IO_BINDING_CACHE[key] = entry

        with entry["lock"]:
            try:
                input_contig = np.ascontiguousarray(input_tensor)
                if entry["io_binding"] is None:
                    io_binding = session.io_binding()
                    ort_input = onnxruntime.OrtValue.ortvalue_from_numpy(
                        input_contig, "cuda", 0,
                    )
                    io_binding.bind_ortvalue_input(input_name, ort_input)
                    io_binding.bind_output(entry["output_name"], "cuda", 0)
                    entry["io_binding"] = io_binding
                    entry["ort_input"] = ort_input
                else:
                    entry["ort_input"].update_inplace(input_contig)

                entry["io_binding"].synchronize_inputs()
                session.run_with_iobinding(entry["io_binding"])
                return entry["io_binding"].get_outputs()[0].numpy()
            except Exception:
                entry["io_binding"] = None
                entry["ort_input"] = None

    return session.run(None, {input_name: input_tensor})[0]


def create_onnx_session(model_path: str) -> onnxruntime.InferenceSession:
    """Create an ONNX Runtime session with optimised provider config.

    On Apple Silicon, applies CoreML graph optimizations (Pad decomposition,
    Shape/Gather folding, Split decomposition) to reduce CPU↔ANE partition
    boundaries.
    """
    if IS_APPLE_SILICON:
        from modules.onnx_optimize import optimize_for_coreml
        # Infer input shape from the model for Shape/Gather folding
        try:
            import onnx
            m = onnx.load(model_path)
            inp = m.graph.input[0]
            dims = inp.type.tensor_type.shape.dim
            shape = tuple(d.dim_value for d in dims if d.dim_value > 0)
            input_shape = shape if len(shape) == 4 else None
        except Exception:
            input_shape = None
        model_path = optimize_for_coreml(model_path, input_shape=input_shape)

    providers = build_provider_config()
    session_options = onnxruntime.SessionOptions()
    session_options.graph_optimization_level = (
        onnxruntime.GraphOptimizationLevel.ORT_ENABLE_ALL
    )
    session = onnxruntime.InferenceSession(
        model_path, sess_options=session_options, providers=providers,
    )
    return session


def warmup_session(session: onnxruntime.InferenceSession) -> None:
    """Run a dummy inference pass to trigger JIT / compile caching."""
    try:
        input_feed = {
            inp.name: np.zeros(
                [d if isinstance(d, int) and d > 0 else 1 for d in inp.shape],
                dtype=np.float32,
            )
            for inp in session.get_inputs()
        }
        session.run(None, input_feed)
    except Exception as e:
        print(f"ONNX enhancer warmup skipped (non-fatal): {e}")


def preprocess_face(face_img: np.ndarray, input_size: int) -> np.ndarray:
    """Resize, normalize, and convert a BGR face crop to ONNX input blob.

    GPEN-BFR expects [1, 3, H, W] float32 in RGB, normalized to [-1, 1].
    """
    if face_img.shape[0] != input_size or face_img.shape[1] != input_size:
        face_img = cv2.resize(face_img, (input_size, input_size), interpolation=cv2.INTER_LINEAR)
    rgb = face_img[:, :, ::-1]  # zero-copy BGR -> RGB view
    chw = np.transpose(rgb, (2, 0, 1)).astype(np.float32)
    chw *= (1.0 / 127.5)
    chw -= 1.0
    return np.ascontiguousarray(chw[np.newaxis, ...])


def postprocess_face(output: np.ndarray) -> np.ndarray:
    """Convert ONNX output [1, 3, H, W] float32 back to BGR uint8 image."""
    face = (output[0] + 1.0) * 127.5
    np.clip(face, 0, 255, out=face)
    face = face.astype(np.uint8).transpose(1, 2, 0)
    return np.ascontiguousarray(face[:, :, ::-1])


def _get_enhancer_mask(input_size: int) -> np.ndarray:
    """Return a cached smooth super-ellipse feathered uint8 alpha mask."""
    with _ENHANCER_MASK_LOCK:
        cached = _ENHANCER_MASK_CACHE.get(input_size)
        if cached is not None:
            return cached

    y, x = np.ogrid[:input_size, :input_size]
    cx = (input_size - 1) * 0.5
    cy = (input_size - 1) * 0.5
    rx = max(1.0, input_size * 0.43)
    ry = max(1.0, input_size * 0.45)
    norm_r4 = ((x - cx) / rx) ** 4 + ((y - cy) / ry) ** 4
    mask_f = (norm_r4 <= 1.0).astype(np.float32)
    k = max(3, int(input_size * 0.08) | 1)
    mask_f = cv2.GaussianBlur(mask_f, (k, k), 0)
    mask_u8 = np.clip(mask_f * 255.0, 0, 255).astype(np.uint8)

    with _ENHANCER_MASK_LOCK:
        _ENHANCER_MASK_CACHE[input_size] = mask_u8
    return mask_u8


def _get_face_affine(face: Any, input_size: int):
    """Compute affine transform to align a face to GPEN input space.

    Returns (M, inv_M) — forward and inverse affine matrices.
    """
    template = np.array([
        [0.31556875, 0.4615741],
        [0.68262291, 0.4615741],
        [0.50009375, 0.6405054],
        [0.34947187, 0.8246919],
        [0.65343645, 0.8246919],
    ], dtype=np.float32) * input_size

    landmarks = None
    if hasattr(face, "kps") and face.kps is not None:
        landmarks = face.kps.astype(np.float32)
    elif hasattr(face, "landmark_2d_106") and face.landmark_2d_106 is not None:
        lm106 = face.landmark_2d_106
        landmarks = np.array([
            lm106[38],  # left eye
            lm106[88],  # right eye
            lm106[86],  # nose tip
            lm106[52],  # left mouth
            lm106[61],  # right mouth
        ], dtype=np.float32)

    if landmarks is None or len(landmarks) < 5:
        return None, None

    M = cv2.estimateAffinePartial2D(landmarks, template, method=cv2.LMEDS)[0]
    if M is None:
        return None, None
    inv_M = cv2.invertAffineTransform(M)
    return M, inv_M


def enhance_face_onnx(
    frame: np.ndarray,
    face: Any,
    session: onnxruntime.InferenceSession,
    input_size: int,
) -> np.ndarray:
    """Enhance a single face in the frame using an ONNX face restoration model."""
    M, inv_M = _get_face_affine(face, input_size)
    if M is None:
        return frame

    face_crop = cv2.warpAffine(
        frame, M, (input_size, input_size),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
    )

    blob = preprocess_face(face_crop, input_size)
    with THREAD_SEMAPHORE:
        input_name = session.get_inputs()[0].name
        output = run_inference(session, input_name, blob)
    enhanced = postprocess_face(output)

    mask_u8 = _get_enhancer_mask(input_size)

    h, w = frame.shape[:2]
    corners = np.array(
        [[0, 0], [input_size, 0], [input_size, input_size], [0, input_size]],
        dtype=np.float32,
    )
    transformed = (inv_M[:, :2] @ corners.T).T + inv_M[:, 2]
    x1 = max(0, int(np.floor(transformed[:, 0].min())))
    x2 = min(w, int(np.ceil(transformed[:, 0].max())))
    y1 = max(0, int(np.floor(transformed[:, 1].min())))
    y2 = min(h, int(np.ceil(transformed[:, 1].max())))
    if x1 >= x2 or y1 >= y2:
        return frame

    pad = 2
    x1p, x2p = max(0, x1 - pad), min(w, x2 + pad)
    y1p, y2p = max(0, y1 - pad), min(h, y2 + pad)
    crop_w, crop_h = x2p - x1p, y2p - y1p
    if crop_w <= 0 or crop_h <= 0:
        return frame

    inv_crop = inv_M.copy()
    inv_crop[0, 2] -= x1p
    inv_crop[1, 2] -= y1p

    interp_flag = cv2.INTER_CUBIC if crop_w > input_size * 1.15 else cv2.INTER_LINEAR
    warped_enhanced = cv2.warpAffine(
        enhanced, inv_crop, (crop_w, crop_h),
        flags=interp_flag, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0),
    )
    warped_mask = cv2.warpAffine(
        mask_u8, inv_crop, (crop_w, crop_h),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    )

    target_crop = frame[y1p:y2p, x1p:x2p]
    alpha_3c = cv2.merge([warped_mask, warped_mask, warped_mask])
    inv_alpha = 255 - alpha_3c
    a_enh = cv2.multiply(warped_enhanced, alpha_3c, scale=1.0 / 255.0)
    a_tgt = cv2.multiply(target_crop, inv_alpha, scale=1.0 / 255.0)
    frame[y1p:y2p, x1p:x2p] = cv2.add(a_enh, a_tgt)
    return frame
