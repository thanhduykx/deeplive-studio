import types
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

import modules.globals
import modules.processors.frame.core as fp_core
import modules.processors.frame._onnx_enhancer as onnx_enhancer
import modules.processors.frame.face_enhancer as face_enhancer
import modules.processors.frame.face_enhancer_gpen256 as gpen256
import modules.processors.frame.face_enhancer_gpen512 as gpen512
import modules.processors.frame.face_swapper as face_swapper


def _make_landmarks(cx: float, cy: float, scale: float = 1.0) -> np.ndarray:
    base = np.array(
        [
            [-20.0, -15.0],
            [20.0, -15.0],
            [0.0, 5.0],
            [-15.0, 25.0],
            [15.0, 25.0],
        ],
        dtype=np.float32,
    )
    return base * scale + np.array([cx, cy], dtype=np.float32)


class FrameCoreOrderingTests(unittest.TestCase):
    def setUp(self):
        self._orig_modules = list(fp_core.FRAME_PROCESSORS_MODULES)
        self._orig_fp = list(modules.globals.frame_processors)
        self._orig_ui = dict(modules.globals.fp_ui)
        fp_core.FRAME_PROCESSORS_MODULES.clear()

    def tearDown(self):
        fp_core.FRAME_PROCESSORS_MODULES[:] = self._orig_modules
        modules.globals.frame_processors[:] = self._orig_fp
        modules.globals.fp_ui.clear()
        modules.globals.fp_ui.update(self._orig_ui)

    def _dummy_mod(self, short_name: str) -> types.ModuleType:
        m = types.ModuleType(f"modules.processors.frame.{short_name}")
        for attr in fp_core.FRAME_PROCESSORS_INTERFACE:
            setattr(m, attr, lambda *a, **kw: None)
        return m

    def test_canonical_ordering_and_snapshot(self):
        dummy_map = {
            name: self._dummy_mod(name)
            for name in ("face_swapper", "face_enhancer", "face_enhancer_gpen256", "face_enhancer_gpen512")
        }
        modules.globals.fp_ui.update({
            "face_enhancer": True,
            "face_enhancer_gpen256": False,
            "face_enhancer_gpen512": False,
        })

        with patch.object(fp_core, "load_frame_processor_module", side_effect=lambda n: dummy_map[n]):
            result = fp_core.get_frame_processors_modules(["face_enhancer", "face_swapper"])
            names = [m.__name__.split(".")[-1] for m in result]
            self.assertEqual(names, ["face_swapper", "face_enhancer"])

            # Returned list must be a snapshot, not the internal list
            result.clear()
            self.assertEqual(len(fp_core.FRAME_PROCESSORS_MODULES), 2)

            # Toggling GPEN512 on via UI still keeps face_swapper first
            modules.globals.fp_ui["face_enhancer_gpen512"] = True
            fp_core.set_frame_processors_modules_from_ui(["face_enhancer", "face_swapper"])
            ordered = [m.__name__.split(".")[-1] for m in fp_core.FRAME_PROCESSORS_MODULES]
            self.assertEqual(ordered[0], "face_swapper")
            self.assertIn("face_enhancer_gpen512", ordered)


class OnnxEnhancerOptimizationTests(unittest.TestCase):
    def test_cached_super_ellipse_mask(self):
        m1 = onnx_enhancer._get_enhancer_mask(256)
        m2 = onnx_enhancer._get_enhancer_mask(256)
        self.assertIs(m1, m2)
        self.assertEqual(m1.dtype, np.uint8)
        self.assertEqual(m1.shape, (256, 256))
        self.assertEqual(m1[0, 0], 0)
        self.assertEqual(m1[128, 128], 255)

    def test_preprocess_postprocess_roundtrip(self):
        rng = np.random.default_rng(42)
        bgr = rng.integers(0, 256, size=(128, 128, 3), dtype=np.uint8)
        blob = onnx_enhancer.preprocess_face(bgr, 128)
        self.assertEqual(blob.shape, (1, 3, 128, 128))
        self.assertEqual(blob.dtype, np.float32)
        self.assertGreaterEqual(blob.min(), -1.001)
        self.assertLessEqual(blob.max(), 1.001)
        reconstructed = onnx_enhancer.postprocess_face(blob.copy())
        self.assertEqual(reconstructed.shape, (128, 128, 3))
        self.assertEqual(reconstructed.dtype, np.uint8)
        self.assertLessEqual(np.max(np.abs(reconstructed.astype(int) - bgr.astype(int))), 1)

    def test_enhance_face_onnx_roi_paste_back_preserves_outside(self):
        frame = np.full((300, 300, 3), 40, dtype=np.uint8)
        face = SimpleNamespace(kps=_make_landmarks(150.0, 150.0, scale=1.0))

        mock_session = MagicMock()
        mock_session.get_providers.return_value = ["CPUExecutionProvider"]
        mock_session.get_inputs.return_value = [SimpleNamespace(name="input")]
        # Output constant bright face (+0.5 -> ~191)
        mock_session.run.return_value = [np.full((1, 3, 128, 128), 0.5, dtype=np.float32)]

        out = onnx_enhancer.enhance_face_onnx(frame, face, mock_session, 128)
        # Outside the face ROI (top-left corner) must remain untouched
        self.assertTrue(np.all(out[:20, :20] == 40))
        # Center of face should be brighter than 40
        self.assertGreater(int(out[150, 150, 0]), 100)

    def test_cuda_iobinding_cache_and_fallback(self):
        mock_ort_input = MagicMock()
        mock_output_val = MagicMock()
        mock_output_val.numpy.return_value = np.zeros((1, 3, 64, 64), dtype=np.float32)

        mock_binding = MagicMock()
        mock_binding.get_outputs.return_value = [mock_output_val]

        mock_session = MagicMock()
        mock_session.get_providers.return_value = ["CUDAExecutionProvider"]
        mock_session.get_outputs.return_value = [SimpleNamespace(name="out")]
        mock_session.io_binding.return_value = mock_binding

        tensor1 = np.zeros((1, 3, 64, 64), dtype=np.float32)
        tensor2 = np.ones((1, 3, 64, 64), dtype=np.float32)

        key = (id(mock_session), tensor1.shape)
        onnx_enhancer._IO_BINDING_CACHE.pop(key, None)

        with patch.object(onnx_enhancer.onnxruntime.OrtValue, "ortvalue_from_numpy", return_value=mock_ort_input) as mock_from_np:
            onnx_enhancer.run_inference(mock_session, "in", tensor1)
            onnx_enhancer.run_inference(mock_session, "in", tensor2)

        self.assertEqual(mock_from_np.call_count, 1)
        self.assertEqual(mock_ort_input.update_inplace.call_count, 1)
        self.assertEqual(mock_session.run_with_iobinding.call_count, 2)

        # Fallback to session.run when io_binding raises
        mock_session.run_with_iobinding.side_effect = RuntimeError("cuda fail")
        mock_session.run.return_value = [np.full((1, 3, 64, 64), 0.25, dtype=np.float32)]
        res = onnx_enhancer.run_inference(mock_session, "in", tensor2)
        self.assertEqual(mock_session.run.call_count, 1)
        self.assertTrue(np.allclose(res, 0.25))
        onnx_enhancer._IO_BINDING_CACHE.pop(key, None)


class FaceEnhancerLiveCacheAndManyFacesTests(unittest.TestCase):
    def setUp(self):
        self._orig_many = modules.globals.many_faces
        modules.globals.many_faces = False
        face_enhancer._enh_live_cache.update({
            "enhanced_bgr": None,
            "affine_matrix": None,
            "align_size": 0,
            "eye_center": None,
            "frame_count": 0,
        })

    def tearDown(self):
        modules.globals.many_faces = self._orig_many

    def test_live_cache_tracks_current_landmarks_and_invalidates_on_jump(self):
        mock_session = MagicMock()
        mock_session.get_inputs.return_value = [SimpleNamespace(name="input", shape=[1, 3, 128, 128])]

        # Frame 1: face at (100, 100) -> runs inference (enhanced_bgr is None)
        # Frame 2: face moves slightly to (140, 140) -> skipped inference, pastes at (140, 140)
        # Frame 3: face jumps to (400, 400) (> 1.5 * iod) -> invalidates cache & runs inference!
        call_count = 0

        def fake_run_inf(sess, name, inp):
            nonlocal call_count
            call_count += 1
            val = 0.8 if call_count == 1 else -0.5
            return np.full((1, 3, 128, 128), val, dtype=np.float32)

        with patch.object(face_enhancer, "get_face_enhancer", return_value=mock_session), \
             patch.object(onnx_enhancer, "run_inference", side_effect=fake_run_inf):
            # Start at frame_count=1 so frame 1 is count=2 (runs inference),
            # frame 2 is count=3 (skips inference), frame 3 jumps (>1.5*iod) and runs inference.
            face_enhancer._enh_live_cache["frame_count"] = 1
            f1 = np.full((500, 500, 3), 50, dtype=np.uint8)
            face1 = SimpleNamespace(kps=_make_landmarks(100.0, 100.0))
            out1 = face_enhancer.enhance_face(f1, detected_faces=[face1])
            self.assertEqual(call_count, 1)
            self.assertGreater(int(out1[100, 100, 0]), 150)

            # Frame 2: moved to (140, 140) (eye_center shift = 56.5 <= 1.5 * 40 = 60)
            f2 = np.full((500, 500, 3), 50, dtype=np.uint8)
            face2 = SimpleNamespace(kps=_make_landmarks(140.0, 140.0))
            out2 = face_enhancer.enhance_face(f2, detected_faces=[face2])
            self.assertEqual(call_count, 1)  # skipped inference
            # Must paste at NEW position (140, 140), NOT ghost at old (100, 100)
            self.assertGreater(int(out2[140, 140, 0]), 150)
            self.assertEqual(int(out2[60, 60, 0]), 50)

            # Frame 3: large jump to (400, 400) -> invalidates cache and runs inference
            f3 = np.full((500, 500, 3), 50, dtype=np.uint8)
            face3 = SimpleNamespace(kps=_make_landmarks(400.0, 400.0))
            out3 = face_enhancer.enhance_face(f3, detected_faces=[face3])
            self.assertEqual(call_count, 2)

    def test_gpen256_and_gpen512_many_faces_and_v2_signature(self):
        modules.globals.many_faces = True
        faces = [SimpleNamespace(id=1), SimpleNamespace(id=2)]
        frame = np.zeros((100, 100, 3), dtype=np.uint8)

        for mod in (gpen256, gpen512):
            seen = []
            with patch.object(mod, "enhance_face", side_effect=lambda fr, fc: (seen.append(fc.id), fr)[1]):
                mod.process_frame_v2(frame, detected_faces=faces)
                self.assertEqual(seen, [1, 2])


class FaceSwapperOptimizationAndColorTests(unittest.TestCase):
    def test_color_correction_default_is_false(self):
        self.assertFalse(modules.globals.color_correction)

    def test_latent_cache_avoids_recomputing_dot(self):
        emb = np.ones(512, dtype=np.float32)
        emb /= np.linalg.norm(emb)
        source_face = SimpleNamespace(normed_embedding=emb)

        emap = np.eye(512, dtype=np.float32)
        swapper = SimpleNamespace(emap=emap)

        face_swapper._LATENT_CACHE.clear()
        l1 = face_swapper._get_projected_latent(swapper, source_face)
        with patch("numpy.dot", side_effect=AssertionError("should be cached")):
            l2 = face_swapper._get_projected_latent(swapper, source_face)
        self.assertIs(l1, l2)
        self.assertEqual(l1.shape, (1, 512))
        self.assertEqual(l1.dtype, np.float32)

    def test_match_face_color_lab_shifts_tone_and_respects_strength(self):
        # Dark blue-ish fake face, bright warm target
        fake = np.full((128, 128, 3), (120, 60, 40), dtype=np.uint8)
        target = np.full((128, 128, 3), (80, 140, 180), dtype=np.uint8)
        matched = face_swapper._match_face_color_lab(fake, target)
        self.assertEqual(matched.shape, fake.shape)
        self.assertEqual(matched.dtype, np.uint8)
        # Red channel should increase toward target, blue channel should decrease
        self.assertGreater(int(matched[64, 64, 2]), int(fake[64, 64, 2]))
        self.assertLess(int(matched[64, 64, 0]), int(fake[64, 64, 0]))

    def test_swap_aligned_face_applies_color_correction_only_when_enabled(self):
        orig_cc = modules.globals.color_correction
        try:
            emb = np.ones(512, dtype=np.float32)
            source_face = SimpleNamespace(normed_embedding=emb)
            mock_session = MagicMock()
            # Output constant dark face in RGB [0, 1]
            mock_session.run.return_value = [np.full((1, 3, 128, 128), 0.2, dtype=np.float32)]
            swapper = SimpleNamespace(
                input_std=255.0,
                input_size=(128, 128),
                input_mean=0.0,
                emap=np.eye(512, dtype=np.float32),
                input_names=["target", "source"],
                output_names=["output"],
                session=mock_session,
            )
            aimg = np.full((128, 128, 3), 200, dtype=np.uint8)

            modules.globals.color_correction = False
            out_off = face_swapper._swap_aligned_face(swapper, source_face, aimg)
            self.assertTrue(np.allclose(out_off, 51, atol=1))

            modules.globals.color_correction = True
            out_on = face_swapper._swap_aligned_face(swapper, source_face, aimg)
            self.assertGreater(int(out_on[64, 64, 0]), int(out_off[64, 64, 0]))
        finally:
            modules.globals.color_correction = orig_cc


if __name__ == "__main__":
    unittest.main()
