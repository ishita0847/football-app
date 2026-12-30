"""Automated tests for Stage 3A player face enrollment pipeline."""

from pathlib import Path
import sys
import tempfile
import unittest
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from recognition import (  # noqa: E402
    EnrolledIdentityRecord,
    EnrollmentConfig,
    PlayerEnrollmentPipeline,
    QualityConfig,
    STATUS_EMBEDDING_FAILED,
    STATUS_ENROLLMENT_READY,
    STATUS_FACE_QUALITY_FAILED,
    STATUS_INVALID_IMAGE,
    STATUS_MULTIPLE_FACES_DETECTED,
    STATUS_NO_FACE_DETECTED,
    assess_face_quality,
    find_duplicate_candidates,
)

SELECTED_DIR = ROOT / "datasets" / "annotations" / "revised_tight_face" / "selected_images"
SAMPLE_DIR = ROOT / "datasets" / "sample"
PORTRAIT_1 = SELECTED_DIR / "55_Sports_Coach_Trainer_sportcoaching_55_69.jpg"
PORTRAIT_2 = SELECTED_DIR / "55_Sports_Coach_Trainer_sportcoaching_55_527.jpg"
MULTI_FACE_IMG = SELECTED_DIR / "55_Sports_Coach_Trainer_sportcoaching_55_587.jpg"
FALLBACK_SAMPLE_IMG = SAMPLE_DIR / "55_Sports_Coach_Trainer_sportcoaching_55_374.jpg"


def _make_yunet_row(x: float, y: float, w: float, h: float, conf: float = 0.96) -> np.ndarray:
    row = np.zeros((15,), dtype=np.float32)
    row[0], row[1], row[2], row[3], row[14] = x, y, w, h, conf
    # Symmetrical frontal landmarks centered inside box
    row[4], row[5] = x + 0.30 * w, y + 0.38 * h
    row[6], row[7] = x + 0.70 * w, y + 0.38 * h
    row[8], row[9] = x + 0.50 * w, y + 0.55 * h
    row[10], row[11] = x + 0.34 * w, y + 0.76 * h
    row[12], row[13] = x + 0.66 * w, y + 0.76 * h
    return row


def _make_sharp_textured_bgr(w: int = 320, h: int = 320, mean_val: int = 128) -> np.ndarray:
    rng = np.random.default_rng(42)
    noise = rng.integers(-40, 41, size=(h, w, 3), dtype=np.int16)
    img = np.clip(mean_val + noise, 0, 255).astype(np.uint8)
    # Add high-frequency checkerboard pattern to ensure sharp Laplacian response
    img[::2, ::2] = np.clip(mean_val + 45, 0, 255)
    return img


class _StaticDetector:
    def __init__(self, faces: np.ndarray | None) -> None:
        self._faces = faces
        self.calls = 0
        self.last_input_size = None

    def setInputSize(self, sz) -> None:
        self.last_input_size = sz

    def detect(self, image: np.ndarray):
        self.calls += 1
        return (0 if self._faces is None else len(self._faces)), self._faces


class _MockRecognizer:
    def __init__(self, feature_vec: np.ndarray, align_bad: bool = False) -> None:
        self._feature_vec = feature_vec
        self._align_bad = align_bad

    def alignCrop(self, image: np.ndarray, face: np.ndarray) -> np.ndarray | None:
        if self._align_bad:
            return np.zeros((64, 64, 3), dtype=np.uint8)
        return np.full((112, 112, 3), 120, dtype=np.uint8)

    def feature(self, aligned: np.ndarray) -> np.ndarray:
        return self._feature_vec


class TestStage3AEnrollmentPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.real_pipeline = PlayerEnrollmentPipeline()

    def test_01_valid_single_face_image_and_128d_normalized_embedding(self) -> None:
        if not PORTRAIT_1.exists():
            self.skipTest(f"Missing portrait fixture: {PORTRAIT_1}")

        res = self.real_pipeline.enroll_from_path(PORTRAIT_1)
        self.assertEqual(res.status, STATUS_ENROLLMENT_READY)
        self.assertEqual(res.reason_code, "ok")
        self.assertEqual(res.face_count, 1)
        self.assertFalse(res.used_fallback)
        self.assertIsNotNone(res.detection_confidence)
        self.assertGreaterEqual(res.detection_confidence, 0.90)
        self.assertIsNotNone(res.face_quality)
        self.assertTrue(res.face_quality.passed)
        self.assertEqual(res.embedding_dimension, 128)
        self.assertIsNotNone(res.embedding)
        self.assertEqual(res.embedding.shape, (128,))
        self.assertEqual(res.embedding.dtype, np.float32)
        self.assertTrue(np.isfinite(res.embedding).all())
        self.assertAlmostEqual(float(np.linalg.norm(res.embedding)), 1.0, places=5)

        # Verify public serialization and repr never expose raw embeddings
        pub = res.to_public_dict()
        self.assertNotIn("embedding", pub)
        self.assertEqual(pub["embedding_dimension"], 128)
        self.assertNotIn("[0.", repr(res))

        # Verify bytes enrollment & 4-channel BGRA PNG handling
        img_bgr = cv2.imread(str(PORTRAIT_1))
        img_bgra = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2BGRA)
        ok, png_buf = cv2.imencode(".png", img_bgra)
        self.assertTrue(ok)
        res_bytes = self.real_pipeline.enroll_from_bytes(png_buf.tobytes(), filename="portrait.png")
        self.assertEqual(res_bytes.status, STATUS_ENROLLMENT_READY)
        self.assertEqual(res_bytes.embedding_dimension, 128)

    def test_02_empty_image_rejected_without_embedding(self) -> None:
        for res in (
            self.real_pipeline.enroll_from_bytes(b""),
            self.real_pipeline.enroll_image(np.array([], dtype=np.uint8)),
            self.real_pipeline.enroll_image(None),
        ):
            self.assertEqual(res.status, STATUS_INVALID_IMAGE)
            self.assertIsNone(res.embedding)
            self.assertIsNone(res.embedding_dimension)

    def test_03_corrupted_image_rejected_gracefully(self) -> None:
        # Valid JPEG SOI header followed by corrupted garbage payload
        corrupt_jpg = b"\xff\xd8\xff\xe0\x00\x10JFIF_corrupted_payload_bytes"
        res_bytes = self.real_pipeline.enroll_from_bytes(corrupt_jpg, filename="corrupt.jpg")
        self.assertEqual(res_bytes.status, STATUS_INVALID_IMAGE)
        self.assertEqual(res_bytes.reason_code, "corrupted_or_unreadable_image")
        self.assertIsNone(res_bytes.embedding)

        with tempfile.TemporaryDirectory() as tmp:
            bad_file = Path(tmp) / "broken.png"
            bad_file.write_bytes(b"\x89PNG\r\n\x1a\nbroken_png_data")
            res_path = self.real_pipeline.enroll_from_path(bad_file)
            self.assertEqual(res_path.status, STATUS_INVALID_IMAGE)
            self.assertIsNone(res_path.embedding)

    def test_04_unsupported_formats_channels_and_oversized_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            txt_path = Path(tmp) / "notes.txt"
            txt_path.write_text("not an image", encoding="utf-8")
            res_txt = self.real_pipeline.enroll_from_path(txt_path)
            self.assertEqual(res_txt.status, STATUS_INVALID_IMAGE)
            self.assertEqual(res_txt.reason_code, "unsupported_format")
            self.assertIsNone(res_txt.embedding)

        res_bytes = self.real_pipeline.enroll_from_bytes(b"GIF89a......", filename="anim.gif")
        self.assertEqual(res_bytes.status, STATUS_INVALID_IMAGE)
        self.assertEqual(res_bytes.reason_code, "unsupported_format")
        self.assertIsNone(res_bytes.embedding)

        # Unsupported channels: 1-channel grayscale & 2-channel array & float dtype
        gray = np.full((128, 128), 120, dtype=np.uint8)
        two_ch = np.full((128, 128, 2), 120, dtype=np.uint8)
        float_img = np.full((128, 128, 3), 0.5, dtype=np.float32)
        for bad_arr, expected_code in (
            (gray, "unsupported_channel_count"),
            (two_ch, "unsupported_channel_count"),
            (float_img, "unsupported_image_dtype"),
        ):
            r = self.real_pipeline.enroll_image(bad_arr)
            self.assertEqual(r.status, STATUS_INVALID_IMAGE)
            self.assertEqual(r.reason_code, expected_code)
            self.assertIsNone(r.embedding)

        # Oversized byte limit & dimension limit guards
        small_cfg = EnrollmentConfig(max_file_bytes=100, max_image_width=256, max_image_height=256)
        small_pipe = PlayerEnrollmentPipeline(config=small_cfg, detector=_StaticDetector(None))
        self.assertEqual(small_pipe.enroll_from_bytes(b"x" * 101).reason_code, "image_too_large")
        self.assertEqual(
            small_pipe.enroll_image(np.zeros((300, 300, 3), dtype=np.uint8)).reason_code,
            "image_too_large",
        )

    def test_05_no_face_image_returns_no_face_detected_and_no_embedding(self) -> None:
        blank = np.full((240, 240, 3), 128, dtype=np.uint8)
        res = self.real_pipeline.enroll_image(blank)
        self.assertEqual(res.status, STATUS_NO_FACE_DETECTED)
        self.assertEqual(res.reason_code, "no_face_detected")
        self.assertEqual(res.face_count, 0)
        self.assertTrue(res.used_fallback)
        self.assertIsNone(res.embedding)
        self.assertIsNone(res.embedding_dimension)

    def test_06_multiple_face_image_rejected_without_auto_selection(self) -> None:
        if not MULTI_FACE_IMG.exists():
            self.skipTest(f"Missing multi-face fixture: {MULTI_FACE_IMG}")

        res = self.real_pipeline.enroll_from_path(MULTI_FACE_IMG)
        self.assertEqual(res.status, STATUS_MULTIPLE_FACES_DETECTED)
        self.assertEqual(res.reason_code, "multiple_faces_detected")
        self.assertGreater(res.face_count, 1)
        self.assertIsNone(res.embedding)
        self.assertIsNone(res.embedding_dimension)

    def test_07_poor_quality_faces_fail_with_clear_reason_codes(self) -> None:
        sharp_img = _make_sharp_textured_bgr(320, 320, mean_val=128)
        good_row = _make_yunet_row(80, 60, 140, 180)
        self.assertTrue(assess_face_quality(sharp_img, good_row).passed)

        # 1. Blurry face
        blurry_img = np.full((320, 320, 3), 128, dtype=np.uint8)
        pipe_blur = PlayerEnrollmentPipeline(
            detector=_StaticDetector(np.array([good_row])),
            recognizer=_MockRecognizer(np.ones((1, 128), dtype=np.float32)),
        )
        res_blur = pipe_blur.enroll_image(blurry_img)
        self.assertEqual(res_blur.status, STATUS_FACE_QUALITY_FAILED)
        self.assertEqual(res_blur.reason_code, "low_face_contrast")
        self.assertIsNone(res_blur.embedding)

        # Low Laplacian variance with high contrast (smooth out-of-focus gradient)
        smooth_grad = np.full((320, 320, 3), 80, dtype=np.uint8)
        smooth_grad[:, 150:] = 175
        blurred_grad = cv2.GaussianBlur(smooth_grad, (31, 31), 10.0)
        q_blur = assess_face_quality(blurred_grad, good_row)
        self.assertFalse(q_blur.passed)
        self.assertEqual(q_blur.reason_code, "face_too_blurry")

        # 2. Too dark
        dark_img = _make_sharp_textured_bgr(320, 320, mean_val=20)
        q_dark = assess_face_quality(dark_img, good_row)
        self.assertFalse(q_dark.passed)
        self.assertEqual(q_dark.reason_code, "face_too_dark")

        # 3. Too small
        small_row = _make_yunet_row(100, 100, 40, 50)
        q_small = assess_face_quality(sharp_img, small_row)
        self.assertFalse(q_small.passed)
        self.assertEqual(q_small.reason_code, "face_too_small")

        # 4. Excessive roll
        tilted_row = good_row.copy()
        tilted_row[4], tilted_row[5] = 110.0, 95.0
        tilted_row[6], tilted_row[7] = 190.0, 165.0  # >40 deg tilt
        q_roll = assess_face_quality(sharp_img, tilted_row)
        self.assertFalse(q_roll.passed)
        self.assertEqual(q_roll.reason_code, "excessive_head_roll")

        # 5. Severe yaw/profile asymmetry
        yaw_row = good_row.copy()
        yaw_row[8] = yaw_row[4] + 1.0  # Nose right on top of one eye
        q_yaw = assess_face_quality(sharp_img, yaw_row)
        self.assertFalse(q_yaw.passed)
        self.assertEqual(q_yaw.reason_code, "excessive_head_yaw_or_profile")

        # 6. Partially out of bounds
        edge_row = _make_yunet_row(260, 80, 120, 150)
        q_edge = assess_face_quality(sharp_img, edge_row)
        self.assertFalse(q_edge.passed)
        self.assertEqual(q_edge.reason_code, "face_partially_out_of_bounds")

    def test_08_09_10_11_12_embedding_validation_and_non_mutation(self) -> None:
        img = _make_sharp_textured_bgr(320, 320, mean_val=128)
        row = _make_yunet_row(80, 60, 140, 180)

        # Bad alignment crop -> embedding_failed + None
        pipe_bad_align = PlayerEnrollmentPipeline(
            detector=_StaticDetector(np.array([row])),
            recognizer=_MockRecognizer(np.ones((1, 128), dtype=np.float32), align_bad=True),
        )
        r_align = pipe_bad_align.enroll_image(img)
        self.assertEqual(r_align.status, STATUS_EMBEDDING_FAILED)
        self.assertEqual(r_align.reason_code, "alignment_failed")
        self.assertIsNone(r_align.embedding)

        # Invalid embedding shape, NaN, Inf, Zero-norm
        for bad_vec in (
            np.ones((1, 64), dtype=np.float32),
            np.full((1, 128), np.nan, dtype=np.float32),
            np.full((1, 128), np.inf, dtype=np.float32),
            np.zeros((1, 128), dtype=np.float32),
        ):
            pipe_bad_emb = PlayerEnrollmentPipeline(
                detector=_StaticDetector(np.array([row])),
                recognizer=_MockRecognizer(bad_vec),
            )
            res = pipe_bad_emb.enroll_image(img)
            self.assertEqual(res.status, STATUS_EMBEDDING_FAILED)
            self.assertEqual(res.reason_code, "invalid_embedding")
            self.assertIsNone(res.embedding)
            self.assertIsNone(res.embedding_dimension)

        # Unnormalized raw feature vector must NOT be mutated in place
        raw = np.arange(1, 129, dtype=np.float32).reshape(1, 128)
        raw_snapshot = raw.copy()
        pipe_ok = PlayerEnrollmentPipeline(
            detector=_StaticDetector(np.array([row])),
            recognizer=_MockRecognizer(raw),
        )
        res_ok = pipe_ok.enroll_image(img)
        self.assertEqual(res_ok.status, STATUS_ENROLLMENT_READY)
        self.assertTrue(np.array_equal(raw, raw_snapshot))
        self.assertAlmostEqual(float(np.linalg.norm(res_ok.embedding)), 1.0, places=5)

    def test_13_conditional_fallback_behavior(self) -> None:
        img = _make_sharp_textured_bgr(320, 320, mean_val=128)
        # In 50%-resized image (160x160), face box at (40,30,70,90) scales back to (80,60,140,180)
        fb_row = _make_yunet_row(40, 30, 70, 90, conf=0.93)
        det_primary = _StaticDetector(None)
        det_fb = _StaticDetector(np.array([fb_row]))
        raw = np.ones((1, 128), dtype=np.float32)

        pipe = PlayerEnrollmentPipeline(
            detector=det_primary,
            fallback_detector=det_fb,
            recognizer=_MockRecognizer(raw),
        )
        res = pipe.enroll_image(img)
        self.assertEqual(det_primary.calls, 1)
        self.assertEqual(det_fb.calls, 1)
        self.assertEqual(det_fb.last_input_size, (160, 160))
        self.assertTrue(res.used_fallback)
        self.assertEqual(res.status, STATUS_ENROLLMENT_READY)
        self.assertAlmostEqual(res.face_quality.bbox_width_px, 140.0, places=3)

        # Also check real benchmark fallback image triggers fallback cleanly on live ONNX models
        if FALLBACK_SAMPLE_IMG.exists():
            res_real_fb = self.real_pipeline.enroll_from_path(FALLBACK_SAMPLE_IMG)
            self.assertTrue(res_real_fb.used_fallback)
            self.assertGreaterEqual(res_real_fb.face_count, 1)

    def test_14_duplicate_comparison_utility_and_non_mutation(self) -> None:
        cand_raw = np.zeros((128,), dtype=np.float32)
        cand_raw[0] = 3.0
        cand_snap = cand_raw.copy()

        rec_a_vec = np.zeros((128,), dtype=np.float32)
        rec_a_vec[0] = 5.0
        rec_a_snap = rec_a_vec.copy()

        rec_b_vec = np.zeros((128,), dtype=np.float32)
        rec_b_vec[0] = 2.0
        rec_b_vec[1] = 2.0

        rec_c_vec = np.zeros((128,), dtype=np.float32)
        rec_c_vec[2] = 4.0

        records = [
            EnrolledIdentityRecord("player_c", rec_c_vec, label="C"),
            EnrolledIdentityRecord("player_b", rec_b_vec, label="B"),
            EnrolledIdentityRecord("player_a", rec_a_vec, label="A"),
        ]
        self.assertIn("redacted", repr(records[0]))

        dup_res = find_duplicate_candidates(cand_raw, records, top_k=2)
        self.assertEqual(dup_res.compared_count, 3)
        self.assertEqual(dup_res.decision_mode, "review_only_uncalibrated")
        self.assertEqual(len(dup_res.candidates), 2)
        self.assertEqual(dup_res.candidates[0].identity_id, "player_a")
        self.assertAlmostEqual(dup_res.candidates[0].cosine_similarity, 1.0, places=5)
        self.assertEqual(dup_res.candidates[1].identity_id, "player_b")
        self.assertAlmostEqual(dup_res.candidates[1].cosine_similarity, np.sqrt(0.5), places=5)

        # Ensure zero in-place mutation of input embeddings
        self.assertTrue(np.array_equal(cand_raw, cand_snap))
        self.assertTrue(np.array_equal(rec_a_vec, rec_a_snap))


if __name__ == "__main__":
    unittest.main()
