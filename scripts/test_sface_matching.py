"""Unit tests for safe SFace normalization, similarity metrics, and evaluation framework."""

from pathlib import Path
import csv
import math
import sys
import tempfile
import unittest
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.evaluate_sface_identity_matching import evaluate_identity_manifest  # noqa: E402
from scripts.sface_matching_utils import (  # noqa: E402
    ManifestSample,
    compute_roc_and_threshold_metrics,
    cosine_similarity,
    load_identity_manifest,
    normalize_embedding,
    normalized_l2_distance,
    raw_l2_distance,
    to_cv_feature,
    validate_split_isolation,
)

SFACE_PATH = ROOT / "models" / "face_recognition_sface_2021dec.onnx"
YUNET_PATH = ROOT / "models" / "face_detection_yunet_2023mar.onnx"
TEST_IMG_1 = ROOT / "datasets" / "annotations" / "revised_tight_face" / "selected_images" / "55_Sports_Coach_Trainer_sportcoaching_55_69.jpg"
TEST_IMG_2 = ROOT / "datasets" / "annotations" / "revised_tight_face" / "selected_images" / "55_Sports_Coach_Trainer_sportcoaching_55_527.jpg"


class TestEmbeddingNormalization(unittest.TestCase):
    def test_valid_1d_and_2d_normalization_and_immutability(self) -> None:
        raw_1d = np.arange(1, 129, dtype=np.float32) * 0.25
        orig_snapshot = raw_1d.copy()
        norm_1d = normalize_embedding(raw_1d)

        self.assertEqual(norm_1d.shape, (128,))
        self.assertEqual(norm_1d.dtype, np.float32)
        self.assertTrue(np.isfinite(norm_1d).all())
        self.assertAlmostEqual(float(np.linalg.norm(norm_1d)), 1.0, places=6)
        # Input remained unmutated and output is independent
        np.testing.assert_array_equal(raw_1d, orig_snapshot)
        norm_1d[0] = 999.0
        np.testing.assert_array_equal(raw_1d, orig_snapshot)

        raw_2d = raw_1d.reshape(1, 128).copy()
        norm_2d = normalize_embedding(raw_2d)
        self.assertEqual(norm_2d.shape, (128,))
        self.assertAlmostEqual(float(np.linalg.norm(norm_2d)), 1.0, places=6)

    def test_rejects_invalid_inputs(self) -> None:
        invalid_cases = [
            None,
            np.array([], dtype=np.float32),
            np.ones((127,), dtype=np.float32),
            np.ones((2, 128), dtype=np.float32),
            np.ones((1, 64), dtype=np.float32),
            np.zeros((1, 128), dtype=np.float32),
            np.full((128,), 1e-15, dtype=np.float64),
            np.array([np.nan] + [1.0] * 127, dtype=np.float32),
            np.array([np.inf] + [1.0] * 127, dtype=np.float32),
            np.array([-np.inf] + [1.0] * 127, dtype=np.float32),
            np.ones((128,), dtype=bool),
            np.array(["x"] * 128, dtype=object),
        ]
        for bad in invalid_cases:
            with self.assertRaises(ValueError):
                normalize_embedding(bad)


class TestSimilarityAndDistances(unittest.TestCase):
    def test_math_properties_symmetry_and_non_mutation(self) -> None:
        a = np.zeros((128,), dtype=np.float32)
        b = np.zeros((128,), dtype=np.float32)
        a[0] = 3.0
        b[1] = 4.0

        a_copy = a.copy()
        b_copy = b.copy()

        # Orthogonal vectors
        self.assertAlmostEqual(cosine_similarity(a, b), 0.0, places=6)
        self.assertAlmostEqual(cosine_similarity(b, a), 0.0, places=6)
        self.assertAlmostEqual(raw_l2_distance(a, b), 5.0, places=6)
        self.assertAlmostEqual(raw_l2_distance(b, a), 5.0, places=6)
        self.assertAlmostEqual(normalized_l2_distance(a, b), math.sqrt(2.0), places=6)
        self.assertAlmostEqual(normalized_l2_distance(b, a), math.sqrt(2.0), places=6)

        # Identical and scaled vectors
        scaled_a = a * 10.0
        self.assertAlmostEqual(cosine_similarity(a, a), 1.0, places=6)
        self.assertAlmostEqual(cosine_similarity(a, scaled_a), 1.0, places=6)
        self.assertAlmostEqual(normalized_l2_distance(a, scaled_a), 0.0, places=6)
        self.assertAlmostEqual(raw_l2_distance(a, scaled_a), 27.0, places=6)

        # Opposite vectors
        neg_a = -a
        self.assertAlmostEqual(cosine_similarity(a, neg_a), -1.0, places=6)
        self.assertAlmostEqual(normalized_l2_distance(a, neg_a), 2.0, places=6)

        # Inputs unmutated
        np.testing.assert_array_equal(a, a_copy)
        np.testing.assert_array_equal(b, b_copy)

    def test_opencv_sface_numerical_consistency_and_no_inplace_mutation(self) -> None:
        if not (SFACE_PATH.exists() and YUNET_PATH.exists() and TEST_IMG_1.exists() and TEST_IMG_2.exists()):
            self.skipTest("Model or sample images missing.")

        rec = cv2.FaceRecognizerSF.create(str(SFACE_PATH), "")
        det = cv2.FaceDetectorYN.create(str(YUNET_PATH), "", (320, 320), 0.9, 0.3, 5000)

        feats = []
        for path in (TEST_IMG_1, TEST_IMG_2):
            img = cv2.imread(str(path))
            det.setInputSize((img.shape[1], img.shape[0]))
            _, faces = det.detect(img)
            self.assertIsNotNone(faces)
            aligned = rec.alignCrop(img, faces[0])
            feats.append(rec.feature(aligned))

        f1, f2 = feats[0], feats[1]
        norm1_before = float(np.linalg.norm(f1))
        norm2_before = float(np.linalg.norm(f2))
        self.assertGreater(norm1_before, 1.5)

        cos_ours = cosine_similarity(f1, f2)
        nl2_ours = normalized_l2_distance(f1, f2)
        rl2_ours = raw_l2_distance(f1, f2)

        # Verify our functions did NOT mutate f1/f2
        self.assertAlmostEqual(float(np.linalg.norm(f1)), norm1_before, places=6)
        self.assertAlmostEqual(float(np.linalg.norm(f2)), norm2_before, places=6)
        self.assertGreater(rl2_ours, 1.0)

        # Compare against OpenCV match() using safe copies
        cos_cv = float(rec.match(to_cv_feature(f1), to_cv_feature(f2), cv2.FaceRecognizerSF_FR_COSINE))
        l2_cv = float(rec.match(to_cv_feature(f1), to_cv_feature(f2), cv2.FaceRecognizerSF_FR_NORM_L2))

        self.assertTrue(math.isfinite(cos_ours))
        self.assertTrue(math.isfinite(nl2_ours))
        self.assertLess(abs(cos_ours - cos_cv), 1e-6)
        self.assertLess(abs(nl2_ours - l2_cv), 1e-6)


class TestEvaluationFramework(unittest.TestCase):
    def test_roc_far_frr_tar_auc_calculations(self) -> None:
        # Perfectly separable genuine vs impostor scores -> AUC = 1.0
        gen = [0.80, 0.85, 0.90]
        imp = [0.10, 0.20, 0.30]
        res = compute_roc_and_threshold_metrics(gen, imp, thresholds=[0.50, 0.82])
        self.assertAlmostEqual(res["roc_auc"], 1.0, places=6)

        row_50 = res["threshold_table"][0]
        self.assertAlmostEqual(row_50["far"], 0.0, places=6)
        self.assertAlmostEqual(row_50["frr"], 0.0, places=6)
        self.assertAlmostEqual(row_50["tar"], 1.0, places=6)

        row_82 = res["threshold_table"][1]
        self.assertAlmostEqual(row_82["far"], 0.0, places=6)
        self.assertAlmostEqual(row_82["frr"], 1.0 / 3.0, places=6)
        self.assertAlmostEqual(row_82["tar"], 2.0 / 3.0, places=6)

    def test_split_leakage_rejection_and_empty_template_manifest(self) -> None:
        leaked_samples = [
            ManifestSample("s1", "id_1", "validation", "query", "a.jpg", None, "normal", "frontal", "none", "large", "none", "sharp", ""),
            ManifestSample("s2", "id_1", "test", "query", "b.jpg", None, "normal", "frontal", "none", "large", "none", "sharp", ""),
        ]
        with self.assertRaises(ValueError):
            validate_split_isolation(leaked_samples)

        with tempfile.TemporaryDirectory() as tmp:
            mpath = Path(tmp) / "empty.csv"
            with mpath.open("w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow([
                    "sample_id", "identity_id", "split", "role", "image_path", "target_bbox",
                    "lighting_condition", "camera_angle", "occlusion_type",
                    "face_size_bucket", "headwear", "blur_motion", "notes",
                ])
            self.assertEqual(load_identity_manifest(mpath), [])

    def test_synthetic_end_to_end_pipeline_with_ftd_and_fte(self) -> None:
        """Exercise evaluate_identity_manifest using synthetic images and mock extractor hooks."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            out_dir = tmp_dir / "out"
            # Create dummy image files (read via cv2.imread)
            for name in ("g1.png", "g2.png", "q1.png", "q2.png", "q_ftd.png", "q_fte.png"):
                cv2.imwrite(str(tmp_dir / name), np.full((64, 64, 3), 128, dtype=np.uint8))

            samples = [
                ManifestSample("1", "p1", "enrollment", "gallery", "g1.png", None, "normal", "frontal", "none", "large", "none", "sharp", ""),
                ManifestSample("2", "p2", "enrollment", "gallery", "g2.png", None, "normal", "frontal", "none", "large", "none", "sharp", ""),
                ManifestSample("3", "p1", "validation", "query", "q1.png", None, "shadow", "frontal", "none", "large", "helmet", "sharp", ""),
                ManifestSample("4", "p2", "validation", "query", "q2.png", None, "normal", "profile", "partial_player", "small", "none", "motion_blur", ""),
                ManifestSample("5", "p1", "validation", "query", "q_ftd.png", None, "dim_indoor", "frontal", "none", "small", "none", "sharp", ""),
                ManifestSample("6", "p2", "validation", "query", "q_fte.png", None, "normal", "tilted", "hand_arm", "medium", "none", "sharp", ""),
            ]

            v1 = np.zeros((128,), dtype=np.float32)
            v1[0] = 1.0
            v2 = np.zeros((128,), dtype=np.float32)
            v2[1] = 1.0

            class MockDetector:
                def setInputSize(self, sz):
                    pass
                def detect(self, img):
                    return 1, None

            import scripts.evaluate_sface_identity_matching as eval_mod
            orig_extract = eval_mod.extract_target_embedding
            mapping = {
                "g1.png": ("OK", v1, "OK"),
                "g2.png": ("OK", v2, "OK"),
                "q1.png": ("OK", v1, "OK"),
                "q2.png": ("OK", v2, "OK"),
                "q_ftd.png": ("FTD", None, "FTD"),
                "q_fte.png": ("FTE", None, "FTE"),
            }
            call_order = [s.image_path for s in samples]
            idx_box = {"i": 0}

            def fake_extract(img, det, rec, bbox):
                key = call_order[idx_box["i"]]
                idx_box["i"] += 1
                return mapping[key]

            eval_mod.extract_target_embedding = fake_extract
            try:
                summary = evaluate_identity_manifest(
                    samples=samples,
                    images_root=tmp_dir,
                    eval_split="validation",
                    detector=MockDetector(),
                    recognizer=None,
                    output_dir=out_dir,
                )
            finally:
                eval_mod.extract_target_embedding = orig_extract

            self.assertEqual(summary["gallery_enrolled_identities"], 2)
            self.assertEqual(summary["query_total"], 4)
            self.assertEqual(summary["query_embedded_ok"], 2)
            self.assertEqual(summary["query_ftd"], 1)
            self.assertEqual(summary["query_fte"], 1)
            self.assertAlmostEqual(summary["roc_auc"], 1.0, places=6)
            self.assertTrue((out_dir / "validation_threshold_metrics.csv").exists())
            self.assertTrue((out_dir / "validation_robustness_breakdown.csv").exists())


if __name__ == "__main__":
    unittest.main()
