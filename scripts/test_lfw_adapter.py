"""Unit tests for the minimal LFW pair-verification adapter and center target selection."""

from pathlib import Path
import math
import sys
import tempfile
import unittest
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.lfw_verification_adapter import (  # noqa: E402
    LFWPairSample,
    evaluate_lfw_pairs,
    load_lfw_pairs_manifest,
    parse_official_lfw_pairs_file,
    select_center_target_face,
    write_lfw_pairs_manifest,
)

LFW_ROOT = ROOT / "datasets" / "lfw"
LFW_IMAGES_DIR = LFW_ROOT / "lfw"


def _make_yunet_row(x: float, y: float, w: float, h: float, conf: float) -> np.ndarray:
    row = np.zeros((15,), dtype=np.float32)
    row[0] = x
    row[1] = y
    row[2] = w
    row[3] = h
    row[4:14] = np.array([x + 0.3 * w, y + 0.4 * h, x + 0.7 * w, y + 0.4 * h, x + 0.5 * w, y + 0.55 * h, x + 0.35 * w, y + 0.75 * h, x + 0.65 * w, y + 0.75 * h], dtype=np.float32)
    row[14] = conf
    return row


class TestLFWTargetSelection(unittest.TestCase):
    def test_single_face_selection(self) -> None:
        row = _make_yunet_row(75, 75, 100, 100, 0.98)
        res = select_center_target_face([row], 250, 250)
        self.assertEqual(res.num_detected_faces, 1)
        self.assertEqual(res.selection_method, "single_face")
        self.assertEqual(res.selected_index, 0)
        self.assertAlmostEqual(res.selected_center_distance, 0.0, places=5)
        self.assertIsNone(res.second_closest_center_distance)
        self.assertIsNone(res.distance_margin)
        self.assertFalse(res.differs_from_confidence_selection)
        self.assertFalse(res.is_ambiguous)

    def test_multiple_faces_clearly_central_overrides_higher_confidence(self) -> None:
        # Face 0: corner bystander with HIGHER confidence (0.99), far from (125,125)
        # Face 1: central subject (0.92), center at (125, 125)
        bystander = _make_yunet_row(0, 0, 50, 50, 0.99)
        central = _make_yunet_row(80, 80, 90, 90, 0.92)
        res = select_center_target_face([bystander, central], 250, 250)

        self.assertEqual(res.num_detected_faces, 2)
        self.assertEqual(res.selection_method, "center_distance")
        self.assertEqual(res.selected_index, 1)
        self.assertEqual(res.highest_confidence_index, 0)
        self.assertTrue(res.differs_from_confidence_selection)
        self.assertAlmostEqual(res.selected_center_distance, 0.0, places=5)
        self.assertGreater(res.distance_margin, 100.0)
        self.assertFalse(res.is_ambiguous)

    def test_multiple_faces_similar_center_distances_marked_ambiguous(self) -> None:
        # Face 0 center=(115, 125) -> d=10px; Face 1 center=(140, 125) -> d=15px; margin=5px <= 20px
        f0 = _make_yunet_row(85, 95, 60, 60, 0.94)
        f1 = _make_yunet_row(110, 95, 60, 60, 0.97)
        res = select_center_target_face([f0, f1], 250, 250)

        self.assertEqual(res.selected_index, 0)
        self.assertAlmostEqual(res.selected_center_distance, 10.0, places=4)
        self.assertAlmostEqual(res.second_closest_center_distance, 15.0, places=4)
        self.assertAlmostEqual(res.distance_margin, 5.0, places=4)
        self.assertTrue(res.is_ambiguous)
        self.assertIn("close_center_margin", res.ambiguity_reason)

    def test_empty_detections(self) -> None:
        for empty in ([], None):
            res = select_center_target_face(empty, 250, 250)
            self.assertIsNone(res.selected_row)
            self.assertEqual(res.num_detected_faces, 0)
            self.assertEqual(res.selection_method, "none")
            self.assertFalse(res.is_ambiguous)

    def test_invalid_bounding_boxes_and_confidence_fallback(self) -> None:
        # 1. Mixed: one invalid box (w<=0) + one valid box -> picks valid box, records invalid_box_count
        bad_geom = _make_yunet_row(100, 100, 0, 50, 0.99)
        good_box = _make_yunet_row(80, 80, 80, 80, 0.93)
        res_mixed = select_center_target_face([bad_geom, good_box], 250, 250)
        self.assertEqual(res_mixed.selected_index, 1)
        self.assertEqual(res_mixed.invalid_box_count, 1)
        self.assertEqual(res_mixed.valid_geometry_faces, 1)

        # 2. All boxes invalid geometry (or invalid image dims), finite confidence -> confidence_fallback
        bad1 = _make_yunet_row(10, 10, -5, 40, 0.91)
        bad2 = _make_yunet_row(math.nan, 10, 50, 50, 0.96)
        res_fb = select_center_target_face([bad1, bad2], 250, 250)
        self.assertEqual(res_fb.selection_method, "confidence_fallback")
        self.assertEqual(res_fb.selected_index, 1)
        self.assertTrue(res_fb.is_ambiguous)

        # 3. Invalid short row and NaN confidence -> graceful none
        malformed = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        nan_conf = _make_yunet_row(80, 80, 50, 50, math.nan)
        res_none = select_center_target_face([malformed, _make_yunet_row(10, 10, 0, 0, math.nan), nan_conf[:4]], 250, 250)
        self.assertIsNone(res_none.selected_row)
        self.assertEqual(res_none.selection_method, "none")

    def test_deterministic_selection_and_tie_breaking(self) -> None:
        # Exact equidistant faces around (125, 125): f_a at (95, 125) d=30 conf=0.92; f_b at (155, 125) d=30 conf=0.95
        f_a = _make_yunet_row(70, 100, 50, 50, 0.92)
        f_b = _make_yunet_row(130, 100, 50, 50, 0.95)
        r1 = select_center_target_face([f_a, f_b], 250, 250)
        r2 = select_center_target_face([f_b, f_a], 250, 250)
        # Higher confidence wins exact center-distance ties regardless of input order
        self.assertAlmostEqual(r1.selected_confidence, 0.95, places=5)
        self.assertAlmostEqual(r2.selected_confidence, 0.95, places=5)
        self.assertTrue(np.array_equal(r1.selected_row, f_b))
        self.assertTrue(np.array_equal(r2.selected_row, f_b))


class TestLFWVerificationAdapter(unittest.TestCase):
    def test_parse_official_lfw_pair_files(self) -> None:
        if not (LFW_ROOT / "pairs.txt").exists():
            self.skipTest("Official LFW pairs.txt not present.")
        train = parse_official_lfw_pairs_file(LFW_ROOT / "pairsDevTrain.txt", "pairsDevTrain", has_folds=False, images_root=LFW_IMAGES_DIR)
        test = parse_official_lfw_pairs_file(LFW_ROOT / "pairsDevTest.txt", "pairsDevTest", has_folds=False, images_root=LFW_IMAGES_DIR)
        view2 = parse_official_lfw_pairs_file(LFW_ROOT / "pairs.txt", "pairs_view2_10fold", has_folds=True, images_root=LFW_IMAGES_DIR)

        self.assertEqual(len(train), 2200)
        self.assertEqual(sum(p.is_same for p in train), 1100)
        self.assertEqual(len(test), 1000)
        self.assertEqual(sum(p.is_same for p in test), 500)
        self.assertEqual(len(view2), 6000)
        self.assertEqual(sum(p.is_same for p in view2), 3000)
        self.assertEqual({p.fold for p in view2}, set(range(1, 11)))

    def test_manifest_roundtrip_and_synthetic_pair_eval_with_ftd_fte(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            for name in ("a1.jpg", "a2.jpg", "b1.jpg", "ftd.jpg", "fte.jpg"):
                cv2.imwrite(str(tmp_dir / name), np.full((64, 64, 3), 128, dtype=np.uint8))

            pairs = [
                LFWPairSample("pairs_view2_10fold", 1, 1, 1, "id_a", "a1.jpg", "id_a", "a2.jpg"),
                LFWPairSample("pairs_view2_10fold", 1, 2, 0, "id_a", "a1.jpg", "id_b", "b1.jpg"),
                LFWPairSample("pairs_view2_10fold", 2, 3, 1, "id_a", "a1.jpg", "id_a", "a2.jpg"),
                LFWPairSample("pairs_view2_10fold", 2, 4, 0, "id_a", "a2.jpg", "id_b", "b1.jpg"),
                LFWPairSample("pairs_view2_10fold", 2, 5, 1, "id_a", "a1.jpg", "id_a", "ftd.jpg"),
                LFWPairSample("pairs_view2_10fold", 2, 6, 0, "id_a", "a1.jpg", "id_x", "fte.jpg"),
            ]
            manifest_path = tmp_dir / "lfw_pairs_manifest.csv"
            write_lfw_pairs_manifest(pairs, manifest_path)
            reloaded = load_lfw_pairs_manifest(manifest_path, protocol_filter="pairs_view2_10fold")
            self.assertEqual(len(reloaded), 6)

            va = np.zeros((128,), dtype=np.float32)
            va[0] = 1.0
            vb = np.zeros((128,), dtype=np.float32)
            vb[1] = 1.0
            sel_ok = select_center_target_face([_make_yunet_row(10, 10, 40, 40, 0.95)], 64, 64)
            sel_ftd = select_center_target_face([], 64, 64)
            mapping = {
                "a1.jpg": ("OK", va, sel_ok, "OK"),
                "a2.jpg": ("OK", va, sel_ok, "OK"),
                "b1.jpg": ("OK", vb, sel_ok, "OK"),
                "ftd.jpg": ("FTD", None, sel_ftd, "FTD"),
                "fte.jpg": ("FTE", None, sel_ok, "FTE"),
            }
            seen_order: list[str] = []
            sorted_names = sorted(mapping.keys())

            import scripts.lfw_verification_adapter as adapter_mod
            orig_extract = adapter_mod.extract_lfw_target_embedding

            def fake_extract(img, det, rec, fallback_detector=None):
                idx = len(seen_order)
                key = sorted_names[idx]
                seen_order.append(key)
                return mapping[key]

            adapter_mod.extract_lfw_target_embedding = fake_extract
            try:
                res = evaluate_lfw_pairs(reloaded, tmp_dir, detector=None, recognizer=None)
            finally:
                adapter_mod.extract_lfw_target_embedding = orig_extract

            self.assertEqual(len(seen_order), 5)
            self.assertEqual(res["total_pairs"], 6)
            self.assertEqual(res["evaluated_pairs"], 4)
            self.assertEqual(res["pair_ftd"], 1)
            self.assertEqual(res["pair_fte"], 1)
            self.assertEqual(res["unique_images_ftd"], 1)
            self.assertEqual(res["unique_images_fte"], 1)
            self.assertAlmostEqual(res["roc_auc"], 1.0, places=6)
            self.assertEqual(res["cv_fold_count"], 2)
            self.assertAlmostEqual(res["cv_mean_accuracy"], 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
