"""Automated tests for Stage 4A group-photograph recognition pipeline."""

from pathlib import Path
import json
import sys
import unittest
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from recognition import (  # noqa: E402
    GROUP_STATUS_INVALID_IMAGE,
    GROUP_STATUS_NOT_DETECTED,
    GROUP_STATUS_PROCESSED,
    REC_STATUS_UNRECOGNIZED,
    REC_STATUS_UNSURE,
    REC_STATUS_VERIFIED_CANDIDATE,
    EnrolledPlayerRecord,
    GalleryConfig,
    GroupMatchingConfig,
    GroupRecognitionConfig,
    GroupRecognitionPipeline,
    QualityConfig,
    build_validated_gallery,
)

SELECTED_DIR = ROOT / "datasets" / "annotations" / "revised_tight_face" / "selected_images"
PORTRAIT_IMG = SELECTED_DIR / "55_Sports_Coach_Trainer_sportcoaching_55_69.jpg"
SMALL_GROUP_IMG = SELECTED_DIR / "55_Sports_Coach_Trainer_sportcoaching_55_587.jpg"
TEAM_GROUP_IMG = SELECTED_DIR / "36_Football_americanfootball_ball_36_824.jpg"


def _yunet_row(x: float, y: float, w: float, h: float, conf: float = 0.96) -> np.ndarray:
    row = np.zeros((15,), dtype=np.float32)
    row[0], row[1], row[2], row[3], row[14] = x, y, w, h, conf
    row[4], row[5] = x + 0.30 * w, y + 0.38 * h
    row[6], row[7] = x + 0.70 * w, y + 0.38 * h
    row[8], row[9] = x + 0.50 * w, y + 0.55 * h
    row[10], row[11] = x + 0.34 * w, y + 0.76 * h
    row[12], row[13] = x + 0.66 * w, y + 0.76 * h
    return row


def _sharp_canvas(w: int = 500, h: int = 360) -> np.ndarray:
    rng = np.random.default_rng(7)
    noise = rng.integers(-40, 41, size=(h, w, 3), dtype=np.int16)
    img = np.clip(128 + noise, 0, 255).astype(np.uint8)
    img[::2, ::2] = 180
    return img


def _unit_vec(weights: dict[int, float]) -> np.ndarray:
    v = np.zeros((128,), dtype=np.float32)
    for idx, val in weights.items():
        v[idx] = val
    return (v / np.linalg.norm(v)).astype(np.float32)


class _StaticDet:
    def __init__(self, rows: np.ndarray | None) -> None:
        self.rows = rows
        self.calls = 0
        self.last_input_size = None

    def setInputSize(self, sz) -> None:
        self.last_input_size = sz

    def detect(self, im):
        self.calls += 1
        return (0 if self.rows is None else len(self.rows)), self.rows


class _PerFaceMockRecognizer:
    """Returns configured feature vector keyed by rounded face x-coordinate."""

    def __init__(self, x_to_feature: dict[int, np.ndarray], fail_align_xs: set[int] | None = None) -> None:
        self._x_to_feature = x_to_feature
        self._fail_align_xs = fail_align_xs or set()

    def alignCrop(self, im, face_row):
        fx = int(round(float(face_row[0])))
        if fx in self._fail_align_xs:
            return np.zeros((32, 32, 3), dtype=np.uint8)
        crop = np.full((112, 112, 3), 120, dtype=np.uint8)
        crop[0, 0, 0] = fx % 256
        return crop

    def feature(self, aligned):
        key = int(aligned[0, 0, 0])
        # Closest matching x key (mod 256)
        for xk, vec in self._x_to_feature.items():
            if xk % 256 == key:
                return vec
        return np.zeros((128,), dtype=np.float32)


class TestStage4AGroupRecognition(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.real_pipeline = GroupRecognitionPipeline()

    def test_01_invalid_and_corrupted_group_photographs(self) -> None:
        for res in (
            self.real_pipeline.recognize_from_path(ROOT / "nonexistent_team_photo.jpg"),
            self.real_pipeline.recognize_from_bytes(b""),
            self.real_pipeline.recognize_from_bytes(b"\xff\xd8\xff\xe0broken_jpeg", filename="team.jpg"),
            self.real_pipeline.recognize_from_bytes(b"GIF89a......", filename="team.gif"),
            self.real_pipeline.recognize_image(None),
            self.real_pipeline.recognize_image(np.array([], dtype=np.uint8)),
            self.real_pipeline.recognize_image(np.full((128, 128), 100, dtype=np.uint8)),
            self.real_pipeline.recognize_image(np.full((128, 128, 3), 0.5, dtype=np.float32)),
        ):
            self.assertEqual(res.status, GROUP_STATUS_INVALID_IMAGE)
            self.assertEqual(res.detected_faces, 0)
            self.assertEqual(res.faces, ())

    def test_02_03_empty_and_invalid_gallery_validation(self) -> None:
        empty_gal = build_validated_gallery([])
        self.assertEqual(empty_gal.player_count, 0)

        for bad_vec in (
            np.ones((64,), dtype=np.float32),
            np.full((128,), np.nan, dtype=np.float32),
            np.full((128,), np.inf, dtype=np.float32),
            np.zeros((128,), dtype=np.float32),
        ):
            with self.assertRaises(ValueError):
                build_validated_gallery([EnrolledPlayerRecord("syn_p1", bad_vec)])

        with self.assertRaises(ValueError):
            build_validated_gallery([EnrolledPlayerRecord("  ", _unit_vec({0: 1.0}))])

        if PORTRAIT_IMG.exists():
            res = self.real_pipeline.recognize_from_path(PORTRAIT_IMG, gallery=empty_gal)
            self.assertEqual(res.status, GROUP_STATUS_PROCESSED)
            self.assertEqual(res.successful_embeddings, 1)
            self.assertEqual(res.faces[0].recognition_status, REC_STATUS_UNRECOGNIZED)
            self.assertEqual(res.faces[0].reason_code, "empty_gallery")

    def test_04_05_real_single_and_multiple_face_group_photos(self) -> None:
        if not PORTRAIT_IMG.exists() or not SMALL_GROUP_IMG.exists():
            self.skipTest("Missing sample images.")

        r_single = self.real_pipeline.recognize_from_path(PORTRAIT_IMG)
        self.assertEqual(r_single.status, GROUP_STATUS_PROCESSED)
        self.assertEqual(r_single.detected_faces, 1)
        self.assertEqual(r_single.successful_embeddings, 1)

        r_multi = self.real_pipeline.recognize_from_path(SMALL_GROUP_IMG)
        self.assertEqual(r_multi.status, GROUP_STATUS_PROCESSED)
        self.assertGreater(r_multi.detected_faces, 1)
        self.assertEqual(len(r_multi.faces), r_multi.detected_faces)

    def test_06_zero_detections_returns_not_detected(self) -> None:
        blank = np.full((240, 320, 3), 120, dtype=np.uint8)
        res = self.real_pipeline.recognize_image(blank)
        self.assertEqual(res.status, GROUP_STATUS_NOT_DETECTED)
        self.assertEqual(res.reason_code, "no_face_detected")
        self.assertTrue(res.used_fallback)
        self.assertEqual(res.detected_faces, 0)

    def test_07_08_conditional_fallback_and_original_coordinate_mapping(self) -> None:
        canvas = _sharp_canvas(500, 360)
        # In 50%-resized (250x180) frame, boxes are half scale -> must map x2 back to (60,50,120,160) & (260,50,120,160)
        fb_rows = np.array([
            _yunet_row(30, 25, 60, 80, 0.94),
            _yunet_row(130, 25, 60, 80, 0.95),
        ])
        det_p = _StaticDet(None)
        det_fb = _StaticDet(fb_rows)
        rec = _PerFaceMockRecognizer({60: _unit_vec({0: 1.0}), 260: _unit_vec({1: 1.0})})
        pipe = GroupRecognitionPipeline(detector=det_p, fallback_detector=det_fb, recognizer=rec)

        res = pipe.recognize_image(canvas)
        self.assertEqual(det_p.calls, 1)
        self.assertEqual(det_fb.calls, 1)
        self.assertEqual(det_fb.last_input_size, (250, 180))
        self.assertTrue(res.used_fallback)
        self.assertEqual(res.detected_faces, 2)
        self.assertAlmostEqual(res.faces[0].bbox[0], 60.0, places=3)
        self.assertAlmostEqual(res.faces[0].bbox[2], 120.0, places=3)
        self.assertAlmostEqual(res.faces[1].bbox[0], 260.0, places=3)

    def test_09_10_11_independent_quality_and_embedding_failure_isolation(self) -> None:
        canvas = _sharp_canvas(520, 360)
        # Face 0 (x=40): 18x22 (<24px provisional group min) -> fails quality
        # Face 1 (x=160): valid size & quality, but alignCrop fails -> fails embedding
        # Face 2 (x=320): valid size, quality & embedding -> succeeds cleanly
        rows = np.array([
            _yunet_row(40, 60, 18, 22, 0.95),
            _yunet_row(160, 60, 110, 140, 0.96),
            _yunet_row(320, 60, 110, 140, 0.97),
        ])
        gal = [EnrolledPlayerRecord("syn_p1", _unit_vec({0: 1.0}))]
        cfg = GroupRecognitionConfig(
            matching=GroupMatchingConfig(experimental_verification_threshold=0.80)
        )
        pipe = GroupRecognitionPipeline(
            config=cfg,
            detector=_StaticDet(rows),
            recognizer=_PerFaceMockRecognizer({320: _unit_vec({0: 1.0})}, fail_align_xs={160}),
        )
        res = pipe.recognize_image(canvas, gallery=gal)
        self.assertEqual(res.detected_faces, 3)
        self.assertEqual(res.failed_quality_faces, 1)
        self.assertEqual(res.quality_approved_faces, 2)
        self.assertEqual(res.failed_embedding_faces, 1)
        self.assertEqual(res.successful_embeddings, 1)

        self.assertEqual(res.faces[0].embedding_status, "skipped_quality_failed")
        self.assertEqual(res.faces[0].recognition_status, REC_STATUS_UNSURE)
        self.assertEqual(res.faces[0].reason_code, "face_too_small")
        self.assertEqual(res.faces[1].embedding_status, "failed")
        self.assertEqual(res.faces[1].recognition_status, REC_STATUS_UNSURE)
        self.assertEqual(res.faces[1].reason_code, "alignment_failed")
        self.assertEqual(res.faces[2].embedding_status, "ok")
        self.assertEqual(res.faces[2].recognition_status, REC_STATUS_VERIFIED_CANDIDATE)
        self.assertEqual(res.faces[2].assigned_player_id, "syn_p1")

    def test_12_13_14_ranking_unrecognized_and_ambiguous_scores(self) -> None:
        canvas = _sharp_canvas(520, 360)
        # Face 0 (x=40): orthogonal -> unrecognized
        # Face 1 (x=240): between syn_a and syn_b (sims ~0.83 and 0.81, margin 0.02 < 0.05) -> unsure ambiguous
        rows = np.array([
            _yunet_row(40, 60, 120, 150, 0.95),
            _yunet_row(240, 60, 120, 150, 0.96),
        ])
        gal = [
            EnrolledPlayerRecord("syn_a", _unit_vec({0: 1.0, 1: 0.60})),
            EnrolledPlayerRecord("syn_b", _unit_vec({0: 1.0, 1: 0.56})),
            EnrolledPlayerRecord("syn_c", _unit_vec({2: 1.0})),
        ]
        # Face 1 has ratio 0.50/0.85 = 0.588 -> closer to syn_a (0.60) than syn_b (0.56), within 0.05 margin
        v_face1 = _unit_vec({0: 0.85, 1: 0.50})
        v_face0 = _unit_vec({3: 1.0})  # Orthogonal to everyone
        cfg = GroupRecognitionConfig(
            matching=GroupMatchingConfig(
                top_k_candidates=2,
                experimental_verification_threshold=0.80,
                experimental_ambiguity_margin=0.05,
            )
        )
        pipe = GroupRecognitionPipeline(
            config=cfg,
            detector=_StaticDet(rows),
            recognizer=_PerFaceMockRecognizer({40: v_face0, 240: v_face1}),
        )
        res = pipe.recognize_image(canvas, gallery=gal)
        self.assertEqual(len(res.faces[0].top_candidates), 2)
        self.assertEqual(res.faces[0].recognition_status, REC_STATUS_UNRECOGNIZED)
        self.assertEqual(res.faces[0].reason_code, "no_candidate_above_threshold")
        self.assertIsNone(res.faces[0].assigned_player_id)

        self.assertEqual(len(res.faces[1].top_candidates), 2)
        self.assertEqual(res.faces[1].top_candidates[0].player_id, "syn_a")
        self.assertEqual(res.faces[1].top_candidates[1].player_id, "syn_b")
        self.assertEqual(res.faces[1].recognition_status, REC_STATUS_UNSURE)
        self.assertEqual(res.faces[1].reason_code, "ambiguous_candidate_scores")

    def test_15_duplicate_player_id_handling(self) -> None:
        v1 = _unit_vec({0: 1.0})
        v2 = _unit_vec({0: 0.9, 1: 0.4})
        dup_records = [
            EnrolledPlayerRecord("syn_p1", v1),
            EnrolledPlayerRecord("syn_p1", v2),
        ]
        # Strict rejection mode
        with self.assertRaises(ValueError):
            build_validated_gallery(dup_records, GalleryConfig(allow_multiple_embeddings_per_player=False))

        # Multi-template mode groups cleanly into 1 player with 2 templates
        multi_gal = build_validated_gallery(dup_records, GalleryConfig(allow_multiple_embeddings_per_player=True))
        self.assertEqual(multi_gal.player_count, 1)
        self.assertEqual(multi_gal.template_count, 2)

    def test_16_17_18_competing_detections_and_global_one_to_one_assignment(self) -> None:
        canvas = _sharp_canvas(680, 360)
        # 3 faces:
        # Face 0 (x=40): closely matches syn_p1 (0.98) AND syn_p2 (0.85)
        # Face 1 (x=220): matches syn_p1 (0.90) -> competes with Face 0 for syn_p1, or wait:
        # Put Face 0 = p1 (0.95) vs Face 1 = p1 (0.92), plus Face 2 = unmatched (0.10)
        rows = np.array([
            _yunet_row(40, 60, 120, 150, 0.96),
            _yunet_row(220, 60, 120, 150, 0.95),
            _yunet_row(420, 60, 120, 150, 0.94),
        ])
        gal = [
            EnrolledPlayerRecord("syn_p1", _unit_vec({0: 1.0})),
            EnrolledPlayerRecord("syn_p2", _unit_vec({1: 1.0})),
        ]
        cfg = GroupRecognitionConfig(
            matching=GroupMatchingConfig(
                experimental_verification_threshold=0.80,
                experimental_ambiguity_margin=0.05,
            )
        )
        # Face 0 -> syn_p1 (1.0), Face 1 -> syn_p1 (0.90), Face 2 -> syn_none (0.0)
        pipe_compete = GroupRecognitionPipeline(
            config=cfg,
            detector=_StaticDet(rows),
            recognizer=_PerFaceMockRecognizer({
                40: _unit_vec({0: 1.0}),
                220: _unit_vec({0: 0.90, 2: 0.43}),
                420: _unit_vec({3: 1.0}),
            }),
        )
        r_comp = pipe_compete.recognize_image(canvas, gallery=gal)
        assigned_pids = [f.assigned_player_id for f in r_comp.faces if f.assigned_player_id is not None]
        self.assertEqual(len(assigned_pids), len(set(assigned_pids)))  # Never assigns player twice
        self.assertEqual(r_comp.faces[0].assigned_player_id, "syn_p1")
        self.assertEqual(r_comp.faces[0].recognition_status, REC_STATUS_UNSURE)
        self.assertEqual(r_comp.faces[0].reason_code, "competing_detections_for_player")
        self.assertIsNone(r_comp.faces[1].assigned_player_id)
        self.assertEqual(r_comp.faces[1].recognition_status, REC_STATUS_UNSURE)
        self.assertEqual(r_comp.faces[1].reason_code, "competing_detections_for_player")
        self.assertEqual(r_comp.faces[2].recognition_status, REC_STATUS_UNRECOGNIZED)

        # Now test clean global 1-to-1 resolution when Face 0 prefers syn_p1 (0.96) & syn_p2 (0.88),
        # while Face 1 ONLY matches syn_p1 (0.90) -> optimal assignment gives Face 1 -> p1 & Face 0 -> p2?
        # Wait: let Face 0 = (p1: 0.96, p2: 0.90), Face 1 = (p1: 0.91, p2: 0.0) -> 0.90+0.91=1.81 > 0.96+0=0.96!
        # Global 1-to-1 assigns Face 0 -> syn_p2 and Face 1 -> syn_p1!
        v_p1 = _unit_vec({0: 1.0})
        v_p2 = _unit_vec({1: 1.0})
        gal_1to1 = [EnrolledPlayerRecord("syn_p1", v_p1), EnrolledPlayerRecord("syn_p2", v_p2)]
        pipe_global = GroupRecognitionPipeline(
            config=GroupRecognitionConfig(
                matching=GroupMatchingConfig(
                    experimental_verification_threshold=0.75,
                    experimental_ambiguity_margin=0.04,
                )
            ),
            detector=_StaticDet(rows[:2]),
            recognizer=_PerFaceMockRecognizer({
                40: _unit_vec({0: 0.96, 1: 0.90}),  # Normalized cosines ~0.73 and ~0.68 -> scale weights higher?
                # Wait: with unit vector (1/sqrt(2), 1/sqrt(2)) both are ~0.707; let's use threshold 0.65:
                220: _unit_vec({0: 0.92, 2: 0.39}),
            }),
        )
        # Re-run with explicit threshold 0.65 so cosine(0.707, 0.707) > 0.65 and no intra-face ambiguity test needed
        pipe_global_clean = GroupRecognitionPipeline(
            config=GroupRecognitionConfig(
                matching=GroupMatchingConfig(
                    experimental_verification_threshold=0.65,
                    experimental_ambiguity_margin=0.02,
                )
            ),
            detector=_StaticDet(rows[:2]),
            recognizer=_PerFaceMockRecognizer({
                40: _unit_vec({0: 0.73, 1: 0.68}),   # cos p1=0.73, cos p2=0.68 (margin 0.05 >= 0.02)
                220: _unit_vec({0: 0.92, 2: 0.39}),  # cos p1=0.92, cos p2=0.00
            }),
        )
        r_glob = pipe_global_clean.recognize_image(canvas, gallery=gal_1to1)
        # Total global match: (f0->p2: 0.68) + (f1->p1: 0.92) = 1.60 > (f0->p1: 0.73) + 0 = 0.73
        self.assertEqual(r_glob.faces[0].assigned_player_id, "syn_p2")
        self.assertEqual(r_glob.faces[1].assigned_player_id, "syn_p1")

    def test_19_20_no_embedding_leakage_and_deterministic_output(self) -> None:
        if not SMALL_GROUP_IMG.exists():
            self.skipTest("Missing sample group image.")
        gal_vec = _unit_vec({0: 0.7, 5: 0.7})
        gal_snap = gal_vec.copy()
        gal = build_validated_gallery([EnrolledPlayerRecord("syn_p1", gal_vec, display_name="Player One")])

        r1 = self.real_pipeline.recognize_from_path(SMALL_GROUP_IMG, gallery=gal)
        r2 = self.real_pipeline.recognize_from_path(SMALL_GROUP_IMG, gallery=gal)

        # Public serialization must have zero raw embedding arrays or leaks
        pub_json = json.dumps(r1.to_public_dict())
        self.assertNotIn("embedding_vector", pub_json)
        self.assertNotIn('"embedding":', pub_json)
        self.assertIn("player_count", json.dumps(gal.to_public_summary()))
        self.assertTrue(np.array_equal(gal_vec, gal_snap))

        # Deterministic face predictions across repeated runs (ignoring timing floats)
        self.assertEqual(
            [f.to_public_dict() for f in r1.faces],
            [f.to_public_dict() for f in r2.faces],
        )


if __name__ == "__main__":
    unittest.main()
