"""Automated tests for Stage 2C.2 LFW View2 10-fold CV benchmark logic."""

from pathlib import Path
import sys
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.lfw_verification_adapter import (  # noqa: E402
    LFWPairSample,
    parse_official_lfw_pairs_file,
    select_center_target_face,
)
from scripts.run_lfw_view2_benchmark import (  # noqa: E402
    build_pair_score_records,
    run_view2_10fold_cv,
    validate_official_view2_pairs,
)

LFW_ROOT = ROOT / "datasets" / "lfw"
LFW_IMAGES_DIR = LFW_ROOT / "lfw"


def _row(x: float, y: float, w: float, h: float, conf: float) -> np.ndarray:
    r = np.zeros((15,), dtype=np.float32)
    r[0], r[1], r[2], r[3], r[14] = x, y, w, h, conf
    return r


def _synthetic_view2_records(include_failures_and_ambiguous: bool = False) -> list[dict]:
    """Build deterministic 10-fold (600 pairs/fold = 6000) synthetic pair score records."""
    records: list[dict] = []
    idx = 0
    for fold in range(1, 11):
        for k in range(300):
            idx += 1
            status = "EVALUABLE_CLEAR"
            cos = 0.72 + (k % 10) * 0.01
            if include_failures_and_ambiguous and fold == 1 and k == 0:
                status = "EXCLUDED_FTD"
                cos = None
            elif include_failures_and_ambiguous and fold == 2 and k == 0:
                status = "EXCLUDED_FTE"
                cos = None
            elif include_failures_and_ambiguous and fold == 3 and k == 0:
                status = "EVALUABLE_AMBIGUOUS"
                cos = 0.05  # Wrong score on ambiguous image -> lowers sensitivity acc when included
            records.append({
                "fold": fold,
                "pair_index": idx,
                "is_same": 1,
                "identity_1": f"p_{idx}",
                "image_1": f"p_{idx}_1.jpg",
                "identity_2": f"p_{idx}",
                "image_2": f"p_{idx}_2.jpg",
                "status_1": "OK" if cos is not None else ("FTD" if status == "EXCLUDED_FTD" else "FTE"),
                "status_2": "OK",
                "ambiguous_1": int(status == "EVALUABLE_AMBIGUOUS"),
                "ambiguous_2": 0,
                "num_faces_1": 2 if status == "EVALUABLE_AMBIGUOUS" else 1,
                "num_faces_2": 1,
                "pair_status": status,
                "cosine_similarity": cos,
                "normalized_l2_distance": (2.0 * (1.0 - cos)) ** 0.5 if cos is not None else None,
            })
        for k in range(300):
            idx += 1
            records.append({
                "fold": fold,
                "pair_index": idx,
                "is_same": 0,
                "identity_1": f"q_{idx}",
                "image_1": f"q_{idx}_1.jpg",
                "identity_2": f"r_{idx}",
                "image_2": f"r_{idx}_2.jpg",
                "status_1": "OK",
                "status_2": "OK",
                "ambiguous_1": 0,
                "ambiguous_2": 0,
                "num_faces_1": 1,
                "num_faces_2": 1,
                "pair_status": "EVALUABLE_CLEAR",
                "cosine_similarity": 0.10 + (k % 10) * 0.01,
                "normalized_l2_distance": (2.0 * (1.0 - (0.10 + (k % 10) * 0.01))) ** 0.5,
            })
    return records


class TestLFWView2Benchmark(unittest.TestCase):
    def test_official_view2_fold_preservation(self) -> None:
        if not (LFW_ROOT / "pairs.txt").exists():
            self.skipTest("Official LFW pairs.txt not present.")
        pairs = parse_official_lfw_pairs_file(
            LFW_ROOT / "pairs.txt",
            protocol_name="pairs_view2_10fold",
            has_folds=True,
            images_root=LFW_IMAGES_DIR,
        )
        validate_official_view2_pairs(pairs)
        self.assertEqual(len(pairs), 6000)
        for fold in range(1, 11):
            in_fold = [p for p in pairs if p.fold == fold]
            self.assertEqual(len(in_fold), 600)
            self.assertEqual(sum(p.is_same for p in in_fold), 300)
            self.assertEqual(sum(1 - p.is_same for p in in_fold), 300)

    def test_strict_threshold_isolation_across_folds(self) -> None:
        base_records = _synthetic_view2_records(include_failures_and_ambiguous=False)
        res_base = run_view2_10fold_cv(base_records, include_ambiguous=False)

        # Corrupt scores ONLY inside held-out fold 4; threshold selected for fold 4 MUST stay identical
        mutated_records = [dict(r) for r in base_records]
        for r in mutated_records:
            if r["fold"] == 4:
                r["cosine_similarity"] = -0.15 if r["is_same"] == 1 else 0.99

        res_mut = run_view2_10fold_cv(mutated_records, include_ambiguous=False)
        fold4_base = res_base["fold_rows"][3]
        fold4_mut = res_mut["fold_rows"][3]
        self.assertEqual(fold4_base["selected_threshold"], fold4_mut["selected_threshold"])
        self.assertEqual(fold4_base["train_accuracy"], fold4_mut["train_accuracy"])
        self.assertGreater(fold4_base["test_accuracy"], 0.99)
        self.assertLess(fold4_mut["test_accuracy"], 0.05)

    def test_ambiguous_exclusion_and_failure_accounting(self) -> None:
        records = _synthetic_view2_records(include_failures_and_ambiguous=True)
        primary = run_view2_10fold_cv(records, include_ambiguous=False)
        sensitivity = run_view2_10fold_cv(records, include_ambiguous=True)

        # Total official = 6000; 1 FTD + 1 FTE always excluded; 1 ambiguous excluded only in primary
        self.assertEqual(primary["total_evaluated_pairs"], 5997)
        self.assertEqual(sensitivity["total_evaluated_pairs"], 5998)
        self.assertEqual(primary["fold_rows"][0]["excluded_ftd"], 1)
        self.assertEqual(primary["fold_rows"][1]["excluded_fte"], 1)
        self.assertEqual(primary["fold_rows"][2]["excluded_ambiguous"], 1)
        self.assertEqual(sensitivity["fold_rows"][2]["included_ambiguous"], 1)

        # Ambiguous corrupted pair lowers fold 3 test accuracy in sensitivity vs primary
        self.assertAlmostEqual(primary["fold_rows"][2]["test_accuracy"], 1.0, places=6)
        self.assertLess(sensitivity["fold_rows"][2]["test_accuracy"], 1.0)

    def test_build_pair_score_records_never_converts_failures_to_scores(self) -> None:
        v1 = np.zeros((128,), dtype=np.float32)
        v1[0] = 1.0
        sel_ok = select_center_target_face([_row(75, 75, 100, 100, 0.95)], 250, 250)
        sel_amb = select_center_target_face([_row(80, 95, 60, 60, 0.94), _row(110, 95, 60, 60, 0.95)], 250, 250)
        sel_ftd = select_center_target_face([], 250, 250)

        img_results = {
            "ok1.jpg": {"status": "OK", "embedding": v1, "selection": sel_ok},
            "ok2.jpg": {"status": "OK", "embedding": v1, "selection": sel_ok},
            "amb.jpg": {"status": "OK", "embedding": v1, "selection": sel_amb},
            "ftd.jpg": {"status": "FTD", "embedding": None, "selection": sel_ftd},
            "fte.jpg": {"status": "FTE", "embedding": None, "selection": sel_ok},
        }
        pairs = [
            LFWPairSample("pairs_view2_10fold", 1, 1, 1, "a", "ok1.jpg", "a", "ok2.jpg"),
            LFWPairSample("pairs_view2_10fold", 1, 2, 1, "a", "ok1.jpg", "a", "amb.jpg"),
            LFWPairSample("pairs_view2_10fold", 1, 3, 1, "a", "ok1.jpg", "a", "ftd.jpg"),
            LFWPairSample("pairs_view2_10fold", 1, 4, 0, "a", "ok1.jpg", "b", "fte.jpg"),
        ]
        recs, _ = build_pair_score_records(pairs, img_results)
        self.assertEqual([r["pair_status"] for r in recs], ["EVALUABLE_CLEAR", "EVALUABLE_AMBIGUOUS", "EXCLUDED_FTD", "EXCLUDED_FTE"])
        self.assertAlmostEqual(recs[0]["cosine_similarity"], 1.0, places=6)
        self.assertIsNone(recs[2]["cosine_similarity"])
        self.assertIsNone(recs[3]["cosine_similarity"])

    def test_deterministic_repeatability(self) -> None:
        records = _synthetic_view2_records(include_failures_and_ambiguous=True)
        r1 = run_view2_10fold_cv(records, include_ambiguous=False)
        r2 = run_view2_10fold_cv(records, include_ambiguous=False)
        self.assertEqual(r1["mean_accuracy"], r2["mean_accuracy"])
        self.assertEqual(r1["mean_threshold"], r2["mean_threshold"])
        self.assertEqual(r1["roc_auc"], r2["roc_auc"])
        self.assertEqual(r1["fold_rows"], r2["fold_rows"])


if __name__ == "__main__":
    unittest.main()
