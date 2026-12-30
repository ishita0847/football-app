"""Stage 2B evaluation runner for identity-labelled SFace gallery-vs-query datasets.

Usage (from repository root):
    python scripts/evaluate_sface_identity_matching.py --manifest datasets/results/sface_identity_matching/sample_identity_manifest.csv
"""

from collections import defaultdict
from pathlib import Path
import argparse
import csv
import statistics
import sys
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.sface_matching_utils import (  # noqa: E402
    ManifestSample,
    compute_roc_and_threshold_metrics,
    cosine_similarity,
    extract_target_embedding,
    load_identity_manifest,
    normalize_embedding,
    normalized_l2_distance,
    summarize_scores,
)
from scripts.run_focused_yunet_benchmark import create_yunet_detector  # noqa: E402

SFACE_MODEL_PATH = ROOT / "models" / "face_recognition_sface_2021dec.onnx"
DEFAULT_OUTPUT_DIR = ROOT / "datasets" / "results" / "sface_identity_matching"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate SFace identity matching on an identity-labelled manifest."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        required=True,
        help="Path to identity-labelled dataset manifest CSV.",
    )
    parser.add_argument(
        "--images-root",
        type=Path,
        default=ROOT,
        help="Root path prepended to relative image_path entries in manifest.",
    )
    parser.add_argument(
        "--eval-split",
        choices=["validation", "test"],
        default="validation",
        help="Query split to evaluate against enrolled gallery.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory where evaluation CSV outputs will be saved.",
    )
    return parser.parse_args()


def evaluate_identity_manifest(
    samples: list[ManifestSample],
    images_root: Path,
    eval_split: str,
    detector,
    recognizer,
    output_dir: Path,
) -> dict:
    """Run gallery enrollment and query matching evaluation strictly in memory."""
    gallery_samples = [s for s in samples if s.role == "gallery"]
    query_samples = [s for s in samples if s.role == "query" and s.split == eval_split]

    if not gallery_samples or not query_samples:
        raise ValueError(
            f"Need both gallery samples ({len(gallery_samples)}) and '{eval_split}' query samples ({len(query_samples)})."
        )

    # Enroll gallery templates (mean of normalized embeddings per identity, then re-normalized)
    gallery_vectors: dict[str, list[np.ndarray]] = defaultdict(list)
    gallery_attrs: dict[str, list[ManifestSample]] = defaultdict(list)
    gallery_ftd = 0
    gallery_fte = 0

    for s in gallery_samples:
        img = cv2.imread(str(images_root / s.image_path))
        status, emb, _ = extract_target_embedding(img, detector, recognizer, s.target_bbox)
        if status == "FTD":
            gallery_ftd += 1
        elif status == "FTE":
            gallery_fte += 1
        elif status == "OK" and emb is not None:
            gallery_vectors[s.identity_id].append(emb)
            gallery_attrs[s.identity_id].append(s)

    gallery_templates: dict[str, np.ndarray] = {}
    for identity_id, vecs in gallery_vectors.items():
        mean_vec = np.mean(np.stack(vecs, axis=0), axis=0)
        gallery_templates[identity_id] = normalize_embedding(mean_vec)

    if not gallery_templates:
        raise ValueError("Zero gallery identities could be enrolled.")

    # Evaluate query samples against all enrolled templates
    genuine_scores: list[float] = []
    impostor_scores: list[float] = []
    genuine_l2: list[float] = []
    impostor_l2: list[float] = []

    query_ftd = 0
    query_fte = 0
    query_ok = 0

    robustness_buckets: dict[tuple[str, str], dict[str, list[float] | int]] = defaultdict(
        lambda: {"total": 0, "ftd": 0, "fte": 0, "genuine_cos": []}
    )

    for q in query_samples:
        img = cv2.imread(str(images_root / q.image_path))
        status, q_emb, _ = extract_target_embedding(img, detector, recognizer, q.target_bbox)

        # Record robustness tags
        g_ref = gallery_attrs[q.identity_id][0] if q.identity_id in gallery_attrs else None
        diff_from_gallery = (
            "changed"
            if g_ref is not None
            and (
                q.lighting_condition != g_ref.lighting_condition
                or q.camera_angle != g_ref.camera_angle
                or q.headwear != g_ref.headwear
                or q.occlusion_type != g_ref.occlusion_type
            )
            else "matched_or_unknown"
        )
        attr_tags = [
            ("lighting_condition", q.lighting_condition),
            ("camera_angle", q.camera_angle),
            ("occlusion_type", q.occlusion_type),
            ("face_size_bucket", q.face_size_bucket),
            ("headwear", q.headwear),
            ("blur_motion", q.blur_motion),
            ("enrollment_vs_query_diff", diff_from_gallery),
        ]
        for dim_name, dim_val in attr_tags:
            b = robustness_buckets[(dim_name, dim_val)]
            b["total"] += 1
            if status == "FTD":
                b["ftd"] += 1
            elif status == "FTE":
                b["fte"] += 1

        if status == "FTD":
            query_ftd += 1
            continue
        if status == "FTE" or q_emb is None:
            query_fte += 1
            continue

        query_ok += 1
        for gid, g_tmpl in gallery_templates.items():
            cos = cosine_similarity(q_emb, g_tmpl)
            nl2 = normalized_l2_distance(q_emb, g_tmpl)
            if gid == q.identity_id:
                genuine_scores.append(cos)
                genuine_l2.append(nl2)
                for dim_name, dim_val in attr_tags:
                    robustness_buckets[(dim_name, dim_val)]["genuine_cos"].append(cos)
            else:
                impostor_scores.append(cos)
                impostor_l2.append(nl2)

    output_dir.mkdir(parents=True, exist_ok=True)
    roc_res = compute_roc_and_threshold_metrics(genuine_scores, impostor_scores)

    # Write threshold sweep CSV
    with (output_dir / f"{eval_split}_threshold_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["threshold", "far", "frr", "tar", "tp", "fp", "fn"])
        for row in roc_res["threshold_table"]:
            w.writerow([
                f"{row['threshold']:.2f}",
                f"{row['far']:.6f}",
                f"{row['frr']:.6f}",
                f"{row['tar']:.6f}",
                row["tp"],
                row["fp"],
                row["fn"],
            ])

    # Write robustness breakdown CSV
    with (output_dir / f"{eval_split}_robustness_breakdown.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["dimension", "category", "query_count", "ftd", "fte", "embedded_ok", "mean_genuine_cosine", "min_genuine_cosine"])
        for (dim_name, dim_val), b in sorted(robustness_buckets.items()):
            g_cos = b["genuine_cos"]
            mean_c = f"{statistics.mean(g_cos):.6f}" if g_cos else ""
            min_c = f"{min(g_cos):.6f}" if g_cos else ""
            w.writerow([dim_name, dim_val, b["total"], b["ftd"], b["fte"], len(g_cos), mean_c, min_c])

    return {
        "eval_split": eval_split,
        "gallery_total": len(gallery_samples),
        "gallery_enrolled_identities": len(gallery_templates),
        "gallery_ftd": gallery_ftd,
        "gallery_fte": gallery_fte,
        "query_total": len(query_samples),
        "query_embedded_ok": query_ok,
        "query_ftd": query_ftd,
        "query_fte": query_fte,
        "genuine_dist": summarize_scores(genuine_scores),
        "impostor_dist": summarize_scores(impostor_scores),
        "genuine_l2_dist": summarize_scores(genuine_l2),
        "impostor_l2_dist": summarize_scores(impostor_l2),
        "roc_auc": roc_res["roc_auc"],
    }


def main() -> int:
    args = parse_args()
    if not args.manifest.exists():
        print(f"ERROR: Manifest file not found: {args.manifest}")
        return 1

    samples = load_identity_manifest(args.manifest)
    if not samples:
        print(
            f"INFO: Manifest '{args.manifest}' contains 0 labelled samples (template only).\n"
            "No identity-labelled dataset is present; skipping matching evaluation without inventing labels."
        )
        return 0

    if not SFACE_MODEL_PATH.exists():
        print(f"ERROR: SFace model not found: {SFACE_MODEL_PATH}")
        return 1

    detector = create_yunet_detector()
    recognizer = cv2.FaceRecognizerSF.create(str(SFACE_MODEL_PATH), "")
    summary = evaluate_identity_manifest(
        samples=samples,
        images_root=args.images_root,
        eval_split=args.eval_split,
        detector=detector,
        recognizer=recognizer,
        output_dir=args.output_dir,
    )
    print(f"Evaluated split '{summary['eval_split']}': ROC AUC = {summary['roc_auc']:.6f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
