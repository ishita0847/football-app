"""Reusable SFace embedding normalization, matching math, and evaluation helpers."""

from dataclasses import dataclass
from pathlib import Path
import csv
import json
import math
import statistics
import sys
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from recognition.runtime_utils import (  # noqa: E402
    CONDITIONAL_FALLBACK_SCALE as FALLBACK_SCALE,
    EMBEDDING_DIM,
    ZERO_NORM_EPS,
    _validate_raw_pair,
    cosine_similarity,
    create_yunet_detector,
    normalize_embedding,
    normalized_l2_distance,
    raw_l2_distance,
    scale_yunet_row_to_original,
    to_cv_feature,
)
from scripts.run_focused_yunet_benchmark import compute_iou  # noqa: E402


def extract_target_embedding(
    image: np.ndarray,
    detector,
    recognizer,
    target_bbox: list[float] | None = None,
) -> tuple[str, np.ndarray | None, str]:
    """Run YuNet (+ conditional 50% fallback) and SFace alignment/feature extraction.

    Returns (status, normalized_embedding_or_None, detail_message) where status is one of:
    'OK', 'FTD' (failure to detect), or 'FTE' (failure to align/enroll).
    """
    if image is None or image.size == 0:
        return "FTD", None, "Unreadable or empty image"

    orig_h, orig_w = image.shape[:2]
    detector.setInputSize((orig_w, orig_h))
    _, faces_a = detector.detect(image)

    if faces_a is not None and len(faces_a) > 0:
        face_rows = [row.astype(np.float32) for row in faces_a]
    else:
        det_fb = create_yunet_detector()
        new_w = max(1, int(round(orig_w * FALLBACK_SCALE)))
        new_h = max(1, int(round(orig_h * FALLBACK_SCALE)))
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
        det_fb.setInputSize((new_w, new_h))
        _, faces_b = det_fb.detect(resized)
        if faces_b is None or len(faces_b) == 0:
            return "FTD", None, "Zero faces detected in primary and fallback passes"
        face_rows = [
            scale_yunet_row_to_original(row, new_w / orig_w, new_h / orig_h)
            for row in faces_b
        ]

    # Select face: match target_bbox by highest IoU if supplied, else highest-confidence face
    if target_bbox is not None:
        chosen = max(face_rows, key=lambda r: compute_iou([float(v) for v in r[:4]], target_bbox))
        if compute_iou([float(v) for v in chosen[:4]], target_bbox) < 0.25:
            return "FTD", None, "No detected face overlapped target_bbox (IoU < 0.25)"
    else:
        if len(face_rows) > 1:
            chosen = max(face_rows, key=lambda r: float(r[14]))
        else:
            chosen = face_rows[0]

    try:
        aligned = recognizer.alignCrop(image, chosen)
        if aligned is None or aligned.shape != (112, 112, 3):
            return "FTE", None, "Invalid aligned crop returned by alignCrop"
        raw_feat = recognizer.feature(aligned)
        normed = normalize_embedding(raw_feat)
        return "OK", normed, "OK"
    except Exception as exc:
        return "FTE", None, f"Alignment/embedding error: {exc}"


@dataclass(frozen=True)
class ManifestSample:
    sample_id: str
    identity_id: str
    split: str
    role: str
    image_path: str
    target_bbox: list[float] | None
    lighting_condition: str
    camera_angle: str
    occlusion_type: str
    face_size_bucket: str
    headwear: str
    blur_motion: str
    notes: str


REQUIRED_MANIFEST_COLUMNS = {
    "sample_id",
    "identity_id",
    "split",
    "role",
    "image_path",
    "target_bbox",
    "lighting_condition",
    "camera_angle",
    "occlusion_type",
    "face_size_bucket",
    "headwear",
    "blur_motion",
    "notes",
}


def load_identity_manifest(manifest_path: Path) -> list[ManifestSample]:
    """Load and validate an identity-labelled evaluation manifest CSV."""
    with manifest_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"Manifest CSV is empty: {manifest_path}")
        missing_cols = REQUIRED_MANIFEST_COLUMNS - set(reader.fieldnames)
        if missing_cols:
            raise ValueError(f"Manifest CSV missing required columns: {sorted(missing_cols)}")

        samples: list[ManifestSample] = []
        for row in reader:
            # Skip completely blank or comment rows
            sid = (row.get("sample_id") or "").strip()
            if not sid or sid.startswith("#"):
                continue

            split = row["split"].strip().lower()
            role = row["role"].strip().lower()
            if split not in {"enrollment", "validation", "test"}:
                raise ValueError(f"Invalid split '{split}' on sample '{sid}'")
            if role not in {"gallery", "query"}:
                raise ValueError(f"Invalid role '{role}' on sample '{sid}'")

            bbox_raw = (row.get("target_bbox") or "").strip()
            bbox = [float(v) for v in json.loads(bbox_raw)] if bbox_raw else None
            if bbox is not None and len(bbox) != 4:
                raise ValueError(f"Invalid target_bbox on sample '{sid}': {bbox_raw}")

            samples.append(
                ManifestSample(
                    sample_id=sid,
                    identity_id=row["identity_id"].strip(),
                    split=split,
                    role=role,
                    image_path=row["image_path"].strip(),
                    target_bbox=bbox,
                    lighting_condition=(row.get("lighting_condition") or "unknown").strip(),
                    camera_angle=(row.get("camera_angle") or "unknown").strip(),
                    occlusion_type=(row.get("occlusion_type") or "unknown").strip(),
                    face_size_bucket=(row.get("face_size_bucket") or "unknown").strip(),
                    headwear=(row.get("headwear") or "unknown").strip(),
                    blur_motion=(row.get("blur_motion") or "unknown").strip(),
                    notes=(row.get("notes") or "").strip(),
                )
            )

    validate_split_isolation(samples)
    return samples


def validate_split_isolation(samples: list[ManifestSample]) -> None:
    """Ensure validation and test splits do not share identities or query image paths."""
    val_ids = {s.identity_id for s in samples if s.split == "validation"}
    test_ids = {s.identity_id for s in samples if s.split == "test"}
    overlap_ids = val_ids & test_ids
    if overlap_ids:
        raise ValueError(
            f"Data leakage detected: identities appear in both validation and test splits: {sorted(overlap_ids)}"
        )

    gallery_paths = {s.image_path for s in samples if s.role == "gallery"}
    query_paths = {s.image_path for s in samples if s.role == "query"}
    overlap_paths = gallery_paths & query_paths
    if overlap_paths:
        raise ValueError(
            f"Data leakage detected: image paths shared between gallery and query roles: {sorted(overlap_paths)}"
        )


def summarize_scores(scores: list[float]) -> dict[str, float]:
    """Compute summary statistics for a score distribution."""
    if not scores:
        return {"count": 0, "min": 0.0, "p05": 0.0, "median": 0.0, "mean": 0.0, "std": 0.0, "p95": 0.0, "max": 0.0}
    arr = np.array(scores, dtype=np.float64)
    return {
        "count": len(scores),
        "min": float(np.min(arr)),
        "p05": float(np.percentile(arr, 5)),
        "median": float(np.median(arr)),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "p95": float(np.percentile(arr, 95)),
        "max": float(np.max(arr)),
    }


def compute_roc_and_threshold_metrics(
    genuine_scores: list[float],
    impostor_scores: list[float],
    thresholds: list[float] | None = None,
) -> dict:
    """Compute FAR, FRR, TAR at candidate cosine thresholds plus ROC curve and AUC."""
    if not genuine_scores or not impostor_scores:
        raise ValueError("Both genuine_scores and impostor_scores must be non-empty.")

    if thresholds is None:
        thresholds = [round(t * 0.05, 2) for t in range(1, 20)]

    threshold_table: list[dict[str, float]] = []
    for thr in thresholds:
        tp = sum(1 for s in genuine_scores if s >= thr)
        fn = len(genuine_scores) - tp
        fp = sum(1 for s in impostor_scores if s >= thr)
        tar = tp / len(genuine_scores)
        frr = fn / len(genuine_scores)
        far = fp / len(impostor_scores)
        threshold_table.append({
            "threshold": thr,
            "far": far,
            "frr": frr,
            "tar": tar,
            "tp": tp,
            "fp": fp,
            "fn": fn,
        })

    # Full ROC curve across all unique score cutoffs (descending)
    unique_cutoffs = sorted(set(genuine_scores + impostor_scores), reverse=True)
    roc_points: list[tuple[float, float]] = [(0.0, 0.0)]
    for cut in unique_cutoffs:
        far = sum(1 for s in impostor_scores if s >= cut) / len(impostor_scores)
        tar = sum(1 for s in genuine_scores if s >= cut) / len(genuine_scores)
        roc_points.append((far, tar))
    roc_points.append((1.0, 1.0))

    # Sort by FAR ascending, then TAR ascending for trapezoidal AUC
    roc_points.sort(key=lambda pt: (pt[0], pt[1]))
    auc = 0.0
    for i in range(1, len(roc_points)):
        x0, y0 = roc_points[i - 1]
        x1, y1 = roc_points[i]
        auc += (x1 - x0) * (y0 + y1) * 0.5

    return {
        "threshold_table": threshold_table,
        "roc_points": roc_points,
        "roc_auc": auc,
    }
