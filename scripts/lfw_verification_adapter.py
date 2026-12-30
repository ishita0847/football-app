"""Minimal pair-verification adapter for official LFW protocols.

Preserves LFW's native pairwise verification definition (pairsDevTrain.txt,
pairsDevTest.txt, and pairs.txt 10-fold cross-validation) without altering the
core normalization, similarity, or ROC calculation utilities in
scripts/sface_matching_utils.py.
"""

from dataclasses import dataclass
from pathlib import Path
import csv
import math
import statistics
import sys
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_focused_yunet_benchmark import (  # noqa: E402
    FALLBACK_SCALE,
    create_yunet_detector,
)
from scripts.sface_matching_utils import (  # noqa: E402
    compute_roc_and_threshold_metrics,
    cosine_similarity,
    normalize_embedding,
    normalized_l2_distance,
    summarize_scores,
)
from scripts.test_sface_embeddings import scale_yunet_row_to_original  # noqa: E402

AMBIGUITY_MARGIN_PX = 20.0
OFF_CENTER_THRESHOLD_PX = 35.0

REQUIRED_LFW_PAIR_COLUMNS = {
    "protocol",
    "fold",
    "pair_index",
    "is_same",
    "identity_1",
    "image_1",
    "identity_2",
    "image_2",
}


@dataclass(frozen=True)
class LFWPairSample:
    protocol: str
    fold: int
    pair_index: int
    is_same: int
    identity_1: str
    image_1: str
    identity_2: str
    image_2: str


def parse_official_lfw_pairs_file(
    pairs_file: Path,
    protocol_name: str,
    has_folds: bool,
    images_root: Path | None = None,
) -> list[LFWPairSample]:
    """Parse an official LFW pairs file (pairs.txt, pairsDevTrain.txt, pairsDevTest.txt)."""
    lines = [ln.strip() for ln in pairs_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not lines:
        raise ValueError(f"Empty LFW pairs file: {pairs_file}")

    header = lines[0].split()
    if has_folds:
        if len(header) != 2:
            raise ValueError(f"Expected '<folds> <pairs_per_half>' header in {pairs_file}, got: {lines[0]}")
        num_folds = int(header[0])
        half_size = int(header[1])
        expected_total = num_folds * 2 * half_size
    else:
        if len(header) != 1:
            raise ValueError(f"Expected '<pairs_per_half>' header in {pairs_file}, got: {lines[0]}")
        half_size = int(header[0])
        expected_total = 2 * half_size

    samples: list[LFWPairSample] = []
    for idx, ln in enumerate(lines[1:]):
        parts = ln.split("\t")
        if len(parts) == 3:
            id1, idx1, idx2 = parts[0], int(parts[1]), int(parts[2])
            id2 = id1
            img1 = f"{id1}/{id1}_{idx1:04d}.jpg"
            img2 = f"{id2}/{id2}_{idx2:04d}.jpg"
            is_same = 1
        elif len(parts) == 4:
            id1, idx1, id2, idx2 = parts[0], int(parts[1]), parts[2], int(parts[3])
            img1 = f"{id1}/{id1}_{idx1:04d}.jpg"
            img2 = f"{id2}/{id2}_{idx2:04d}.jpg"
            is_same = 0
        else:
            raise ValueError(f"Malformed pair line {idx + 2} in {pairs_file}: {ln}")

        if images_root is not None:
            for rel in (img1, img2):
                if not (images_root / rel).exists():
                    raise FileNotFoundError(f"Missing image referenced by {pairs_file.name}: {rel}")

        fold = (idx // (2 * half_size)) + 1 if has_folds else 1
        samples.append(
            LFWPairSample(
                protocol=protocol_name,
                fold=fold,
                pair_index=idx + 1,
                is_same=is_same,
                identity_1=id1,
                image_1=img1,
                identity_2=id2,
                image_2=img2,
            )
        )

    if len(samples) != expected_total:
        raise ValueError(f"{pairs_file.name}: expected {expected_total} pairs, parsed {len(samples)}")
    return samples


def write_lfw_pairs_manifest(pairs: list[LFWPairSample], manifest_path: Path) -> None:
    """Write normalized LFW pair definitions to CSV."""
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["protocol", "fold", "pair_index", "is_same", "identity_1", "image_1", "identity_2", "image_2"])
        for p in pairs:
            w.writerow([p.protocol, p.fold, p.pair_index, p.is_same, p.identity_1, p.image_1, p.identity_2, p.image_2])


def load_lfw_pairs_manifest(manifest_path: Path, protocol_filter: str | None = None) -> list[LFWPairSample]:
    """Load official LFW pairs from CSV manifest, optionally filtered by protocol."""
    with manifest_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"Empty LFW pairs manifest: {manifest_path}")
        missing = REQUIRED_LFW_PAIR_COLUMNS - set(reader.fieldnames)
        if missing:
            raise ValueError(f"LFW pairs manifest missing columns: {sorted(missing)}")

        out: list[LFWPairSample] = []
        for row in reader:
            proto = row["protocol"].strip()
            if protocol_filter is not None and proto != protocol_filter:
                continue
            out.append(
                LFWPairSample(
                    protocol=proto,
                    fold=int(row["fold"]),
                    pair_index=int(row["pair_index"]),
                    is_same=int(row["is_same"]),
                    identity_1=row["identity_1"].strip(),
                    image_1=row["image_1"].strip(),
                    identity_2=row["identity_2"].strip(),
                    image_2=row["image_2"].strip(),
                )
            )
    return out


@dataclass(frozen=True)
class TargetSelectionResult:
    """Result and ambiguity diagnostics for selecting a target face in an LFW crop."""

    selected_row: np.ndarray | None
    num_detected_faces: int
    valid_geometry_faces: int
    invalid_box_count: int
    selection_method: str
    selected_index: int | None
    selected_confidence: float | None
    selected_center_distance: float | None
    second_closest_center_distance: float | None
    distance_margin: float | None
    highest_confidence_index: int | None
    differs_from_confidence_selection: bool
    is_ambiguous: bool
    ambiguity_reason: str
    candidates: tuple[dict, ...]


def select_center_target_face(
    face_rows: list[np.ndarray] | np.ndarray | None,
    image_width: int,
    image_height: int,
    ambiguity_margin_px: float = AMBIGUITY_MARGIN_PX,
    off_center_threshold_px: float = OFF_CENTER_THRESHOLD_PX,
) -> TargetSelectionResult:
    """Select the face closest to the image center, falling back to confidence if needed.

    Deterministic tie-breaking: smallest center distance -> highest confidence -> earliest index.
    """
    if face_rows is None or len(face_rows) == 0:
        return TargetSelectionResult(
            selected_row=None,
            num_detected_faces=0,
            valid_geometry_faces=0,
            invalid_box_count=0,
            selection_method="none",
            selected_index=None,
            selected_confidence=None,
            selected_center_distance=None,
            second_closest_center_distance=None,
            distance_margin=None,
            highest_confidence_index=None,
            differs_from_confidence_selection=False,
            is_ambiguous=False,
            ambiguity_reason="",
            candidates=(),
        )

    rows = [np.asarray(r, dtype=np.float32).reshape(-1) for r in face_rows]
    num_faces = len(rows)
    valid_img_dims = (
        isinstance(image_width, (int, float, np.integer, np.floating))
        and isinstance(image_height, (int, float, np.integer, np.floating))
        and math.isfinite(float(image_width))
        and math.isfinite(float(image_height))
        and float(image_width) > 0.0
        and float(image_height) > 0.0
    )
    img_cx = float(image_width) / 2.0 if valid_img_dims else math.nan
    img_cy = float(image_height) / 2.0 if valid_img_dims else math.nan

    candidates: list[dict] = []
    valid_geom_entries: list[dict] = []
    valid_conf_entries: list[dict] = []
    invalid_box_count = 0

    for idx, row in enumerate(rows):
        if row.size < 15:
            invalid_box_count += 1
            candidates.append({"index": idx, "valid_geometry": False, "valid_confidence": False})
            continue

        x, y, w, h = (float(row[0]), float(row[1]), float(row[2]), float(row[3]))
        conf = float(row[14])
        conf_ok = math.isfinite(conf)
        geom_ok = (
            math.isfinite(x)
            and math.isfinite(y)
            and math.isfinite(w)
            and math.isfinite(h)
            and w > 0.0
            and h > 0.0
        )

        entry = {
            "index": idx,
            "row": row,
            "bbox": [x, y, w, h],
            "confidence": conf if conf_ok else None,
            "valid_geometry": geom_ok,
            "valid_confidence": conf_ok,
            "center_x": (x + w / 2.0) if geom_ok else None,
            "center_y": (y + h / 2.0) if geom_ok else None,
            "center_distance": (
                math.hypot((x + w / 2.0) - img_cx, (y + h / 2.0) - img_cy)
                if (geom_ok and valid_img_dims)
                else None
            ),
        }
        candidates.append(entry)
        if conf_ok:
            valid_conf_entries.append(entry)
        if geom_ok and valid_img_dims:
            valid_geom_entries.append(entry)
        if not geom_ok:
            invalid_box_count += 1

    highest_conf_idx = (
        max(
            valid_conf_entries,
            key=lambda e: (round(float(e["confidence"]), 9), -int(e["index"])),
        )["index"]
        if valid_conf_entries
        else None
    )

    if valid_geom_entries:
        ranked = sorted(
            valid_geom_entries,
            key=lambda e: (
                round(float(e["center_distance"]), 9),
                -round(float(e["confidence"]) if e["confidence"] is not None else -1e9, 9),
                int(e["index"]),
            ),
        )
        chosen = ranked[0]
        sel_dist = float(chosen["center_distance"])
        second_dist = float(ranked[1]["center_distance"]) if len(ranked) >= 2 else None
        margin = (second_dist - sel_dist) if second_dist is not None else None
        method = "single_face" if num_faces == 1 else "center_distance"

        reasons: list[str] = []
        if margin is not None and margin <= ambiguity_margin_px:
            reasons.append(f"close_center_margin:{margin:.2f}px<={ambiguity_margin_px:.1f}px")
        if num_faces > 1 and sel_dist > off_center_threshold_px:
            reasons.append(f"selected_off_center:{sel_dist:.2f}px>{off_center_threshold_px:.1f}px")

        return TargetSelectionResult(
            selected_row=chosen["row"],
            num_detected_faces=num_faces,
            valid_geometry_faces=len(valid_geom_entries),
            invalid_box_count=invalid_box_count,
            selection_method=method,
            selected_index=int(chosen["index"]),
            selected_confidence=chosen["confidence"],
            selected_center_distance=sel_dist,
            second_closest_center_distance=second_dist,
            distance_margin=margin,
            highest_confidence_index=highest_conf_idx,
            differs_from_confidence_selection=(
                highest_conf_idx is not None and int(chosen["index"]) != int(highest_conf_idx)
            ),
            is_ambiguous=bool(reasons),
            ambiguity_reason=";".join(reasons),
            candidates=tuple(
                {k: v for k, v in c.items() if k != "row"} for c in candidates
            ),
        )

    # Confidence fallback only when center-based selection cannot be applied
    if valid_conf_entries:
        chosen = max(
            valid_conf_entries,
            key=lambda e: (round(float(e["confidence"]), 9), -int(e["index"])),
        )
        return TargetSelectionResult(
            selected_row=chosen["row"],
            num_detected_faces=num_faces,
            valid_geometry_faces=0,
            invalid_box_count=invalid_box_count,
            selection_method="confidence_fallback",
            selected_index=int(chosen["index"]),
            selected_confidence=chosen["confidence"],
            selected_center_distance=None,
            second_closest_center_distance=None,
            distance_margin=None,
            highest_confidence_index=highest_conf_idx,
            differs_from_confidence_selection=False,
            is_ambiguous=(num_faces > 1),
            ambiguity_reason="center_selection_unavailable_used_confidence_fallback" if num_faces > 1 else "",
            candidates=tuple({k: v for k, v in c.items() if k != "row"} for c in candidates),
        )

    return TargetSelectionResult(
        selected_row=None,
        num_detected_faces=num_faces,
        valid_geometry_faces=0,
        invalid_box_count=invalid_box_count,
        selection_method="none",
        selected_index=None,
        selected_confidence=None,
        selected_center_distance=None,
        second_closest_center_distance=None,
        distance_margin=None,
        highest_confidence_index=None,
        differs_from_confidence_selection=False,
        is_ambiguous=False,
        ambiguity_reason="no_valid_detection_boxes",
        candidates=tuple({k: v for k, v in c.items() if k != "row"} for c in candidates),
    )


def detect_lfw_faces_with_fallback(
    image: np.ndarray,
    detector,
    fallback_detector=None,
) -> tuple[list[np.ndarray], int]:
    """Run unmodified YuNet primary detection + conditional 50% fallback."""
    if image is None or image.size == 0:
        return [], 0

    orig_h, orig_w = image.shape[:2]
    detector.setInputSize((orig_w, orig_h))
    _, faces_a = detector.detect(image)
    if faces_a is not None and len(faces_a) > 0:
        return [row.astype(np.float32) for row in faces_a], 0

    det_fb = fallback_detector if fallback_detector is not None else create_yunet_detector()
    new_w = max(1, int(round(orig_w * FALLBACK_SCALE)))
    new_h = max(1, int(round(orig_h * FALLBACK_SCALE)))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    det_fb.setInputSize((new_w, new_h))
    _, faces_b = det_fb.detect(resized)
    if faces_b is None or len(faces_b) == 0:
        return [], 1

    scaled_rows = [
        scale_yunet_row_to_original(row, new_w / orig_w, new_h / orig_h)
        for row in faces_b
    ]
    return scaled_rows, 1


def extract_lfw_target_embedding(
    image: np.ndarray,
    detector,
    recognizer,
    fallback_detector=None,
) -> tuple[str, np.ndarray | None, TargetSelectionResult | None, str]:
    """Detect faces, apply LFW center-based target selection, and extract normalized SFace embedding."""
    if image is None or image.size == 0:
        return "FTE", None, None, "Unreadable or empty image"

    orig_h, orig_w = image.shape[:2]
    face_rows, _ = detect_lfw_faces_with_fallback(image, detector, fallback_detector=fallback_detector)
    if not face_rows:
        return "FTD", None, select_center_target_face([], orig_w, orig_h), "Zero faces detected in primary and fallback passes"

    selection = select_center_target_face(face_rows, orig_w, orig_h)
    if selection.selected_row is None:
        return "FTD", None, selection, "No valid face bounding box selected"

    try:
        aligned = recognizer.alignCrop(image, selection.selected_row)
        if aligned is None or aligned.shape != (112, 112, 3):
            return "FTE", None, selection, "Invalid aligned crop returned by alignCrop"
        raw_feat = recognizer.feature(aligned)
        normed = normalize_embedding(raw_feat)
        return "OK", normed, selection, "OK"
    except Exception as exc:
        return "FTE", None, selection, f"Alignment/embedding error: {exc}"


def evaluate_lfw_pairs(
    pairs: list[LFWPairSample],
    images_root: Path,
    detector,
    recognizer,
    thresholds: list[float] | None = None,
) -> dict:
    """Evaluate official LFW pairs strictly in memory, keeping FTD and FTE separate.

    Uses center-based target face selection (`extract_lfw_target_embedding`) so
    multi-face LFW crops select the centered subject rather than bystanders.
    Each unique image referenced in `pairs` is embedded at most once in memory
    (no biometric embeddings are written to disk).
    """
    if not pairs:
        raise ValueError("No LFW pairs provided.")

    unique_imgs = sorted({p.image_1 for p in pairs} | {p.image_2 for p in pairs})
    embed_cache: dict[str, tuple[str, np.ndarray | None, TargetSelectionResult | None]] = {}
    img_ftd = 0
    img_fte = 0
    multi_face_imgs = 0
    ambiguous_imgs = 0

    for rel in unique_imgs:
        img = cv2.imread(str(images_root / rel))
        status, emb, sel, _ = extract_lfw_target_embedding(img, detector, recognizer)
        if status == "FTD":
            img_ftd += 1
        elif status == "FTE" or emb is None:
            status = "FTE"
            img_fte += 1
        if sel is not None and sel.num_detected_faces > 1:
            multi_face_imgs += 1
        if sel is not None and sel.is_ambiguous:
            ambiguous_imgs += 1
        embed_cache[rel] = (status, emb, sel)

    genuine_scores: list[float] = []
    impostor_scores: list[float] = []
    genuine_l2: list[float] = []
    impostor_l2: list[float] = []
    pair_ftd = 0
    pair_fte = 0
    pairs_with_ambiguous_img = 0
    fold_pairs: dict[int, list[tuple[int, float]]] = {}

    for p in pairs:
        s1, e1, sel1 = embed_cache[p.image_1]
        s2, e2, sel2 = embed_cache[p.image_2]
        if s1 == "FTD" or s2 == "FTD":
            pair_ftd += 1
            continue
        if s1 == "FTE" or s2 == "FTE" or e1 is None or e2 is None:
            pair_fte += 1
            continue

        if (sel1 is not None and sel1.is_ambiguous) or (sel2 is not None and sel2.is_ambiguous):
            pairs_with_ambiguous_img += 1

        cos = cosine_similarity(e1, e2)
        nl2 = normalized_l2_distance(e1, e2)
        fold_pairs.setdefault(p.fold, []).append((p.is_same, cos))
        if p.is_same == 1:
            genuine_scores.append(cos)
            genuine_l2.append(nl2)
        else:
            impostor_scores.append(cos)
            impostor_l2.append(nl2)

    roc_res = compute_roc_and_threshold_metrics(genuine_scores, impostor_scores, thresholds=thresholds)

    # 10-fold cross-validation accuracy when multiple folds exist (select best threshold on 9 folds, test on held-out fold)
    cv_accuracies: list[float] = []
    if len(fold_pairs) > 1:
        cand_thresholds = thresholds or [round(t * 0.02, 2) for t in range(-10, 50)]
        all_folds = sorted(fold_pairs.keys())
        for val_fold in all_folds:
            train_items = [item for f in all_folds if f != val_fold for item in fold_pairs[f]]
            val_items = fold_pairs[val_fold]
            best_thr = max(
                cand_thresholds,
                key=lambda t: sum(1 for lbl, sc in train_items if (1 if sc >= t else 0) == lbl),
            )
            acc = sum(1 for lbl, sc in val_items if (1 if sc >= best_thr else 0) == lbl) / len(val_items)
            cv_accuracies.append(acc)

    return {
        "total_pairs": len(pairs),
        "evaluated_pairs": len(genuine_scores) + len(impostor_scores),
        "pair_ftd": pair_ftd,
        "pair_fte": pair_fte,
        "pairs_with_ambiguous_img": pairs_with_ambiguous_img,
        "unique_images": len(unique_imgs),
        "unique_images_ok": len(unique_imgs) - img_ftd - img_fte,
        "unique_images_ftd": img_ftd,
        "unique_images_fte": img_fte,
        "multi_face_images": multi_face_imgs,
        "ambiguous_images": ambiguous_imgs,
        "genuine_dist": summarize_scores(genuine_scores),
        "impostor_dist": summarize_scores(impostor_scores),
        "genuine_l2_dist": summarize_scores(genuine_l2),
        "impostor_l2_dist": summarize_scores(impostor_l2),
        "roc_auc": roc_res["roc_auc"],
        "threshold_table": roc_res["threshold_table"],
        "cv_fold_count": len(cv_accuracies),
        "cv_mean_accuracy": statistics.mean(cv_accuracies) if cv_accuracies else None,
        "cv_std_accuracy": statistics.stdev(cv_accuracies) if len(cv_accuracies) > 1 else None,
    }
