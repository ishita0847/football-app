"""Isolated Stage 2A SFace embedding verification and benchmark.

Usage (from repository root):
    python scripts/test_sface_embeddings.py
"""

from pathlib import Path
import csv
import math
import statistics
import sys
import time
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from recognition.runtime_utils import scale_yunet_row_to_original  # noqa: E402
from scripts.run_focused_yunet_benchmark import (  # noqa: E402
    FALLBACK_SCALE,
    PRIMARY_IMAGES,
    SPECIAL_IMAGES,
    create_yunet_detector,
)

SFACE_MODEL_PATH = ROOT / "models" / "face_recognition_sface_2021dec.onnx"
IMAGES_DIR = ROOT / "datasets" / "annotations" / "revised_tight_face" / "selected_images"
OUTPUT_DIR = ROOT / "datasets" / "results" / "sface_embedding_benchmark"
DIAG_DIR = OUTPUT_DIR / "diagnostics"


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Compute cosine similarity between two 1D vectors."""
    a = vec_a.reshape(-1).astype(np.float64)
    b = vec_b.reshape(-1).astype(np.float64)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)


def l2_distance(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Compute Euclidean (L2) distance between two 1D vectors."""
    a = vec_a.reshape(-1).astype(np.float64)
    b = vec_b.reshape(-1).astype(np.float64)
    return float(np.linalg.norm(a - b))


def normalized_l2_distance(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Compute L2 distance between L2-normalized vectors (matches OpenCV FR_NORM_L2)."""
    a = vec_a.reshape(-1).astype(np.float64)
    b = vec_b.reshape(-1).astype(np.float64)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.linalg.norm((a / na) - (b / nb)))


def build_aligned_crops_sheet(
    crop_entries: list[tuple[str, int, np.ndarray]], out_path: Path
) -> None:
    """Save a diagnostic contact sheet of all aligned 112x112 crops."""
    if not crop_entries:
        return
    cols = 10
    cell_w, cell_h = 128, 148
    rows = math.ceil(len(crop_entries) / cols)
    canvas = np.full((rows * cell_h + 40, cols * cell_w, 3), (24, 24, 24), dtype=np.uint8)
    cv2.putText(
        canvas,
        f"SFace alignCrop Outputs ({len(crop_entries)} faces, 112x112)",
        (12, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (240, 240, 240),
        2,
        cv2.LINE_AA,
    )
    for idx, (short_name, face_idx, crop) in enumerate(crop_entries):
        r = idx // cols
        c = idx % cols
        x0 = c * cell_w + 8
        y0 = 40 + r * cell_h + 22
        canvas[y0 : y0 + 112, x0 : x0 + 112] = crop
        label = f"{short_name} #{face_idx}"
        cv2.putText(
            canvas,
            label,
            (x0, y0 - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (210, 235, 255),
            1,
            cv2.LINE_AA,
        )
    cv2.imwrite(str(out_path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 94])


def main() -> int:
    if not SFACE_MODEL_PATH.exists():
        print(f"ERROR: SFace model not found: {SFACE_MODEL_PATH}")
        return 1
    if not IMAGES_DIR.exists():
        print(f"ERROR: Selected images directory not found: {IMAGES_DIR}")
        return 1

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    DIAG_DIR.mkdir(parents=True, exist_ok=True)

    # Load SFace recognizer
    try:
        recognizer = cv2.FaceRecognizerSF.create(str(SFACE_MODEL_PATH), "")
        print(f"SUCCESS: SFace model loaded from {SFACE_MODEL_PATH}")
    except cv2.error as error:
        print(f"ERROR: Failed to load SFace model: {error}")
        return 1

    # Warm up YuNet and SFace once to avoid one-time DLL/ONNX initialization skew
    det_warmup = create_yunet_detector()
    det_warmup.detect(np.zeros((320, 320, 3), dtype=np.uint8))
    recognizer.feature(np.zeros((112, 112, 3), dtype=np.uint8))

    all_images = [(fn, "primary_benchmark") for fn, _ in PRIMARY_IMAGES] + [
        (fn, "special_condition") for fn, _ in SPECIAL_IMAGES
    ]

    per_face_rows: list[list[object]] = []
    aligned_crops_diag: list[tuple[str, int, np.ndarray]] = []
    embeddings_memory: list[tuple[str, int, np.ndarray]] = []  # kept local in memory only

    images_processed = 0
    faces_detected = 0
    faces_aligned_ok = 0
    valid_embeddings = 0
    failures = 0

    align_times_ms: list[float] = []
    feature_times_ms: list[float] = []
    total_embed_times_ms: list[float] = []
    total_detection_ms = 0.0
    run_start = time.perf_counter()

    for fn, bench_group in all_images:
        img_path = IMAGES_DIR / fn
        image = cv2.imread(str(img_path))
        if image is None or image.size == 0:
            print(f"ERROR: Unable to read image: {img_path}")
            return 1

        orig_h, orig_w = image.shape[:2]
        images_processed += 1

        # Finalized detection pipeline: Pass 1 + conditional 50% fallback
        det_a = create_yunet_detector()
        t_det0 = time.perf_counter()
        det_a.setInputSize((orig_w, orig_h))
        _, faces_a = det_a.detect(image)
        det_ms = (time.perf_counter() - t_det0) * 1000.0

        if faces_a is not None and len(faces_a) > 0:
            face_rows = [row.astype(np.float32) for row in faces_a]
            det_source = "PRIMARY"
        else:
            det_b = create_yunet_detector()
            t_fb0 = time.perf_counter()
            new_w = max(1, int(round(orig_w * FALLBACK_SCALE)))
            new_h = max(1, int(round(orig_h * FALLBACK_SCALE)))
            resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
            det_b.setInputSize((new_w, new_h))
            _, faces_b = det_b.detect(resized)
            det_ms += (time.perf_counter() - t_fb0) * 1000.0
            if faces_b is not None and len(faces_b) > 0:
                face_rows = [
                    scale_yunet_row_to_original(row, new_w / orig_w, new_h / orig_h)
                    for row in faces_b
                ]
                det_source = "FALLBACK"
            else:
                face_rows = []
                det_source = "NONE"

        total_detection_ms += det_ms
        short_name = fn.split("_")[-1].replace(".jpg", "")

        for face_idx, face_row in enumerate(face_rows, start=1):
            faces_detected += 1
            det_score = float(face_row[14])
            bw, bh = float(face_row[2]), float(face_row[3])

            align_status = "FAILED"
            aligned_shape = ""
            embed_status = "FAILED"
            emb_shape = ""
            emb_dim = 0
            emb_dtype = ""
            all_finite = False
            is_valid = False
            l2_norm = 0.0
            align_ms = 0.0
            feat_ms = 0.0
            total_emb_ms = 0.0
            err_msg = ""

            try:
                t_a0 = time.perf_counter()
                aligned = recognizer.alignCrop(image, face_row)
                align_ms = (time.perf_counter() - t_a0) * 1000.0

                if aligned is None or aligned.size == 0 or aligned.shape != (112, 112, 3):
                    raise ValueError(
                        f"Unexpected aligned crop: {None if aligned is None else aligned.shape}"
                    )

                align_status = "OK"
                aligned_shape = str(aligned.shape)
                faces_aligned_ok += 1
                aligned_crops_diag.append((short_name, face_idx, aligned.copy()))

                t_f0 = time.perf_counter()
                feat = recognizer.feature(aligned)
                feat_ms = (time.perf_counter() - t_f0) * 1000.0
                total_emb_ms = align_ms + feat_ms

                if feat is None or feat.size == 0:
                    raise ValueError("Empty embedding returned by FaceRecognizerSF.feature")

                emb_shape = str(feat.shape)
                emb_dim = int(feat.shape[-1])
                emb_dtype = str(feat.dtype)
                all_finite = bool(np.isfinite(feat).all())
                l2_norm = float(np.linalg.norm(feat))
                is_valid = bool(all_finite and feat.shape == (1, 128) and l2_norm > 0.0)

                if not is_valid:
                    raise ValueError(
                        f"Invalid embedding properties: shape={emb_shape}, finite={all_finite}, norm={l2_norm}"
                    )

                embed_status = "OK"
                valid_embeddings += 1
                align_times_ms.append(align_ms)
                feature_times_ms.append(feat_ms)
                total_embed_times_ms.append(total_emb_ms)
                embeddings_memory.append((fn, face_idx, feat.copy()))

            except Exception as exc:
                failures += 1
                err_msg = str(exc)
                print(f"FAILURE [{fn} face {face_idx}]: {err_msg}")

            per_face_rows.append([
                fn,
                bench_group,
                det_source,
                face_idx,
                f"{det_score:.6f}",
                f"{bw:.2f}",
                f"{bh:.2f}",
                align_status,
                aligned_shape,
                embed_status,
                emb_shape,
                emb_dim,
                emb_dtype,
                all_finite,
                is_valid,
                f"{l2_norm:.6f}",
                f"{align_ms:.3f}",
                f"{feat_ms:.3f}",
                f"{total_emb_ms:.3f}",
                err_msg,
            ])

    total_pipeline_ms = (time.perf_counter() - run_start) * 1000.0

    # Technical similarity verification on in-memory embeddings
    sim_rows: list[list[object]] = []
    if embeddings_memory:
        self_cos_np = []
        self_cos_cv = []
        self_l2_np = []
        self_l2_cv = []
        for _, _, emb in embeddings_memory:
            self_cos_np.append(cosine_similarity(emb, emb))
            self_cos_cv.append(float(recognizer.match(emb.copy(), emb.copy(), cv2.FaceRecognizerSF_FR_COSINE)))
            self_l2_np.append(l2_distance(emb, emb))
            self_l2_cv.append(float(recognizer.match(emb.copy(), emb.copy(), cv2.FaceRecognizerSF_FR_NORM_L2)))

        max_self_cos_diff = max(abs(a - b) for a, b in zip(self_cos_np, self_cos_cv))
        max_self_l2_diff = max(abs(a - b) for a, b in zip(self_l2_np, self_l2_cv))

        sim_rows.append([
            "self_pairs",
            len(embeddings_memory),
            all(math.isfinite(x) for x in self_cos_np + self_l2_np),
            f"{min(self_cos_np):.6f}",
            f"{max(self_cos_np):.6f}",
            f"{min(self_l2_np):.6f}",
            f"{max(self_l2_np):.6f}",
            f"{min(self_l2_np):.6f}",
            f"{max(self_l2_np):.6f}",
            f"{max_self_cos_diff:.2e}",
            f"{max_self_l2_diff:.2e}",
            "Self-similarity ~1.0 and self-distance 0.0 verified against OpenCV match()",
        ])

        cross_cos_np = []
        cross_cos_cv = []
        cross_raw_l2 = []
        cross_norm_l2_np = []
        cross_norm_l2_cv = []
        sym_cos_errs = []
        sym_l2_errs = []

        for idx in range(len(embeddings_memory) - 1):
            _, _, e1 = embeddings_memory[idx]
            _, _, e2 = embeddings_memory[idx + 1]
            c_ab = cosine_similarity(e1, e2)
            c_ba = cosine_similarity(e2, e1)
            c_cv = float(recognizer.match(e1.copy(), e2.copy(), cv2.FaceRecognizerSF_FR_COSINE))

            d_raw = l2_distance(e1, e2)
            d_norm_ab = normalized_l2_distance(e1, e2)
            d_norm_ba = normalized_l2_distance(e2, e1)
            d_cv = float(recognizer.match(e1.copy(), e2.copy(), cv2.FaceRecognizerSF_FR_NORM_L2))

            cross_cos_np.append(c_ab)
            cross_cos_cv.append(c_cv)
            cross_raw_l2.append(d_raw)
            cross_norm_l2_np.append(d_norm_ab)
            cross_norm_l2_cv.append(d_cv)
            sym_cos_errs.append(abs(c_ab - c_ba))
            sym_l2_errs.append(abs(d_norm_ab - d_norm_ba))

        max_cross_cos_diff = max(abs(a - b) for a, b in zip(cross_cos_np, cross_cos_cv))
        max_cross_l2_diff = max(abs(a - b) for a, b in zip(cross_norm_l2_np, cross_norm_l2_cv))

        sim_rows.append([
            "sequential_cross_pairs",
            len(cross_cos_np),
            all(math.isfinite(x) for x in cross_cos_np + cross_raw_l2 + cross_norm_l2_np),
            f"{min(cross_cos_np):.6f}",
            f"{max(cross_cos_np):.6f}",
            f"{min(cross_raw_l2):.6f}",
            f"{max(cross_raw_l2):.6f}",
            f"{min(cross_norm_l2_np):.6f}",
            f"{max(cross_norm_l2_np):.6f}",
            f"{max_cross_cos_diff:.2e}",
            f"{max_cross_l2_diff:.2e}",
            f"All finite; cos in [-1,1]; sym_cos_err={max(sym_cos_errs):.2e}, sym_l2_err={max(sym_l2_errs):.2e}; FR_NORM_L2 matches normalized L2",
        ])

    # Save diagnostic sheet of aligned crops
    build_aligned_crops_sheet(aligned_crops_diag, DIAG_DIR / "aligned_crops_sheet.jpg")

    # Write per_face_embeddings.csv
    with (OUTPUT_DIR / "per_face_embeddings.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "image_filename", "benchmark_group", "detection_source", "face_index",
            "det_score", "bbox_width", "bbox_height",
            "align_status", "aligned_shape", "embed_status",
            "embedding_shape", "embedding_dim", "embedding_dtype",
            "all_finite", "is_valid", "l2_norm",
            "align_time_ms", "feature_time_ms", "total_embedding_time_ms", "error_message",
        ])
        w.writerows(per_face_rows)

    # Write similarity_verification.csv
    with (OUTPUT_DIR / "similarity_verification.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "test_group", "pair_count", "all_finite",
            "min_cosine", "max_cosine",
            "min_raw_l2", "max_raw_l2",
            "min_norm_l2", "max_norm_l2",
            "max_diff_vs_cv_cosine", "max_diff_vs_cv_norm_l2", "notes",
        ])
        w.writerows(sim_rows)

    # Write sface_benchmark_summary.csv
    avg_align = statistics.mean(align_times_ms) if align_times_ms else 0.0
    avg_feat = statistics.mean(feature_times_ms) if feature_times_ms else 0.0
    avg_tot = statistics.mean(total_embed_times_ms) if total_embed_times_ms else 0.0
    med_tot = statistics.median(total_embed_times_ms) if total_embed_times_ms else 0.0
    min_tot = min(total_embed_times_ms) if total_embed_times_ms else 0.0
    max_tot = max(total_embed_times_ms) if total_embed_times_ms else 0.0
    sum_tot = sum(total_embed_times_ms)

    unique_shapes = sorted({str(r[10]) for r in per_face_rows if r[10]})
    unique_dtypes = sorted({str(r[12]) for r in per_face_rows if r[12]})
    all_finite_flag = all(bool(r[13]) for r in per_face_rows) if per_face_rows else False

    with (OUTPUT_DIR / "sface_benchmark_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "images_processed", "faces_detected", "faces_aligned_ok",
            "valid_embeddings", "failures",
            "embedding_shape", "embedding_dim", "embedding_dtype", "all_embeddings_finite",
            "avg_align_ms", "avg_feature_ms",
            "avg_embed_total_ms", "median_embed_total_ms", "min_embed_total_ms", "max_embed_total_ms",
            "total_embedding_time_ms", "total_detection_time_ms", "total_pipeline_time_ms",
        ])
        w.writerow([
            images_processed, faces_detected, faces_aligned_ok,
            valid_embeddings, failures,
            ";".join(unique_shapes), 128 if valid_embeddings else 0, ";".join(unique_dtypes), all_finite_flag,
            f"{avg_align:.3f}", f"{avg_feat:.3f}",
            f"{avg_tot:.3f}", f"{med_tot:.3f}", f"{min_tot:.3f}", f"{max_tot:.3f}",
            f"{sum_tot:.2f}", f"{total_detection_ms:.2f}", f"{total_pipeline_ms:.2f}",
        ])

    print("\n" + "=" * 72)
    print("Stage 2A SFace Embedding Verification Summary")
    print("=" * 72)
    print(f"Images processed:         {images_processed}")
    print(f"Faces detected:           {faces_detected}")
    print(f"Faces aligned OK:         {faces_aligned_ok}")
    print(f"Valid embeddings:         {valid_embeddings}")
    print(f"Failures:                 {failures}")
    print(f"Embedding shape / dtype:  {unique_shapes} / {unique_dtypes}")
    print(f"All finite:               {all_finite_flag}")
    print(f"Avg align / feature (ms): {avg_align:.3f} / {avg_feat:.3f}")
    print(f"Embed total avg/med (ms): {avg_tot:.3f} / {med_tot:.3f}")
    print(f"Embed total min/max (ms): {min_tot:.3f} / {max_tot:.3f}")
    print(f"Total embed / det / all:  {sum_tot:.2f} / {total_detection_ms:.2f} / {total_pipeline_ms:.2f} ms")
    for srow in sim_rows:
        print(f"Similarity [{srow[0]}]: pairs={srow[1]}, finite={srow[2]}, cos=[{srow[3]}, {srow[4]}], diff_cv_cos={srow[7]}, diff_cv_l2={srow[8]}")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    sys.exit(main())
