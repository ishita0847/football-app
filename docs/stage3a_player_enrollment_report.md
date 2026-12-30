# Stage 3A — Player Face Enrollment Pipeline Technical Report

> **Integration Boundary:** This module implements the stateless technical recognition layer under `recognition/`. No database persistence, FastAPI endpoints, Flutter UI changes, threshold calibration, or consented player photographs exist in this stage. LFW accuracy metrics from Stage 2C.2 (`99.15% ± 0.47%`) do not represent tournament enrollment or attendance matching accuracy.

## 1. Modules & Files Created / Modified

| Path | Purpose |
|---|---|
| [`recognition/__init__.py`](../recognition/__init__.py) | Clean public package API for trusted backend callers |
| [`recognition/enrollment.py`](../recognition/enrollment.py) | `PlayerEnrollmentPipeline`, `EnrollmentConfig`, `EnrollmentResult`, `enroll_player_face` |
| [`recognition/quality.py`](../recognition/quality.py) | Configurable `QualityConfig`, `FaceQualityResult`, `assess_face_quality` |
| [`recognition/duplicates.py`](../recognition/duplicates.py) | Uncalibrated candidate ranking utility (`EnrolledIdentityRecord`, `find_duplicate_candidates`) |
| [`recognition/tests/test_enrollment_pipeline.py`](../recognition/tests/test_enrollment_pipeline.py) | Automated unit and sample-image integration test suite |
| [`docs/stage3a_player_enrollment_report.md`](./stage3a_player_enrollment_report.md) | This Stage 3A architecture and engineering report |

Reused without duplication from existing verified modules:
- `scripts/run_focused_yunet_benchmark.py`: `create_yunet_detector()`, `SCORE_THRESHOLD = 0.90`, `NMS_THRESHOLD = 0.30`, `TOP_K = 5000`, `FALLBACK_SCALE = 0.50`
- `scripts/test_sface_embeddings.py`: `scale_yunet_row_to_original()`
- `scripts/sface_matching_utils.py`: `EMBEDDING_DIM = 128`, `normalize_embedding()`, `cosine_similarity()`

## 2. Pipeline Architecture & Processing Sequence

```text
Registration Photo (path / bytes / BGR(A) array)
  │
  ├─► [1. Input Validation]
  │     format (.jpg/.jpeg/.png/.webp/.bmp) + magic bytes + byte limit (20 MB)
  │     + decode + uint8 + 3/4 channels + min/max dimensions (64..4096 px)
  │     ── fail ──► status="invalid_image", embedding=None
  │
  ├─► [2. YuNet Detection + Conditional 50% Fallback]
  │     Pass 1: original resolution (0.90 / 0.30 / 5000)
  │     Pass 2 (only if Pass 1 == 0 faces): 50% INTER_AREA + coordinate scaling
  │     ├── 0 faces ──► status="no_face_detected", embedding=None
  │     └── >1 faces ─► status="multiple_faces_detected", embedding=None (never auto-selects)
  │
  ├─► [3. Provisional Face Quality Assessment] (single face only)
  │     bbox bounds, aspect ratio, size >= 64x64 px, eye distance >= 20 px,
  │     5-landmark bounds, roll/yaw/pitch checks, brightness/contrast/clipping, blur
  │     ── fail ──► status="face_quality_failed", embedding=None
  │
  ├─► [4. SFace Alignment]
  │     recognizer.alignCrop(image_bgr, face_row) -> verified (112, 112, 3) uint8
  │     ── fail ──► status="embedding_failed", reason_code="alignment_failed", embedding=None
  │
  └─► [5. SFace Embedding & Safe Normalization]
        recognizer.feature(aligned) -> normalize_embedding() -> 128-D float32 unit vector
        ── invalid/NaN/zero-norm ──► status="embedding_failed", embedding=None
        ── valid ──► status="enrollment_ready", reason_code="ok", embedding=(128,) float32
```

## 3. Status & Reason Codes

| `status` | Meaning | `embedding` Returned | Representative `reason_code` Values |
|---|---|---|---|
| `enrollment_ready` | Valid single face passed quality checks & embedded | `(128,)` `float32` L2-unit array | `ok` |
| `invalid_image` | File/bytes/array failed structural or format checks | `None` | `file_not_found`, `empty_image`, `unsupported_format`, `unsupported_or_corrupted_format`, `corrupted_or_unreadable_image`, `unsupported_image_dtype`, `unsupported_channel_count`, `invalid_image_dimensions`, `image_dimensions_too_small`, `image_too_large` |
| `no_face_detected` | Primary and 50% fallback both returned 0 faces | `None` | `no_face_detected` |
| `multiple_faces_detected` | More than one face detected; rejected for re-capture | `None` | `multiple_faces_detected` |
| `face_quality_failed` | Single face rejected by provisional quality checks | `None` | `invalid_face_detection`, `invalid_face_dimensions`, `face_partially_out_of_bounds`, `invalid_face_aspect_ratio`, `face_too_small`, `landmarks_out_of_bounds_or_occluded`, `excessive_head_roll`, `excessive_head_yaw_or_profile`, `excessive_head_pitch`, `face_too_dark`, `face_overexposed`, `low_face_contrast`, `face_too_blurry` |
| `embedding_failed` | `alignCrop` invalid or raw vector invalid/NaN/zero-norm | `None` | `alignment_failed`, `invalid_embedding` |

## 4. Provisional Quality Checks & Thresholds

All defaults in [`QualityConfig`](../recognition/quality.py) are **provisional baseline guards** documented below; none are claimed as tournament-validated thresholds:

| Check | Parameter(s) | Provisional Value | Rationale |
|---|---|---|---|
| Minimum face size | `min_face_width_px`, `min_face_height_px`, `min_inter_eye_px` | `64.0 px`, `64.0 px`, `20.0 px` | Limits heavy upscaling artifacts before `112x112` SFace alignment |
| Box visibility & aspect | `min_visible_box_ratio`, `min_aspect_ratio..max_aspect_ratio` | `>= 0.85`, `[0.45, 1.35]` | Prevents edge-clipped or malformed crops |
| Landmark bounds | `landmark_box_margin_ratio` | `0.15` | Flags severe occlusion or corrupted 5-point landmark estimates |
| Head roll (eye tilt) | `max_roll_deg` | `+/- 25.0 deg` | Avoids extreme in-plane rotation during enrollment |
| Yaw asymmetry proxy | `max_yaw_asymmetry` (`\|d_RE - d_LE\| / (d_RE + d_LE)`) | `<= 0.45` | Filters side-profile enrollment submissions |
| Vertical pitch proxy | `min_pitch_ratio..max_pitch_ratio` | `[0.10, 0.90]` | Filters extreme upward/downward head tilt |
| Brightness & exposure | `min_brightness..max_brightness`, `min_contrast_std`, `max_dark_clip_ratio`, `max_bright_clip_ratio` | `[40, 220]`, `>= 18.0`, `<= 0.50`, `<= 0.45` | Filters silhouettes, washed-out glare, and flat low-contrast ROIs |
| Blur (Laplacian var) | `min_laplacian_variance` on `112x112` grayscale ROI | `>= 45.0` | Standardized scale check separating focused portraits from severe blur |

## 5. Duplicate Comparison Preparation (`recognition/duplicates.py`)

`find_duplicate_candidates(new_embedding, existing_records, top_k=5, review_min_similarity=None)` compares a candidate embedding against enrolled identity vectors using `normalize_embedding()` and `cosine_similarity()` without mutating inputs.
- Returns ranked `DuplicateCandidate(identity_id, cosine_similarity, label)` objects with `decision_mode="review_only_uncalibrated"`.
- Intentionally adopts **no automatic duplicate rejection threshold** until calibrated on consented target-application images.

## 6. Biometric Privacy & Security Handling (Minors)

- **No raw photo retention:** Images are validated and decoded in memory only; nothing is written to disk.
- **No embedding serialization or logging:** Neither CSV, JSON, logs, nor `EnrollmentResult.__repr__()` expose raw embedding numbers (`embedding=<float32[128]>`).
- **Frontend isolation:** `EnrollmentResult.to_public_dict()` strips `embedding` completely so Flutter/public responses only see status, reason code, quality diagnostics, face count, and dimension.
- **Storage independence:** Consent records, role checks, and database encryption/storage belong in `backend/`.

## 7. Verification Coverage

- Automated suite [`recognition/tests/test_enrollment_pipeline.py`](../recognition/tests/test_enrollment_pipeline.py): **10/10** test methods covering all 15 Stage 3A test scenarios (real single-face portraits, 128-D normalized float32 output, BGRA PNG decode, empty/corrupted/unsupported/oversized inputs, 0-face and multi-face rejections, quality failure reason codes, invalid/NaN/Inf/zero-norm embedding rejection, non-mutation, conditional fallback, zero embedding on failure, and duplicate candidate ranking).
- Sample benchmark image check across all `11` images in `datasets/annotations/revised_tight_face/selected_images/` confirmed: `4` single clear/helmeted portraits ready (`55_69`, `55_527`, `55_1029`, `46_251` via conditional fallback), `1` angled action face rejected (`36_218`: `excessive_head_yaw_or_profile`), and `6` group photos rejected as `multiple_faces_detected`.

## 8. Limitations & Next Requirements Before Production

1. **No consented player dataset:** Quality cutoffs (`QualityConfig`), duplicate-check thresholds, and tournament matching thresholds cannot be calibrated until authorized player enrollment and matchday photos are collected.
2. **Occlusion & headgear sensitivity:** 5-point YuNet landmark checks cannot reliably detect partial facial coverings (masks, chinstraps, sunglasses, visor shadows) or distinguish helmeted faces like `46_Jockey_Jockey_46_251.jpg` from uncovered faces.
3. **Backend integration pending:** FastAPI upload authentication, guardian consent verification, encrypted embedding persistence, and review workflows remain for backend integration.
