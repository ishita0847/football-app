# Stage 4A — Group Photograph Recognition Pipeline Technical Report

> **Claims & Deployment Boundary:** No consented player enrollment or tournament matchday identity dataset exists yet. All real-photo diagnostics below use empty galleries (`gallery=()`) and report **detection, quality, embedding extraction, and runtime behavior only**. Matching and assignment tests use strictly synthetic vectors and `syn_*` gallery IDs. Official LFW performance (`99.15% ± 0.47%`) does not measure football tournament accuracy, and no production threshold (including LFW's `0.3120`) is adopted here.

## 1. Architecture & Shared Modules

Stage 4A factors shared image validation, YuNet detection + conditional fallback, and SFace alignment/embedding into a shared internal layer so Stage 3A (`enrollment.py`) and Stage 4A (`group_recognition.py`) share zero duplicate logic:

| Path | Responsibility |
|---|---|
| [`recognition/pipeline_common.py`](../recognition/pipeline_common.py) | Shared input validation (format, magic bytes, size/bounds, dtype, BGR/BGRA), YuNet detection (`0.90 / 0.30 / 5000`) + conditional 50% fallback, SFace `alignCrop` + `feature` + `normalize_embedding` |
| [`recognition/gallery.py`](../recognition/gallery.py) | `EnrolledPlayerRecord`, `GalleryConfig`, `ValidatedPlayerGallery`, `build_validated_gallery` (in-memory validation, non-mutation, configurable duplicate `player_id` / multi-template handling) |
| [`recognition/group_recognition.py`](../recognition/group_recognition.py) | `GroupRecognitionPipeline`, `GroupRecognitionConfig`, `GroupMatchingConfig`, `GROUP_DEFAULT_QUALITY_CONFIG`, global 1-to-1 assignment, per-face statuses, `to_public_dict()` |
| [`recognition/enrollment.py`](../recognition/enrollment.py) | Refactored cleanly to call `pipeline_common.py` with 100% backward-compatible Stage 3A API and defaults |
| [`recognition/__init__.py`](../recognition/__init__.py) | Unified public package exports for backend integration |
| [`recognition/tests/test_group_recognition.py`](../recognition/tests/test_group_recognition.py) | 10 test methods covering all 20 Stage 4A requirements |
| [`scripts/run_stage4a_group_benchmark.py`](../scripts/run_stage4a_group_benchmark.py) | Football group photo benchmark and synthetic assignment visual audit |

## 2. Processing Sequence

1. **Gallery Validation (`build_validated_gallery`):** Accepts `EnrolledPlayerRecord(player_id, embedding, display_name, metadata)` in memory. Supports empty galleries cleanly; rejects empty `player_id`, wrong dimensions (`!= 128`), `NaN`/`Inf`, and zero-norm embeddings; supports either strict duplicate rejection (`allow_multiple_embeddings_per_player=False`) or multi-template grouping (`allow_multiple_embeddings_per_player=True`, scoring each player via max cosine similarity across templates).
2. **Input Validation (`decode_image_bytes` / `read_image_path` / `validate_and_prepare_image_array`):** Checks extension (`.jpg`, `.jpeg`, `.png`, `.webp`, `.bmp`), container magic bytes, `<= 20 MB` file size, `[64..4096]` px bounds, `uint8` dtype, and `3`-channel BGR (or `4`-channel BGRA → BGR). Rejects invalid inputs as `invalid_image`.
3. **Multi-Face YuNet Detection + Conditional Fallback:** Runs unmodified YuNet (`0.90 / 0.30 / 5000`); runs 50% `INTER_AREA` resize fallback only if Pass 1 yields `0` detections, mapping boxes & 5 landmarks back to original coordinates. Detections are sorted deterministically by `(round(y, 2), round(x, 2), -round(confidence, 6))`. Zero faces returns overall `status="not_detected"`.
4. **Independent Per-Face Quality Assessment (`assess_face_quality`):** Evaluates every detected face without dropping failures. Because team photographs (`~1024 px` wide with 10–24 players) contain `~24–45 px` player faces whereas Stage 3A close-up enrollment expects `>= 64 px`, `GroupRecognitionConfig` uses a separate provisional `GROUP_DEFAULT_QUALITY_CONFIG` (`min_face_width_px=24.0`, `min_face_height_px=24.0`, `min_inter_eye_px=10.0`, `min_laplacian_variance=20.0`) while leaving Stage 3A `EnrollmentConfig` (`64 px`) unchanged.
5. **Isolated Per-Face SFace Extraction:** Quality-failed faces are retained with `embedding_status="skipped_quality_failed"` and explicit `quality.reason_code`. Each quality-approved face runs `alignCrop` (`112x112x3 uint8`) → `feature()` → `normalize_embedding()` independently; any single-face alignment/embedding failure sets `embedding_status="failed"` without interrupting remaining faces.
6. **Cosine Candidate Ranking:** Each embedded face is scored against all gallery players using `cosine_similarity()` without mutating caller arrays, keeping `top_k_candidates` (default `3`) sorted deterministically by `(-round(sim, 9), player_id)`.

## 3. Global Deterministic One-to-One Assignment Algorithm

Implemented in `_solve_one_to_one_assignment()` via `scipy.optimize.linear_sum_assignment`:
- Builds an $F \times (P + F)$ benefit matrix across $F$ valid embedded faces and $P$ enrolled players:
  - Left $P$ player columns contain positive benefit `(sim - eligible_floor) + 1e-6` when `sim >= eligible_floor`, else `-1e9`.
  - Right $F$ diagonal self-columns have benefit `0.0`, allowing any face without sufficient similarity to remain unassigned cleanly (never forcing bad matches).
- Minimizes negative benefit via `linear_sum_assignment(-benefit)`, guaranteeing every `player_id` is assigned to at most one face while maximizing total similarity globally across the team photo.
- **Limitations:** Assumes at most one valid detection per player in a single photograph and requires calibrated domain thresholds (`experimental_verification_threshold`, `experimental_ambiguity_margin`) before classifying `verified_candidate`.

## 4. Recognition Status & Failure Handling

| Status | Meaning | Assignment / Failure Handling |
|---|---|---|
| `verified_candidate` | AI suggestion meeting configured experimental verification threshold, intra-face margin, and uncontested player check | `assignment_status="assigned"` (`experimental_verification_threshold` defaults to `None`, disabling `verified_candidate` in uncalibrated mode) |
| `unsure` | Uncertain/ambiguous/contested match, uncalibrated mode, or unusable detected face | Covers `uncalibrated_matching_threshold`, `ambiguous_candidate_scores`, `competing_detections_for_player`, `below_verification_threshold_margin`, plus detected faces with `skipped_quality_failed` or `failed` embedding (explicit `reason_code` preserved; never mislabeled `unrecognized`) |
| `unrecognized` | Quality-approved embedded face with empty gallery or best similarity below experimental unsure floor | `assignment_status="unassigned"`, `reason_code="empty_gallery"` or `"no_candidate_above_threshold"` |
| `not_detected` | Zero faces detected across primary and fallback passes | Never implies player absence; overall `status="not_detected"` |

## 5. Error Handling & Threshold Limitations

- Corrupted files/bytes, invalid dtypes/channels, and malformed arrays return `GroupRecognitionResult(status="invalid_image", ...)`.
- Gallery shape/NaN/Inf/zero-norm errors raise explicit `ValueError` prior to matching.
- **Uncalibrated threshold safeguard:** `GroupMatchingConfig.experimental_verification_threshold` defaults to `None`; until calibrated on consented football enrollment vs matchday team photographs, the pipeline refuses to claim `verified_candidate`.

## 6. Test Results & Diagnostic Football Benchmark

### Automated Tests (`pytest -v recognition/tests/`)
- **`20/20` passed (`5.47s`):** `10/10` Stage 3A tests (`test_enrollment_pipeline.py`) + `10/10` Stage 4A tests (`test_group_recognition.py`), verifying all 20 required Stage 4A test scenarios (invalid images, empty/invalid galleries, duplicate player IDs, fallback coordinate mapping, isolated quality/embedding failures, ranking, ambiguity, competing faces, 1-to-1 global assignment, privacy redaction, and determinism).

### Football Photograph Pipeline Benchmark ([`scripts/run_stage4a_group_benchmark.py`](../scripts/run_stage4a_group_benchmark.py))
Executed across all `20` existing `datasets/sample/36_Football_*.jpg` images (`gallery=()`, zero real or synthetic identity claims):

| Metric | Measured Result (`GROUP_DEFAULT_QUALITY_CONFIG`) |
|---|---:|
| Football images processed | `20` (`0` invalid, `0` zero-detection) |
| Total faces detected | `218` (using `0.90 / 0.30 / 5000`, `0` fallback triggers) |
| Quality-approved faces | `141` (`64.68%` of detected) |
| Quality-failed faces | `77` (`face_too_small=68`, `excessive_head_yaw_or_profile=8`, `low_face_contrast=1`) |
| Successful embeddings | `141 / 141` (`100.0%` of quality-approved) |
| Embedding extraction failures | `0` |
| Total detection time / mean per image | `2,277.6 ms` / `113.88 ms/image` |
| Total quality assessment time | `176.9 ms` (`0.81 ms/face`) |
| Total alignment time (`alignCrop`) | `37.7 ms` (`0.27 ms/face`) |
| Total SFace embedding time | `5,394.5 ms` (`38.26 ms/embedding`) |
| Sum per-image processing time / mean | `8,358.4 ms` / `417.92 ms/image` |

Diagnostic outputs saved (no raw embeddings stored):
- [`datasets/results/stage4a_group_recognition/football_benchmark_summary.csv`](../datasets/results/stage4a_group_recognition/football_benchmark_summary.csv)
- [`datasets/results/stage4a_group_recognition/football_benchmark_per_image.csv`](../datasets/results/stage4a_group_recognition/football_benchmark_per_image.csv)
- [`datasets/results/stage4a_group_recognition/football_quality_failures_summary.csv`](../datasets/results/stage4a_group_recognition/football_quality_failures_summary.csv)
- [`datasets/results/stage4a_group_recognition/contact_sheet_football.jpg`](../datasets/results/stage4a_group_recognition/contact_sheet_football.jpg) & [`football_annotated/`](../datasets/results/stage4a_group_recognition/football_annotated/)
- [`datasets/results/stage4a_group_recognition/synthetic_matching_demo/synthetic_assignment_audit.png`](../datasets/results/stage4a_group_recognition/synthetic_matching_demo/synthetic_assignment_audit.png) (separate synthetic-vector demo)

## 7. Privacy Considerations & Next Requirements

- Embeddings remain strictly in local variables during matching, are absent from `GroupRecognitionResult`, `DetectedFaceRecognitionRecord`, `to_public_dict()`, logs, and CSVs, and cannot be accessed from frontend payloads.
- **Required before tournament deployment:**
  1. Collect consented enrollment portraits paired with real matchday team photographs (various distances, lighting, helmets/headgear, blur, and off-angle poses).
  2. Calibrate `GroupMatchingConfig` (`experimental_verification_threshold`, `experimental_unsure_floor`, `experimental_ambiguity_margin`) and refine `GROUP_DEFAULT_QUALITY_CONFIG` empirically on small/distant team faces (`20–35 px`).
  3. Integrate with `backend/` (FastAPI, encrypted storage, guardian consent) and `mobile/` (referee review UI allowing manual confirmation/correction).
