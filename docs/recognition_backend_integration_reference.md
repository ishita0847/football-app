# Recognition Package — Source-Verified Backend Integration Reference

This reference documents the exact public Python interfaces, data structures, statuses, reason codes, serialization boundaries, and verified model artifacts of the `recognition` package in `football-app` so backend integration can be frozen accurately against the current codebase.

---

## 1. Package Readiness and Limitations

- **Implemented scope (`recognition/`):** Stateless, storage-agnostic Python pipelines covering Stage 3A single-player enrollment ([enrollment.py](file:///C:/Users/shravani/Documents/GitHub/football-app/recognition/enrollment.py), [quality.py](file:///C:/Users/shravani/Documents/GitHub/football-app/recognition/quality.py), [duplicates.py](file:///C:/Users/shravani/Documents/GitHub/football-app/recognition/duplicates.py)), Stage 4A validated gallery construction and group-photo recognition ([gallery.py](file:///C:/Users/shravani/Documents/GitHub/football-app/recognition/gallery.py), [group_recognition.py](file:///C:/Users/shravani/Documents/GitHub/football-app/recognition/group_recognition.py)), Stage 4B referee review/audit state machine ([review_contract.py](file:///C:/Users/shravani/Documents/GitHub/football-app/recognition/review_contract.py)), and Stage 4C end-to-end orchestration ([workflow.py](file:///C:/Users/shravani/Documents/GitHub/football-app/recognition/workflow.py)).
- **Runtime isolation:** Shared YuNet/SFace math and model loaders live inside [runtime_utils.py](file:///C:/Users/shravani/Documents/GitHub/football-app/recognition/runtime_utils.py) and [pipeline_common.py](file:///C:/Users/shravani/Documents/GitHub/football-app/recognition/pipeline_common.py); `recognition/` has zero runtime dependencies on `scripts/`.
- **Production threshold calibration status:** **Uncalibrated.** No consented tournament player dataset has been evaluated yet. `GroupMatchingConfig.experimental_verification_threshold` defaults to `None` (uncalibrated mode), `QualityConfig` thresholds are documented as provisional engineering baselines, and `find_duplicate_candidates()` operates in `decision_mode = "review_only_uncalibrated"`. Do not treat current defaults as production-calibrated recognition thresholds.
- **No persistence, auth, or transport layer:** `recognition/` does not implement FastAPI endpoints, databases, authentication/authorization, consent records, or file/object storage.
- **Human-in-the-loop requirement:** Recognition outputs are **suggestions only**. `RefereeReviewSession` initializes every face with zero confirmed attendance; attendance records are produced exclusively through explicit referee actions.
- **Cross-pipeline architectural note:**
  - `enroll_player_face(image_source, config=None)` and `recognize_group_photograph(image_source, gallery=(), config=None)` forward `bytes` without `filename`. Pass `filename` explicitly via `PlayerEnrollmentPipeline.enroll_from_bytes(..., filename=...)`, `GroupRecognitionPipeline.recognize_from_bytes(..., filename=...)`, or `AttendanceRecognitionOrchestrator` when filename-extension validation is desired.

---

## 2. Enrollment API

**Source files:** [enrollment.py](file:///C:/Users/shravani/Documents/GitHub/football-app/recognition/enrollment.py), [pipeline_common.py](file:///C:/Users/shravani/Documents/GitHub/football-app/recognition/pipeline_common.py), [quality.py](file:///C:/Users/shravani/Documents/GitHub/football-app/recognition/quality.py), [duplicates.py](file:///C:/Users/shravani/Documents/GitHub/football-app/recognition/duplicates.py), [__init__.py](file:///C:/Users/shravani/Documents/GitHub/football-app/recognition/__init__.py)

### 2.1 Configuration & Quality Types

- **`EnrollmentConfig`** ([enrollment.py#L50-L72](file:///C:/Users/shravani/Documents/GitHub/football-app/recognition/enrollment.py#L50-L72), `@dataclass(frozen=True)`):
  - `max_file_bytes: int = 20 * 1024 * 1024` (20 MiB)
  - `min_image_width: int = 64`
  - `min_image_height: int = 64`
  - `max_image_width: int = 4096`
  - `max_image_height: int = 4096`
  - `max_image_pixels: int = 16_777_216`
  - `allow_alpha_channel: bool = True`
  - `quality: QualityConfig = QualityConfig()`
  - Method: `to_validation_config(self) -> ImageValidationConfig`
- **`QualityConfig`** ([quality.py#L15-L44](file:///C:/Users/shravani/Documents/GitHub/football-app/recognition/quality.py#L15-L44), `@dataclass(frozen=True)`, provisional enrollment defaults):
  - `min_face_width_px: float = 64.0`, `min_face_height_px: float = 64.0`, `min_inter_eye_px: float = 20.0`
  - `min_aspect_ratio: float = 0.45`, `max_aspect_ratio: float = 1.35`, `min_visible_box_ratio: float = 0.85`
  - `min_laplacian_variance: float = 45.0`
  - `min_brightness: float = 40.0`, `max_brightness: float = 220.0`, `min_contrast_std: float = 18.0`, `max_dark_clip_ratio: float = 0.50`, `max_bright_clip_ratio: float = 0.45`
  - `max_roll_deg: float = 25.0`, `max_yaw_asymmetry: float = 0.45`, `min_pitch_ratio: float = 0.10`, `max_pitch_ratio: float = 0.90`, `landmark_box_margin_ratio: float = 0.15`
- **`FaceQualityResult`** ([quality.py#L47-L69](file:///C:/Users/shravani/Documents/GitHub/football-app/recognition/quality.py#L47-L69), `@dataclass(frozen=True)`):
  - Fields: `passed: bool`, `reason_code: str`, `detail: str`, `bbox_width_px: float`, `bbox_height_px: float`, `visible_box_ratio: float`, `inter_eye_px: float`, `laplacian_variance: float`, `mean_brightness: float`, `contrast_std: float`, `dark_clip_ratio: float`, `bright_clip_ratio: float`, `roll_deg: float`, `yaw_asymmetry: float`, `pitch_ratio: float`, `landmarks_within_box: bool`
  - Serializer: `to_dict(self) -> dict`

### 2.2 Result Type & Internal Embedding Access

- **`EnrollmentResult`** ([enrollment.py#L75-L114](file:///C:/Users/shravani/Documents/GitHub/football-app/recognition/enrollment.py#L75-L114), `@dataclass(frozen=True)`):
  - `status: str`
  - `reason_code: str`
  - `face_count: int`
  - `detection_confidence: float | None`
  - `face_quality: FaceQualityResult | None`
  - `used_fallback: bool`
  - `embedding_dimension: int | None` (`128` on success, `None` on failure)
  - `embedding: np.ndarray | None` (`shape == (128,)`, `dtype == np.float32`, L2-normalized **only** when `status == "enrollment_ready"`; `None` otherwise)
  - `processing_time_ms: float`
  - `to_public_dict(self) -> dict`: returns `{status, reason_code, face_count, detection_confidence, face_quality, used_fallback, embedding_dimension, processing_time_ms}` with **no `embedding` field**.
  - `__repr__(self) -> str`: redacts embedding values as `<float32[128]>`.
- **Internal backend retrieval of the embedding:**
  1. Check `result.status == STATUS_ENROLLMENT_READY` (`"enrollment_ready"`) and `result.embedding is not None`.
  2. Read `result.embedding` (`(128,)` `np.float32` unit-norm vector) and store a copy (`np.array(result.embedding, dtype=np.float32, copy=True)`) in backend private storage — **never** serialize `result.embedding` in API responses or logs.

### 2.3 Pipeline Class & Functions

- **`PlayerEnrollmentPipeline`** ([enrollment.py#L117-L267](file:///C:/Users/shravani/Documents/GitHub/football-app/recognition/enrollment.py#L117-L267)):
  - Constructor:
    ```python
    PlayerEnrollmentPipeline(
        config: EnrollmentConfig | None = None,
        detector=None,
        fallback_detector=None,
        recognizer=None,
    ) -> None
    ```
    - `detector`, `fallback_detector`, `recognizer` are optional injected OpenCV `FaceDetectorYN` / `FaceRecognizerSF` instances; lazily created from the verified ONNX files on first use if `None` (raises `FileNotFoundError` if `.onnx` is missing).
  - Methods:
    - `enroll_from_path(self, image_path: str | Path) -> EnrollmentResult`
    - `enroll_from_bytes(self, image_bytes: bytes, filename: str | None = None) -> EnrollmentResult`
    - `enroll_image(self, image: np.ndarray | None) -> EnrollmentResult`
- **`enroll_player_face`** ([enrollment.py#L270-L280](file:///C:/Users/shravani/Documents/GitHub/football-app/recognition/enrollment.py#L270-L280)):
  ```python
  enroll_player_face(
      image_source: str | Path | bytes | np.ndarray,
      config: EnrollmentConfig | None = None,
  ) -> EnrollmentResult
  ```
  - Note: instantiates a new `PlayerEnrollmentPipeline(config=config)` per call; for high-throughput backend requests, keep a reusable `PlayerEnrollmentPipeline` instance (or `AttendanceRecognitionOrchestrator`) and call `enroll_from_bytes()` / `enroll_from_path()` / `enroll_image()`.
- **Accepted image inputs & validation ([pipeline_common.py#L28-L135](file:///C:/Users/shravani/Documents/GitHub/football-app/recognition/pipeline_common.py#L28-L135)):**
  - `SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}`
  - Byte inputs validate both optional `filename` suffix and binary magic header (`JPEG`, `PNG`, `WEBP`, `BMP`).
  - Array inputs require non-empty 3-channel BGR `np.uint8` (or 4-channel BGRA `np.uint8` when `allow_alpha_channel=True`, converted via `cv2.COLOR_BGRA2BGR`). Grayscale (`ndim == 2`), non-`uint8`, empty, oversized, or undersized images return `STATUS_INVALID_IMAGE`.
- **Single-face enrollment rule:** Zero faces -> rejected (`STATUS_NO_FACE_DETECTED`). Two or more faces -> rejected (`STATUS_MULTIPLE_FACES_DETECTED`); enrollment never guesses a target face in a group photo.
- **Auxiliary uncalibrated duplicate-check helper ([duplicates.py#L24-L96](file:///C:/Users/shravani/Documents/GitHub/football-app/recognition/duplicates.py#L24-L96)):**
  - `EnrolledIdentityRecord(identity_id: str, embedding: np.ndarray, label: str | None = None)`
  - `find_duplicate_candidates(new_embedding: np.ndarray, existing_records: Sequence[EnrolledIdentityRecord], top_k: int = 5, review_min_similarity: float | None = None) -> DuplicateCheckResult`

---

## 3. Gallery API

**Source files:** [gallery.py](file:///C:/Users/shravani/Documents/GitHub/football-app/recognition/gallery.py), [runtime_utils.py#L56-L86](file:///C:/Users/shravani/Documents/GitHub/football-app/recognition/runtime_utils.py#L56-L86)

### 3.1 Signatures & Data Structures

- **`EnrolledPlayerRecord`** ([gallery.py#L21-L34](file:///C:/Users/shravani/Documents/GitHub/football-app/recognition/gallery.py#L21-L34), `@dataclass(frozen=True)`):
  - `player_id: str` (required, non-empty after `.strip()`)
  - `embedding: np.ndarray` (required)
  - `display_name: str | None = None`
  - `metadata: dict | None = None`
  - `__repr__()` redacts `embedding` as `<redacted>`.
- **`GalleryConfig`** ([gallery.py#L37-L41](file:///C:/Users/shravani/Documents/GitHub/football-app/recognition/gallery.py#L37-L41), `@dataclass(frozen=True)`):
  - `allow_multiple_embeddings_per_player: bool = True`
- **`ValidatedPlayerEntry`** ([gallery.py#L44-L57](file:///C:/Users/shravani/Documents/GitHub/football-app/recognition/gallery.py#L44-L57), `@dataclass(frozen=True)`):
  - `player_id: str`, `display_name: str | None`, `embeddings: tuple[np.ndarray, ...]`, `metadata: dict | None = None` (`__repr__` redacts embeddings).
- **`ValidatedPlayerGallery`** ([gallery.py#L60-L80](file:///C:/Users/shravani/Documents/GitHub/football-app/recognition/gallery.py#L60-L80), `@dataclass(frozen=True)`):
  - `entries: tuple[ValidatedPlayerEntry, ...] = field(default_factory=tuple)`
  - Properties: `player_count -> int`, `template_count -> int`
  - Serializer: `to_public_summary(self) -> dict` returning `{"player_count": ..., "template_count": ..., "player_ids": [...]}` (zero embeddings).
- **`build_validated_gallery`** ([gallery.py#L83-L125](file:///C:/Users/shravani/Documents/GitHub/football-app/recognition/gallery.py#L83-L125)):
  ```python
  build_validated_gallery(
      records: Sequence[EnrolledPlayerRecord],
      config: GalleryConfig | None = None,
  ) -> ValidatedPlayerGallery
  ```

### 3.2 Validation, Embeddings, Error Behavior & Scoping

- **Expected embedding format:** Validated via `normalize_embedding()` ([runtime_utils.py#L56-L86](file:///C:/Users/shravani/Documents/GitHub/football-app/recognition/runtime_utils.py#L56-L86)):
  - Accepts numeric (non-`bool`), non-`None`, non-empty array with shape `(128,)` or `(1, 128)`, all finite values, and L2 norm `> 1e-12`.
  - Computes L2-normalization in `float64` and returns a fresh, independent `(128,)` `np.float32` copy without mutating caller arrays.
- **Validation & errors raised (`ValueError`):**
  - Empty `records` returns an empty `ValidatedPlayerGallery(entries=())` without error.
  - Non-string or blank/whitespace `player_id` raises `ValueError`.
  - Duplicate `player_id` when `allow_multiple_embeddings_per_player=False` raises `ValueError`. When `True`, multiple embeddings are grouped into `ValidatedPlayerEntry.embeddings` sorted deterministically by `player_id` (`display_name` and `metadata` are taken from the first record encountered for that `player_id`).
  - Invalid embedding dtype/shape/NaN/Inf/zero-norm raises `ValueError`.
- **Team & age-group scoping:**
  - `build_validated_gallery()` in `recognition/gallery.py` does **NOT** enforce `team_id` or `age_group_id` filtering.
  - Scoping **must be enforced by the backend** when querying persisted player embeddings and constructing the per-match gallery, or by calling `AttendanceRecognitionOrchestrator.build_team_gallery(...)` ([workflow.py#L169-L215](file:///C:/Users/shravani/Documents/GitHub/football-app/recognition/workflow.py#L169-L215)), which filters by `team_id`, `age_group_id`, and optional `roster_players`.

---

## 4. Group Recognition API

**Source file:** [group_recognition.py](file:///C:/Users/shravani/Documents/GitHub/football-app/recognition/group_recognition.py)

### 4.1 Quality Constant & Config Signatures

- **`GROUP_DEFAULT_QUALITY_CONFIG`** ([group_recognition.py#L60-L65](file:///C:/Users/shravani/Documents/GitHub/football-app/recognition/group_recognition.py#L60-L65)):
  ```python
  QualityConfig(
      min_face_width_px=24.0,
      min_face_height_px=24.0,
      min_inter_eye_px=10.0,
      min_laplacian_variance=20.0,
  )
  ```
  *(All other `QualityConfig` attributes keep `QualityConfig` defaults; thresholds are provisional for group shots.)*
- **`GroupMatchingConfig`** ([group_recognition.py#L68-L82](file:///C:/Users/shravani/Documents/GitHub/football-app/recognition/group_recognition.py#L68-L82), `@dataclass(frozen=True)`):
  - `top_k_candidates: int = 3`
  - `experimental_verification_threshold: float | None = None` *(default `None` = uncalibrated mode)*
  - `experimental_unsure_floor: float | None = None` *(defaults to `experimental_verification_threshold - experimental_ambiguity_margin` when `experimental_verification_threshold` is set, or `-1.0` assignment floor in uncalibrated mode)*
  - `experimental_ambiguity_margin: float = 0.05`
- **`GroupRecognitionConfig`** ([group_recognition.py#L84-L108](file:///C:/Users/shravani/Documents/GitHub/football-app/recognition/group_recognition.py#L84-L108), `@dataclass(frozen=True)`):
  - `max_file_bytes: int = 20 * 1024 * 1024`
  - `min_image_width: int = 64`, `min_image_height: int = 64`
  - `max_image_width: int = 4096`, `max_image_height: int = 4096`, `max_image_pixels: int = 16_777_216`
  - `allow_alpha_channel: bool = True`
  - `quality: QualityConfig = GROUP_DEFAULT_QUALITY_CONFIG`
  - `gallery: GalleryConfig = GalleryConfig()`
  - `matching: GroupMatchingConfig = GroupMatchingConfig()`
  - Method: `to_validation_config(self) -> ImageValidationConfig`

### 4.2 Pipeline Signatures & Convenience Function

- **`GroupRecognitionPipeline`** ([group_recognition.py#L246-L732](file:///C:/Users/shravani/Documents/GitHub/football-app/recognition/group_recognition.py#L246-L732)):
  ```python
  GroupRecognitionPipeline(
      config: GroupRecognitionConfig | None = None,
      detector=None,
      fallback_detector=None,
      recognizer=None,
  ) -> None
  ```
  - Methods:
    - `recognize_from_path(self, image_path: str | Path, gallery: ValidatedPlayerGallery | Sequence[EnrolledPlayerRecord] = ()) -> GroupRecognitionResult`
    - `recognize_from_bytes(self, image_bytes: bytes, gallery: ValidatedPlayerGallery | Sequence[EnrolledPlayerRecord] = (), filename: str | None = None) -> GroupRecognitionResult`
    - `recognize_image(self, image: np.ndarray | None, gallery: ValidatedPlayerGallery | Sequence[EnrolledPlayerRecord] = ()) -> GroupRecognitionResult`
    - *Note:* `recognize_image()` is a **method on `GroupRecognitionPipeline`**, not a module-level function.
- **Module-level convenience function `recognize_group_photograph`** ([group_recognition.py#L735-L746](file:///C:/Users/shravani/Documents/GitHub/football-app/recognition/group_recognition.py#L735-L746)):
  ```python
  recognize_group_photograph(
      image_source: str | Path | bytes | np.ndarray,
      gallery: ValidatedPlayerGallery | Sequence[EnrolledPlayerRecord] = (),
      config: GroupRecognitionConfig | None = None,
  ) -> GroupRecognitionResult
  ```

### 4.3 Return Types & Result Structure

- **`CandidateMatch`** ([group_recognition.py#L111-L125](file:///C:/Users/shravani/Documents/GitHub/football-app/recognition/group_recognition.py#L111-L125), `@dataclass(frozen=True)`):
  - `player_id: str`, `cosine_similarity: float`, `display_name: str | None = None`
  - `to_dict() -> dict` (`cosine_similarity` rounded to 6 decimal places)
- **`GroupTimingBreakdown`** ([group_recognition.py#L127-L141](file:///C:/Users/shravani/Documents/GitHub/football-app/recognition/group_recognition.py#L127-L141), `@dataclass(frozen=True)`):
  - `image_validation_ms`, `detect_primary_ms`, `detect_fallback_ms`, `quality_ms`, `align_crop_ms`, `embedding_ms`, `matching_assignment_ms`, `total_ms` (all `float`; `to_dict() -> dict` rounds to 3 decimals)
- **`DetectedFaceRecognitionRecord`** ([group_recognition.py#L144-L177](file:///C:/Users/shravani/Documents/GitHub/football-app/recognition/group_recognition.py#L144-L177), `@dataclass(frozen=True)`):
  - `face_index: int` (sorted top-to-bottom `round(y, 2)`, left-to-right `round(x, 2)`, descending confidence)
  - `bbox: tuple[float, float, float, float]` (`x, y, w, h` in original image pixels)
  - `landmarks: tuple[tuple[float, float], ...]` (5 YuNet points)
  - `detection_confidence: float`
  - `quality: FaceQualityResult`
  - `embedding_status: str` (`"ok"` | `"skipped_quality_failed"` | `"failed"`)
  - `top_candidates: tuple[CandidateMatch, ...]`
  - `assigned_player_id: str | None`
  - `assigned_similarity: float | None`
  - `assignment_status: str`
  - `recognition_status: str`
  - `reason_code: str`
  - `to_public_dict(self) -> dict` (never contains embeddings)
- **`GroupRecognitionResult`** ([group_recognition.py#L180-L212](file:///C:/Users/shravani/Documents/GitHub/football-app/recognition/group_recognition.py#L180-L212), `@dataclass(frozen=True)`):
  - `status: str` (`"processed"` | `"not_detected"` | `"invalid_image"`)
  - `reason_code: str`
  - `used_fallback: bool`
  - `detected_faces: int`, `quality_approved_faces: int`, `successful_embeddings: int`, `failed_quality_faces: int`, `failed_embedding_faces: int`, `gallery_player_count: int`
  - `timing_ms: GroupTimingBreakdown`, `processing_time_ms: float`
  - `faces: tuple[DetectedFaceRecognitionRecord, ...]`
  - `to_public_dict(self) -> dict`

### 4.4 One-to-One Matching, Modes & Failure Handling

- **One-to-one matching (`_solve_one_to_one_assignment`):**
  - Uses `scipy.optimize.linear_sum_assignment` on an `F x (P + F)` benefit matrix where right-hand columns give each face an explicit unassigned option (`0.0` benefit) and similarities below `eligible_floor` are blocked (`-1e9`).
  - Guarantees at most one face per enrolled player and at most one player per face; multi-template players use `max(cosine_similarity(face_emb, tmpl))`.
- **Uncalibrated default (`experimental_verification_threshold=None`):**
  - Ranked candidates and 1-to-1 candidate proposals (`assignment_status = "candidate_proposal_uncalibrated"`) are returned, but **no face is ever marked `verified_candidate`** (`recognition_status = "unsure"`, `reason_code = "uncalibrated_matching_threshold"`).
- **Empty gallery (`gallery_player_count == 0`):** Still validates, detects, assesses quality, and extracts embeddings; valid faces receive `recognition_status = "unrecognized"`, `reason_code = "empty_gallery"` for manual referee assignment.
- **Image/detection/model failures:**
  - Bad/empty/unsupported/oversized images return `GroupRecognitionResult(status="invalid_image", faces=(), ...)`.
  - Zero faces in primary + 50% fallback returns `GroupRecognitionResult(status="not_detected", reason_code="no_face_detected", faces=(), ...)`.
  - Per-face quality or alignment/embedding failures are isolated to that `DetectedFaceRecognitionRecord` (`embedding_status` `"skipped_quality_failed"` or `"failed"`) without aborting other faces.
  - Raw `gallery` sequences are validated via `build_validated_gallery()`, which raises `ValueError` on malformed records/embeddings. Missing `.onnx` model files raise `FileNotFoundError` when detectors/recognizers are first initialized.

---

## 5. Review and Workflow API

**Source files:** [review_contract.py](file:///C:/Users/shravani/Documents/GitHub/football-app/recognition/review_contract.py), [workflow.py](file:///C:/Users/shravani/Documents/GitHub/football-app/recognition/workflow.py)

### 5.1 Stage 4B Review Contract (`recognition/review_contract.py`)

- **Domain types & serializers (all embedding-free):**
  - **`RosterPlayer`**: `(player_id: str, display_name: str, team_id: str, age_group_id: str, jersey_number: str | None = None, has_enrolled_face: bool = True)` -> `to_public_dict() -> dict`
  - **`FaceReviewItem`**: holds per-face AI outputs plus mutable referee state (`requires_referee_review: bool`, `review_state: str`, `confirmed_player_id: str | None`, `confirmed_display_name: str | None`, `last_reviewed_by`, `last_reviewed_at_utc`, `last_comment`, plus internal tracking `has_been_finalized_before`, `ai_suggestion_rejected`).
    - `to_public_dict() -> dict`: exposes `face_id`, `face_index`, `bbox`, `face_crop_ref`, `detection_confidence`, `quality_status` (`"passed"` | `"failed"`), `quality_reason_code`, `embedding_status`, `recognition_status`, `reason_code`, `assignment_status`, `suggested_player_id`, `suggested_display_name`, `best_similarity`, `second_best_similarity`, `score_margin`, `ambiguity` (`{"is_ambiguous": bool, "reason": str | None}`), `candidates`, `requires_referee_review`, `review_state`, `confirmed_player_id`, `confirmed_display_name`, `last_reviewed_by`, `last_reviewed_at_utc`, `last_comment`.
    - Deliberately excludes raw embeddings, landmarks, internal model tensors, and `has_been_finalized_before` / `ai_suggestion_rejected` flags.
  - **`ReviewAuditEvent`**: append-only decision record (`audit_event_id`, `session_id`, `face_id`, `tournament_id`, `match_id`, `team_id`, `age_group_id`, `action`, `previous_review_state`, `new_review_state`, `previous_player_id`, `new_player_id`, `referee_id`, `timestamp_utc`, `comment`, `is_correction`) -> `to_public_dict() -> dict`.
  - **`ConfirmedAttendanceRecord`**: `(player_id, display_name, match_id, team_id, age_group_id, source_session_id, source_face_id, confirmed_by_referee_id, confirmed_at_utc, decision_source)` -> `to_public_dict() -> dict`.
- **`RefereeReviewSession`** ([review_contract.py#L360-L715](file:///C:/Users/shravani/Documents/GitHub/football-app/recognition/review_contract.py#L360-L715)):
  - Constructor factory:
    ```python
    RefereeReviewSession.from_group_recognition(
        result: GroupRecognitionResult,
        *,
        tournament_id: str,
        match_id: str,
        team_id: str,
        age_group_id: str,
        photo_ref: str,
        eligible_roster: Sequence[RosterPlayer] = (),
        already_confirmed_in_event: Sequence[str] = (),
        session_id: str | None = None,
        crop_refs_by_index: dict[int, str | None] | None = None,
        processed_at_utc: str | None = None,
    ) -> RefereeReviewSession
    ```
  - Methods:
    - `search_eligible_players(self, query: str = "") -> list[RosterPlayer]`
    - `apply_action(self, *, face_id: str, action: str, referee_id: str, selected_player_id: str | None = None, comment: str | None = None, allow_cross_roster_override: bool = False, cross_roster_player: RosterPlayer | None = None, timestamp_utc: str | None = None) -> ReviewAuditEvent`
    - `get_confirmed_attendance_records(self) -> list[ConfirmedAttendanceRecord]`
    - `get_review_summary(self) -> dict`
    - `to_frontend_payload(self) -> dict` *(returns `"contract_version": "4B.1"`, session context, opaque `photo_ref`, summary counters, `review_summary`, `faces`, `confirmed_attendance`, `eligible_roster_count`, `audit_event_count`; zero embeddings or private paths)*
- **Referee lifecycle states & actions:**
  - Review states: `"pending_review"` (only when `recognition_status == "verified_candidate"` and not ambiguous), `"needs_clarification"` (all other initial faces or after `reject_suggested_player` / `reopen_or_correct`), `"ai_candidate_accepted"`, `"manually_assigned"`, `"marked_unrecognized"`, `"marked_unusable"`.
  - Confirmed attendance states (`CONFIRMED_ATTENDANCE_STATES`): `{"ai_candidate_accepted", "manually_assigned"}` — **never** entered automatically by AI.
  - Actions: `"confirm_suggested_player"`, `"reject_suggested_player"`, `"select_different_player"`, `"mark_unrecognized"`, `"mark_unusable"`, `"reopen_or_correct"`.
  - Contract exceptions (all subclasses of `ReviewContractError(ValueError)`): `InvalidStateTransitionError`, `DuplicateAttendanceConflictError`, `RosterEligibilityError`.

### 5.2 Stage 4C End-to-End Orchestrator (`recognition/workflow.py`)

- **`FinalAttendanceSummary`** ([workflow.py#L55-L90](file:///C:/Users/shravani/Documents/GitHub/football-app/recognition/workflow.py#L55-L90), `@dataclass(frozen=True)`):
  - `to_public_dict(self) -> dict`: `{session_id, processing_status, ready_for_final_submission, total_detected_faces, pending_reviews, needs_clarification, confirmed_attendance_count, marked_unrecognized, marked_unusable, conflicting_assignments_count, warnings, confirmed_attendance, audit_event_count, audit_events}`.
- **`AttendanceRecognitionOrchestrator`** ([workflow.py#L93-L446](file:///C:/Users/shravani/Documents/GitHub/football-app/recognition/workflow.py#L93-L446)):
  - Constructor:
    ```python
    AttendanceRecognitionOrchestrator(
        enrollment_pipeline: PlayerEnrollmentPipeline | None = None,
        group_pipeline: GroupRecognitionPipeline | None = None,
        enrollment_config: EnrollmentConfig | None = None,
        group_config: GroupRecognitionConfig | None = None,
    ) -> None
    ```
  - Methods:
    - `enroll_player(self, image_source: str | Path | bytes | np.ndarray, filename: str | None = None) -> EnrollmentResult`
    - `build_enrolled_player_from_result(enrollment_result: EnrollmentResult, *, player_id: str, display_name: str, team_id: str, age_group_id: str, jersey_number: str | None = None) -> tuple[EnrolledPlayerRecord, RosterPlayer]` (`@staticmethod`, raises `ValueError` unless `enrollment_ready`)
    - `build_team_gallery(enrolled_records: Sequence[EnrolledPlayerRecord], *, team_id: str, age_group_id: str, roster_players: Sequence[RosterPlayer] | None = None, gallery_config: GalleryConfig | None = None) -> tuple[ValidatedPlayerGallery, list[RosterPlayer]]` (`@staticmethod`)
    - `recognize_group_photo(self, image_source: str | Path | bytes | np.ndarray, gallery: ValidatedPlayerGallery | Sequence[EnrolledPlayerRecord] = (), filename: str | None = None) -> GroupRecognitionResult`
    - `create_review_session(recognition_result: GroupRecognitionResult, *, tournament_id: str, match_id: str, team_id: str, age_group_id: str, photo_ref: str, eligible_roster: Sequence[RosterPlayer] = (), already_confirmed_in_event: Sequence[str] = (), session_id: str | None = None, crop_refs_by_index: dict[int, str | None] | None = None, processed_at_utc: str | None = None) -> RefereeReviewSession` (`@staticmethod`)
    - `start_attendance_review_from_photo(self, image_source: str | Path | bytes | np.ndarray, *, gallery: ValidatedPlayerGallery | Sequence[EnrolledPlayerRecord], eligible_roster: Sequence[RosterPlayer], tournament_id: str, match_id: str, team_id: str, age_group_id: str, photo_ref: str, already_confirmed_in_event: Sequence[str] = (), session_id: str | None = None, filename: str | None = None) -> tuple[GroupRecognitionResult, RefereeReviewSession]`
    - Referee delegation (`@staticmethod`): `apply_review_action(session, **kwargs)`, `confirm_suggested_player(session, *, face_id, referee_id, comment=None, timestamp_utc=None)`, `reject_suggested_player(...)`, `select_different_player(session, *, face_id, referee_id, selected_player_id, comment=None, allow_cross_roster_override=False, cross_roster_player=None, timestamp_utc=None)`, `mark_face_unrecognized(...)`, `mark_face_unusable(...)`, `reopen_or_correct_decision(session, *, face_id, referee_id, comment, timestamp_utc=None)`, `search_eligible_players(session, query="")`, `get_attendance_summary(session) -> FinalAttendanceSummary`.

---

## 6. Model Filenames, Versions, Sizes and Checksums

Verified directly on disk against constants in [runtime_utils.py#L13-L23](file:///C:/Users/shravani/Documents/GitHub/football-app/recognition/runtime_utils.py#L13-L23) using OpenCV **`4.11.0`**:

| Component | File Path | Verified Size (bytes) | Verified SHA-256 | Match vs Expected |
| --- | --- | ---: | --- | --- |
| YuNet Detector (`2023mar`) | `models/face_detection_yunet_2023mar.onnx` | `232,589` | `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4` | Exact match |
| SFace Recognizer (`2021dec`) | `models/face_recognition_sface_2021dec.onnx` | `38,696,353` | `0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79` | Exact match |

- **Detector runtime constants (`runtime_utils.py`):** `YUNET_SCORE_THRESHOLD = 0.90`, `YUNET_NMS_THRESHOLD = 0.30`, `YUNET_TOP_K = 5000`, `CONDITIONAL_FALLBACK_SCALE = 0.50` (applied only when primary full-resolution pass detects `0` faces).
- **Embedding runtime constants (`runtime_utils.py`):** `EMBEDDING_DIM = 128`, `ZERO_NORM_EPS = 1e-12`, SFace `alignCrop` output `(112, 112, 3)` `uint8`, output embedding `(128,)` L2-normalized `float32`.

---

## 7. Enrollment Statuses and Rejection Codes

**Enrollment `status` constants (`recognition/enrollment.py`):**

| `EnrollmentResult.status` | `reason_code` values | Meaning |
| --- | --- | --- |
| `enrollment_ready` | `"ok"` | Single face detected, quality passed, `(128,)` normalized `float32` embedding populated |
| `invalid_image` | `"file_not_found"`, `"empty_image"`, `"image_too_large"`, `"unsupported_format"`, `"unsupported_or_corrupted_format"`, `"corrupted_or_unreadable_image"`, `"unsupported_image_dtype"`, `"unsupported_channel_count"`, `"invalid_image_dimensions"`, `"image_dimensions_too_small"` | Input validation or decoding failed |
| `no_face_detected` | `"no_face_detected"` | Both full-resolution YuNet and 50% fallback found 0 faces |
| `multiple_faces_detected` | `"multiple_faces_detected"` | `face_count > 1`; rejected because enrollment requires a single subject |
| `face_quality_failed` | `"invalid_face_detection"`, `"invalid_face_dimensions"`, `"face_partially_out_of_bounds"`, `"invalid_face_aspect_ratio"`, `"face_too_small"`, `"landmarks_out_of_bounds_or_occluded"`, `"excessive_head_roll"`, `"excessive_head_yaw_or_profile"`, `"excessive_head_pitch"`, `"face_too_dark"`, `"face_overexposed"`, `"low_face_contrast"`, `"face_too_blurry"` | Provisional enrollment quality guard failed (`assess_face_quality`) |
| `embedding_failed` | `"alignment_failed"`, `"invalid_embedding"` | `alignCrop` or `feature` / `normalize_embedding` failed |

---

## 8. Recognition Statuses

### 8.1 Photo-Level `GroupRecognitionResult.status` (`recognition/group_recognition.py`)

- `"processed"` (`GROUP_STATUS_PROCESSED`, `reason_code = "ok"`): `>= 1` faces detected; see `faces` for per-face statuses.
- `"not_detected"` (`GROUP_STATUS_NOT_DETECTED` / `REC_STATUS_NOT_DETECTED`, `reason_code = "no_face_detected"`): 0 faces detected in primary + 50% fallback (`faces == ()`).
- `"invalid_image"` (`GROUP_STATUS_INVALID_IMAGE`, `reason_code` from input validation): failed input decoding/bounds validation (`faces == ()`).

### 8.2 Face-Level `DetectedFaceRecognitionRecord.recognition_status` (`recognition/group_recognition.py`)

- `"verified_candidate"` (`REC_STATUS_VERIFIED_CANDIDATE`): only possible when `experimental_verification_threshold` is explicitly configured, assigned similarity meets threshold, and there is neither intra-face ambiguity nor cross-face player contention (`assignment_status = "assigned"`, `reason_code = "experimental_threshold_met"`). Still starts in `pending_review`, never confirmed attendance.
- `"unsure"` (`REC_STATUS_UNSURE`):
  - Quality/embedding failed (`embedding_status` is `"skipped_quality_failed"` or `"failed"`, `assignment_status = "not_eligible"`).
  - Uncalibrated matching mode (`experimental_verification_threshold=None`, `reason_code = "uncalibrated_matching_threshold"`, `assignment_status = "candidate_proposal_uncalibrated"` or `"unassigned"`).
  - Experimental mode uncertain/ambiguous/contested (`reason_code` in `{"below_verification_threshold_margin", "ambiguous_candidate_scores", "competing_detections_for_player"}`).
- `"unrecognized"` (`REC_STATUS_UNRECOGNIZED`): empty gallery (`reason_code = "empty_gallery"`) or all gallery candidates fall below `unsure_floor` in calibrated experimental mode (`reason_code = "no_candidate_above_threshold"`).
- *Note on `REC_STATUS_NOT_DETECTED`:* Exported by `group_recognition.py` / `__init__.py` (`"not_detected"`), used at photo level (`GROUP_STATUS_NOT_DETECTED`); `DetectedFaceRecognitionRecord.recognition_status` uses `"verified_candidate"`, `"unsure"`, and `"unrecognized"`.

---

## 9. Backend Integration Requirements

1. **Database persistence & binary template storage:** Persist player profiles, consent state, match rosters, review sessions, audit events, and confirmed attendance in backend storage; store `(128,)` `float32` embeddings encrypted/private and reconstruct `EnrolledPlayerRecord` in memory per recognition request.
2. **Authentication, authorization & consent:** Verify uploader/referee identity (`referee_id`) and enforce parental/player biometric consent before running enrollment or including embeddings in a match gallery.
3. **Team & age-group isolation:** Always filter enrolled embeddings by active `team_id` and `age_group_id` (via backend queries and/or `AttendanceRecognitionOrchestrator.build_team_gallery()`); do not rely on `build_validated_gallery()` alone.
4. **Strict embedding & path redaction:** Never serialize `EnrollmentResult.embedding`, `ValidatedPlayerGallery` vectors, `EnrolledPlayerRecord.embedding`, or local server filesystem paths into HTTP responses or logs. Always pass opaque `photo_ref` / `face_crop_ref` handles (`media://...` or signed API endpoints) into `RefereeReviewSession.from_group_recognition`.
5. **No automatic attendance confirmation:** Distinguish AI `suggested_player_id` / `recognition_status` from referee `confirmed_player_id` / `review_state`. Persist attendance only from explicit referee actions (`confirm_suggested_player`, `select_different_player`) or `session.get_confirmed_attendance_records()`, enforce event-wide uniqueness (`already_confirmed_in_event`), and retain append-only `ReviewAuditEvent` history.
6. **File & upload lifecycle:** Pass uploaded `filename` explicitly to `enroll_from_bytes` / `recognize_from_bytes` when validating upload extensions, reuse initialized pipeline instances across requests to avoid reloading the 38.7 MB SFace ONNX model per request, and calibrate thresholds before ever enabling a non-`None` `experimental_verification_threshold`.

---

## 10. Minimal Python Usage Examples

### Example A — Enrollment (`PlayerEnrollmentPipeline` + `EnrollmentResult`)

```python
import numpy as np
from recognition import (
    STATUS_ENROLLMENT_READY,
    EnrollmentConfig,
    PlayerEnrollmentPipeline,
)

pipeline = PlayerEnrollmentPipeline(config=EnrollmentConfig())
result = pipeline.enroll_from_bytes(uploaded_bytes, filename="player_07.jpg")

public_response = result.to_public_dict()  # Safe for API response; NO embedding field

if result.status == STATUS_ENROLLMENT_READY and result.embedding is not None:
    # Internal backend storage only (128-D L2-normalized float32 copy)
    private_embedding = np.array(result.embedding, dtype=np.float32, copy=True)
```

### Example B — Team Gallery, Group Recognition & Referee Review (`AttendanceRecognitionOrchestrator`)

```python
from recognition import (
    AttendanceRecognitionOrchestrator,
    EnrolledPlayerRecord,
    GroupRecognitionConfig,
    RosterPlayer,
)

orchestrator = AttendanceRecognitionOrchestrator(
    group_config=GroupRecognitionConfig()  # uncalibrated mode: verification threshold = None
)

# 1. Backend loads consented player embeddings & active team/age-group roster
records = [
    EnrolledPlayerRecord(
        player_id="p_001",
        embedding=stored_embedding_p001,  # (128,) numeric array
        display_name="Player One",
        metadata={"team_id": "team_u14_a", "age_group_id": "u14", "jersey_number": "10"},
    ),
]
roster = [
    RosterPlayer(
        player_id="p_001",
        display_name="Player One",
        team_id="team_u14_a",
        age_group_id="u14",
        jersey_number="10",
    ),
]

# 2. Scope gallery strictly to team + age group
gallery, eligible_roster = orchestrator.build_team_gallery(
    records,
    team_id="team_u14_a",
    age_group_id="u14",
    roster_players=roster,
)

# 3. Run group recognition & create referee review session (zero attendance confirmed yet)
rec_result, session = orchestrator.start_attendance_review_from_photo(
    group_photo_bytes,
    gallery=gallery,
    eligible_roster=eligible_roster,
    tournament_id="cup_2026",
    match_id="match_12",
    team_id="team_u14_a",
    age_group_id="u14",
    photo_ref="media://matches/match_12/team_u14_a/group.jpg",
    already_confirmed_in_event=(),
    filename="team_photo.jpg",
)

initial_payload = session.to_frontend_payload()  # Safe JSON-ready dict; confirmed_attendance == []

# 4. Explicit referee confirmation (e.g., manual assignment when uncalibrated)
first_face_id = session.faces[0].face_id
audit_event = orchestrator.select_different_player(
    session,
    face_id=first_face_id,
    referee_id="ref_42",
    selected_player_id="p_001",
    comment="Verified player jersey and face visually",
)

summary = orchestrator.get_attendance_summary(session)
final_payload = summary.to_public_dict()
```
