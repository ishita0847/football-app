"""Stage 4A — Modular group-photograph recognition pipeline.

Accepts a group photograph, validates it, runs unmodified YuNet + conditional 50%
fallback detection, evaluates per-face quality independently, extracts 128-D
normalized SFace embeddings, compares against an in-memory validated player gallery
using cosine similarity, and runs deterministic global one-to-one assignment.

Returns structured candidate matches and uncertainty statuses (`verified_candidate`,
`unsure`, `unrecognized`, `not_detected`) for referee review. Never persists data,
never writes raw embeddings to logs or public payloads, and never claims confirmed
attendance.
"""

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence
import sys
import time
import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from recognition.gallery import (  # noqa: E402
    EnrolledPlayerRecord,
    GalleryConfig,
    ValidatedPlayerGallery,
    build_validated_gallery,
)
from recognition.pipeline_common import (  # noqa: E402
    ImageValidationConfig,
    build_sface_recognizer,
    build_yunet_detector,
    decode_image_bytes,
    detect_faces_with_conditional_fallback,
    extract_aligned_sface_embedding,
    read_image_path,
    validate_and_prepare_image_array,
)
from recognition.quality import (  # noqa: E402
    FaceQualityResult,
    QualityConfig,
    assess_face_quality,
)
from recognition.runtime_utils import cosine_similarity  # noqa: E402

REC_STATUS_VERIFIED_CANDIDATE = "verified_candidate"
REC_STATUS_UNSURE = "unsure"
REC_STATUS_UNRECOGNIZED = "unrecognized"
REC_STATUS_NOT_DETECTED = "not_detected"

GROUP_STATUS_PROCESSED = "processed"
GROUP_STATUS_NOT_DETECTED = REC_STATUS_NOT_DETECTED
GROUP_STATUS_INVALID_IMAGE = "invalid_image"

# Group team photographs contain smaller faces than close-up enrollment portraits
# (~24-45px face widths in 1024px team shots); thresholds remain provisional.
GROUP_DEFAULT_QUALITY_CONFIG = QualityConfig(
    min_face_width_px=24.0,
    min_face_height_px=24.0,
    min_inter_eye_px=10.0,
    min_laplacian_variance=20.0,
)


@dataclass(frozen=True)
class GroupMatchingConfig:
    """Experimental matching & assignment settings.

    `experimental_verification_threshold` defaults to `None` (uncalibrated mode)
    because no consented player attendance dataset exists yet; in uncalibrated
    mode, candidates are ranked and proposed for review without marking any face
    as `verified_candidate`.
    """

    top_k_candidates: int = 3
    experimental_verification_threshold: float | None = None
    experimental_unsure_floor: float | None = None
    experimental_ambiguity_margin: float = 0.05


@dataclass(frozen=True)
class GroupRecognitionConfig:
    """Top-level configuration for group-photograph validation, quality, and matching."""

    max_file_bytes: int = 20 * 1024 * 1024
    min_image_width: int = 64
    min_image_height: int = 64
    max_image_width: int = 4096
    max_image_height: int = 4096
    max_image_pixels: int = 16_777_216
    allow_alpha_channel: bool = True
    quality: QualityConfig = GROUP_DEFAULT_QUALITY_CONFIG
    gallery: GalleryConfig = GalleryConfig()
    matching: GroupMatchingConfig = GroupMatchingConfig()

    def to_validation_config(self) -> ImageValidationConfig:
        return ImageValidationConfig(
            max_file_bytes=self.max_file_bytes,
            min_image_width=self.min_image_width,
            min_image_height=self.min_image_height,
            max_image_width=self.max_image_width,
            max_image_height=self.max_image_height,
            max_image_pixels=self.max_image_pixels,
            allow_alpha_channel=self.allow_alpha_channel,
        )


@dataclass(frozen=True)
class CandidateMatch:
    """Ranked candidate identity and cosine similarity for referee review."""

    player_id: str
    cosine_similarity: float
    display_name: str | None = None

    def to_dict(self) -> dict:
        return {
            "player_id": self.player_id,
            "cosine_similarity": round(self.cosine_similarity, 6),
            "display_name": self.display_name,
        }


@dataclass(frozen=True)
class GroupTimingBreakdown:
    """Measured stage timings (milliseconds) separating detection, quality, alignment, embedding, and matching."""

    image_validation_ms: float
    detect_primary_ms: float
    detect_fallback_ms: float
    quality_ms: float
    align_crop_ms: float
    embedding_ms: float
    matching_assignment_ms: float
    total_ms: float

    def to_dict(self) -> dict:
        return {k: round(float(v), 3) for k, v in asdict(self).items()}


@dataclass(frozen=True)
class DetectedFaceRecognitionRecord:
    """Frontend/backend-safe per-face recognition result containing zero raw embeddings."""

    face_index: int
    bbox: tuple[float, float, float, float]
    landmarks: tuple[tuple[float, float], ...]
    detection_confidence: float
    quality: FaceQualityResult
    embedding_status: str
    top_candidates: tuple[CandidateMatch, ...]
    assigned_player_id: str | None
    assigned_similarity: float | None
    assignment_status: str
    recognition_status: str
    reason_code: str

    def to_public_dict(self) -> dict:
        return {
            "face_index": self.face_index,
            "bbox": [round(v, 2) for v in self.bbox],
            "landmarks": [[round(px, 2), round(py, 2)] for px, py in self.landmarks],
            "detection_confidence": round(self.detection_confidence, 6),
            "quality": self.quality.to_dict(),
            "embedding_status": self.embedding_status,
            "top_candidates": [c.to_dict() for c in self.top_candidates],
            "assigned_player_id": self.assigned_player_id,
            "assigned_similarity": (
                round(self.assigned_similarity, 6) if self.assigned_similarity is not None else None
            ),
            "assignment_status": self.assignment_status,
            "recognition_status": self.recognition_status,
            "reason_code": self.reason_code,
        }


@dataclass(frozen=True)
class GroupRecognitionResult:
    """Structured group photograph recognition response (never holds raw embeddings)."""

    status: str
    reason_code: str
    used_fallback: bool
    detected_faces: int
    quality_approved_faces: int
    successful_embeddings: int
    failed_quality_faces: int
    failed_embedding_faces: int
    gallery_player_count: int
    timing_ms: GroupTimingBreakdown
    processing_time_ms: float
    faces: tuple[DetectedFaceRecognitionRecord, ...]

    def to_public_dict(self) -> dict:
        """Frontend/referee-safe dictionary containing NO raw biometric embeddings."""
        return {
            "status": self.status,
            "reason_code": self.reason_code,
            "used_fallback": self.used_fallback,
            "detected_faces": self.detected_faces,
            "quality_approved_faces": self.quality_approved_faces,
            "successful_embeddings": self.successful_embeddings,
            "failed_quality_faces": self.failed_quality_faces,
            "failed_embedding_faces": self.failed_embedding_faces,
            "gallery_player_count": self.gallery_player_count,
            "timing_ms": self.timing_ms.to_dict(),
            "processing_time_ms": round(self.processing_time_ms, 3),
            "faces": [f.to_public_dict() for f in self.faces],
        }


def _solve_one_to_one_assignment(
    sim_matrix: np.ndarray,
    eligible_floor: float,
) -> dict[int, int]:
    """Solve deterministic max-similarity 1-to-1 assignment without forcing low matches.

    Constructs an F x (P + F) benefit matrix where right-side diagonal columns allow
    each face `f` to remain unassigned at benefit `0.0`, while forbidden `(f, p)` edges
    below `eligible_floor` carry benefit `-1e9`.
    """
    n_faces, n_players = sim_matrix.shape
    if n_faces == 0 or n_players == 0:
        return {}

    benefit = np.full((n_faces, n_players + n_faces), -1e9, dtype=np.float64)
    for f in range(n_faces):
        benefit[f, n_players + f] = 0.0
        for p in range(n_players):
            s = float(sim_matrix[f, p])
            if s >= eligible_floor:
                # Positive offset ensures any valid edge beats leaving unassigned (0.0)
                benefit[f, p] = (s - eligible_floor) + 1e-6

    row_ind, col_ind = linear_sum_assignment(-benefit)
    assignments: dict[int, int] = {}
    for f, c in zip(row_ind, col_ind):
        if c < n_players and float(sim_matrix[f, c]) >= eligible_floor:
            assignments[int(f)] = int(c)
    return assignments


class GroupRecognitionPipeline:
    """Stateless YuNet + conditional fallback + SFace group recognition pipeline."""

    def __init__(
        self,
        config: GroupRecognitionConfig | None = None,
        detector=None,
        fallback_detector=None,
        recognizer=None,
    ) -> None:
        self.config = config or GroupRecognitionConfig()
        self._detector = detector
        self._fallback_detector = fallback_detector
        self._recognizer = recognizer

    def _get_detector(self):
        if self._detector is None:
            self._detector = build_yunet_detector()
        return self._detector

    def _get_fallback_detector(self):
        if self._fallback_detector is None:
            self._fallback_detector = build_yunet_detector()
        return self._fallback_detector

    def _get_recognizer(self):
        if self._recognizer is None:
            self._recognizer = build_sface_recognizer()
        return self._recognizer

    def _coerce_gallery(
        self,
        gallery: ValidatedPlayerGallery | Sequence[EnrolledPlayerRecord],
    ) -> ValidatedPlayerGallery:
        if isinstance(gallery, ValidatedPlayerGallery):
            return gallery
        return build_validated_gallery(gallery, config=self.config.gallery)

    def _error_result(
        self,
        status: str,
        reason_code: str,
        t0: float,
        val_ms: float,
        gallery_count: int,
        used_fallback: bool = False,
        det_p_ms: float = 0.0,
        det_fb_ms: float = 0.0,
    ) -> GroupRecognitionResult:
        total_ms = (time.perf_counter() - t0) * 1000.0
        return GroupRecognitionResult(
            status=status,
            reason_code=reason_code,
            used_fallback=used_fallback,
            detected_faces=0,
            quality_approved_faces=0,
            successful_embeddings=0,
            failed_quality_faces=0,
            failed_embedding_faces=0,
            gallery_player_count=gallery_count,
            timing_ms=GroupTimingBreakdown(
                image_validation_ms=val_ms,
                detect_primary_ms=det_p_ms,
                detect_fallback_ms=det_fb_ms,
                quality_ms=0.0,
                align_crop_ms=0.0,
                embedding_ms=0.0,
                matching_assignment_ms=0.0,
                total_ms=total_ms,
            ),
            processing_time_ms=total_ms,
            faces=(),
        )

    def recognize_from_path(
        self,
        image_path: str | Path,
        gallery: ValidatedPlayerGallery | Sequence[EnrolledPlayerRecord] = (),
    ) -> GroupRecognitionResult:
        """Load, validate, and recognize faces from a group photograph path."""
        t0 = time.perf_counter()
        validated_gallery = self._coerce_gallery(gallery)
        t_v0 = time.perf_counter()
        image_bgr, err_code = read_image_path(image_path, self.config.to_validation_config())
        val_ms = (time.perf_counter() - t_v0) * 1000.0
        if err_code is not None or image_bgr is None:
            return self._error_result(
                GROUP_STATUS_INVALID_IMAGE,
                err_code or "invalid_image",
                t0,
                val_ms,
                validated_gallery.player_count,
            )
        return self._recognize_prepared_bgr(image_bgr, validated_gallery, t0, val_ms)

    def recognize_from_bytes(
        self,
        image_bytes: bytes,
        gallery: ValidatedPlayerGallery | Sequence[EnrolledPlayerRecord] = (),
        filename: str | None = None,
    ) -> GroupRecognitionResult:
        """Decode and recognize faces from uploaded group photograph bytes in memory."""
        t0 = time.perf_counter()
        validated_gallery = self._coerce_gallery(gallery)
        t_v0 = time.perf_counter()
        image_bgr, err_code = decode_image_bytes(
            image_bytes, self.config.to_validation_config(), filename=filename
        )
        val_ms = (time.perf_counter() - t_v0) * 1000.0
        if err_code is not None or image_bgr is None:
            return self._error_result(
                GROUP_STATUS_INVALID_IMAGE,
                err_code or "invalid_image",
                t0,
                val_ms,
                validated_gallery.player_count,
            )
        return self._recognize_prepared_bgr(image_bgr, validated_gallery, t0, val_ms)

    def recognize_image(
        self,
        image: np.ndarray | None,
        gallery: ValidatedPlayerGallery | Sequence[EnrolledPlayerRecord] = (),
    ) -> GroupRecognitionResult:
        """Validate decoded group image array and run full multi-face recognition."""
        t0 = time.perf_counter()
        validated_gallery = self._coerce_gallery(gallery)
        t_v0 = time.perf_counter()
        image_bgr, err_code = validate_and_prepare_image_array(
            image, self.config.to_validation_config()
        )
        val_ms = (time.perf_counter() - t_v0) * 1000.0
        if err_code is not None or image_bgr is None:
            return self._error_result(
                GROUP_STATUS_INVALID_IMAGE,
                err_code or "invalid_image",
                t0,
                val_ms,
                validated_gallery.player_count,
            )
        return self._recognize_prepared_bgr(image_bgr, validated_gallery, t0, val_ms)

    def _recognize_prepared_bgr(
        self,
        image_bgr: np.ndarray,
        gallery: ValidatedPlayerGallery,
        t0: float,
        val_ms: float,
    ) -> GroupRecognitionResult:
        face_rows, used_fallback, det_p_ms, det_fb_ms = detect_faces_with_conditional_fallback(
            image_bgr,
            detector=self._get_detector(),
            fallback_detector=self._get_fallback_detector(),
        )
        if not face_rows:
            return self._error_result(
                GROUP_STATUS_NOT_DETECTED,
                "no_face_detected",
                t0,
                val_ms,
                gallery.player_count,
                used_fallback=used_fallback,
                det_p_ms=det_p_ms,
                det_fb_ms=det_fb_ms,
            )

        # Sort detections deterministically: top-to-bottom, left-to-right, highest confidence
        ordered_rows = sorted(
            face_rows,
            key=lambda r: (round(float(r[1]), 2), round(float(r[0]), 2), -round(float(r[14]), 6)),
        )

        quality_ms = 0.0
        align_ms_total = 0.0
        embed_ms_total = 0.0

        quality_ok_count = 0
        failed_quality_count = 0
        failed_emb_count = 0
        recognizer = None

        # Per-face extracted state kept strictly in local memory and discarded before return
        per_face_stage: list[dict] = []
        ok_face_positions: list[int] = []

        for idx, row in enumerate(ordered_rows):
            bbox = (float(row[0]), float(row[1]), float(row[2]), float(row[3]))
            landmarks = tuple((float(row[4 + 2 * i]), float(row[5 + 2 * i])) for i in range(5))
            det_conf = float(row[14])

            t_q0 = time.perf_counter()
            quality = assess_face_quality(image_bgr, row, self.config.quality)
            quality_ms += (time.perf_counter() - t_q0) * 1000.0

            if not quality.passed:
                failed_quality_count += 1
                per_face_stage.append({
                    "face_index": idx,
                    "bbox": bbox,
                    "landmarks": landmarks,
                    "detection_confidence": det_conf,
                    "quality": quality,
                    "embedding_status": "skipped_quality_failed",
                    "embedding": None,
                    "fail_reason": quality.reason_code,
                })
                continue

            quality_ok_count += 1
            if recognizer is None:
                recognizer = self._get_recognizer()
            ok, emb_reason, emb, al_ms, em_ms = extract_aligned_sface_embedding(
                image_bgr, row, recognizer
            )
            align_ms_total += al_ms
            embed_ms_total += em_ms

            if not ok or emb is None:
                failed_emb_count += 1
                per_face_stage.append({
                    "face_index": idx,
                    "bbox": bbox,
                    "landmarks": landmarks,
                    "detection_confidence": det_conf,
                    "quality": quality,
                    "embedding_status": "failed",
                    "embedding": None,
                    "fail_reason": emb_reason,
                })
                continue

            ok_face_positions.append(idx)
            per_face_stage.append({
                "face_index": idx,
                "bbox": bbox,
                "landmarks": landmarks,
                "detection_confidence": det_conf,
                "quality": quality,
                "embedding_status": "ok",
                "embedding": emb,
                "fail_reason": "",
            })

        # Candidate ranking and global 1-to-1 assignment
        t_m0 = time.perf_counter()
        match_cfg = self.config.matching
        top_k = max(0, match_cfg.top_k_candidates)
        n_ok = len(ok_face_positions)
        n_players = gallery.player_count

        ranked_by_pos: dict[int, list[CandidateMatch]] = {pos: [] for pos in ok_face_positions}
        sim_matrix = np.zeros((n_ok, n_players), dtype=np.float64)

        if n_ok > 0 and n_players > 0:
            for ok_i, pos in enumerate(ok_face_positions):
                f_emb = per_face_stage[pos]["embedding"]
                cand_list: list[CandidateMatch] = []
                for p_j, entry in enumerate(gallery.entries):
                    best_sim = max(cosine_similarity(f_emb, tmpl) for tmpl in entry.embeddings)
                    sim_matrix[ok_i, p_j] = best_sim
                    cand_list.append(
                        CandidateMatch(
                            player_id=entry.player_id,
                            cosine_similarity=best_sim,
                            display_name=entry.display_name,
                        )
                    )
                cand_list.sort(key=lambda c: (-round(c.cosine_similarity, 9), c.player_id))
                ranked_by_pos[pos] = cand_list[:top_k] if top_k > 0 else []

        # Global 1-to-1 assignment
        verify_thr = match_cfg.experimental_verification_threshold
        margin = match_cfg.experimental_ambiguity_margin
        if verify_thr is not None:
            unsure_floor = (
                match_cfg.experimental_unsure_floor
                if match_cfg.experimental_unsure_floor is not None
                else (verify_thr - margin)
            )
        else:
            unsure_floor = match_cfg.experimental_unsure_floor

        assignments: dict[int, int] = {}
        if n_ok > 0 and n_players > 0:
            assign_floor = unsure_floor if unsure_floor is not None else -1.0
            assignments = _solve_one_to_one_assignment(sim_matrix, assign_floor)

        assigned_players_set = set(assignments.values())
        ok_pos_to_row = {pos: i for i, pos in enumerate(ok_face_positions)}

        face_records: list[DetectedFaceRecognitionRecord] = []
        for pos, stage in enumerate(per_face_stage):
            if stage["embedding_status"] != "ok":
                face_records.append(
                    DetectedFaceRecognitionRecord(
                        face_index=stage["face_index"],
                        bbox=stage["bbox"],
                        landmarks=stage["landmarks"],
                        detection_confidence=stage["detection_confidence"],
                        quality=stage["quality"],
                        embedding_status=stage["embedding_status"],
                        top_candidates=(),
                        assigned_player_id=None,
                        assigned_similarity=None,
                        assignment_status="not_eligible",
                        recognition_status=REC_STATUS_UNSURE,
                        reason_code=stage["fail_reason"],
                    )
                )
                continue

            top_cands = tuple(ranked_by_pos[pos])
            if n_players == 0:
                face_records.append(
                    DetectedFaceRecognitionRecord(
                        face_index=stage["face_index"],
                        bbox=stage["bbox"],
                        landmarks=stage["landmarks"],
                        detection_confidence=stage["detection_confidence"],
                        quality=stage["quality"],
                        embedding_status="ok",
                        top_candidates=(),
                        assigned_player_id=None,
                        assigned_similarity=None,
                        assignment_status="unassigned",
                        recognition_status=REC_STATUS_UNRECOGNIZED,
                        reason_code="empty_gallery",
                    )
                )
                continue

            ok_i = ok_pos_to_row[pos]
            assigned_p_idx = assignments.get(ok_i)

            # Uncalibrated mode: never mark verified_candidate
            if verify_thr is None:
                if assigned_p_idx is not None:
                    entry = gallery.entries[assigned_p_idx]
                    sim_val = float(sim_matrix[ok_i, assigned_p_idx])
                    a_pid = entry.player_id
                    a_sim = sim_val
                    a_status = "candidate_proposal_uncalibrated"
                else:
                    a_pid = None
                    a_sim = None
                    a_status = "unassigned"
                face_records.append(
                    DetectedFaceRecognitionRecord(
                        face_index=stage["face_index"],
                        bbox=stage["bbox"],
                        landmarks=stage["landmarks"],
                        detection_confidence=stage["detection_confidence"],
                        quality=stage["quality"],
                        embedding_status="ok",
                        top_candidates=top_cands,
                        assigned_player_id=a_pid,
                        assigned_similarity=a_sim,
                        assignment_status=a_status,
                        recognition_status=REC_STATUS_UNSURE,
                        reason_code="uncalibrated_matching_threshold",
                    )
                )
                continue

            # Experimental verification thresholds supplied
            assert unsure_floor is not None
            best_cand = top_cands[0] if top_cands else None
            second_cand = top_cands[1] if len(top_cands) >= 2 else None
            intra_ambiguous = (
                best_cand is not None
                and second_cand is not None
                and best_cand.cosine_similarity >= unsure_floor
                and (best_cand.cosine_similarity - second_cand.cosine_similarity) < margin
            )

            if assigned_p_idx is not None:
                entry = gallery.entries[assigned_p_idx]
                a_pid = entry.player_id
                a_sim = float(sim_matrix[ok_i, assigned_p_idx])

                # Check whether another face competes closely for this same player
                competing = False
                for other_i in range(n_ok):
                    if other_i == ok_i:
                        continue
                    other_sim = float(sim_matrix[other_i, assigned_p_idx])
                    if other_sim >= verify_thr or (
                        other_sim >= unsure_floor and abs(a_sim - other_sim) < margin
                    ):
                        competing = True
                        break

                if a_sim < verify_thr:
                    a_status = "assigned_uncertain"
                    rec_status = REC_STATUS_UNSURE
                    r_code = "below_verification_threshold_margin"
                elif intra_ambiguous:
                    a_status = "assigned_ambiguous"
                    rec_status = REC_STATUS_UNSURE
                    r_code = "ambiguous_candidate_scores"
                elif competing:
                    a_status = "assigned_contested"
                    rec_status = REC_STATUS_UNSURE
                    r_code = "competing_detections_for_player"
                else:
                    a_status = "assigned"
                    rec_status = REC_STATUS_VERIFIED_CANDIDATE
                    r_code = "experimental_threshold_met"

                face_records.append(
                    DetectedFaceRecognitionRecord(
                        face_index=stage["face_index"],
                        bbox=stage["bbox"],
                        landmarks=stage["landmarks"],
                        detection_confidence=stage["detection_confidence"],
                        quality=stage["quality"],
                        embedding_status="ok",
                        top_candidates=top_cands,
                        assigned_player_id=a_pid,
                        assigned_similarity=a_sim,
                        assignment_status=a_status,
                        recognition_status=rec_status,
                        reason_code=r_code,
                    )
                )
            else:
                # Face left unassigned by 1-to-1 matching
                if best_cand is not None and best_cand.cosine_similarity >= unsure_floor:
                    best_p_idx = next(
                        j for j, e in enumerate(gallery.entries) if e.player_id == best_cand.player_id
                    )
                    if best_p_idx in assigned_players_set:
                        a_status = "unassigned_competing"
                        rec_status = REC_STATUS_UNSURE
                        r_code = "competing_detections_for_player"
                    else:
                        a_status = "unassigned"
                        rec_status = REC_STATUS_UNSURE
                        r_code = "below_verification_threshold_margin"
                else:
                    a_status = "unassigned"
                    rec_status = REC_STATUS_UNRECOGNIZED
                    r_code = "no_candidate_above_threshold"

                face_records.append(
                    DetectedFaceRecognitionRecord(
                        face_index=stage["face_index"],
                        bbox=stage["bbox"],
                        landmarks=stage["landmarks"],
                        detection_confidence=stage["detection_confidence"],
                        quality=stage["quality"],
                        embedding_status="ok",
                        top_candidates=top_cands,
                        assigned_player_id=None,
                        assigned_similarity=None,
                        assignment_status=a_status,
                        recognition_status=rec_status,
                        reason_code=r_code,
                    )
                )

        matching_ms = (time.perf_counter() - t_m0) * 1000.0
        total_ms = (time.perf_counter() - t0) * 1000.0

        return GroupRecognitionResult(
            status=GROUP_STATUS_PROCESSED,
            reason_code="ok",
            used_fallback=used_fallback,
            detected_faces=len(ordered_rows),
            quality_approved_faces=quality_ok_count,
            successful_embeddings=n_ok,
            failed_quality_faces=failed_quality_count,
            failed_embedding_faces=failed_emb_count,
            gallery_player_count=n_players,
            timing_ms=GroupTimingBreakdown(
                image_validation_ms=val_ms,
                detect_primary_ms=det_p_ms,
                detect_fallback_ms=det_fb_ms,
                quality_ms=quality_ms,
                align_crop_ms=align_ms_total,
                embedding_ms=embed_ms_total,
                matching_assignment_ms=matching_ms,
                total_ms=total_ms,
            ),
            processing_time_ms=total_ms,
            faces=tuple(face_records),
        )


def recognize_group_photograph(
    image_source: str | Path | bytes | np.ndarray,
    gallery: ValidatedPlayerGallery | Sequence[EnrolledPlayerRecord] = (),
    config: GroupRecognitionConfig | None = None,
) -> GroupRecognitionResult:
    """Convenience entry point to recognize faces in a group photograph."""
    pipeline = GroupRecognitionPipeline(config=config)
    if isinstance(image_source, (str, Path)):
        return pipeline.recognize_from_path(image_source, gallery=gallery)
    if isinstance(image_source, (bytes, bytearray)):
        return pipeline.recognize_from_bytes(bytes(image_source), gallery=gallery)
    return pipeline.recognize_image(image_source, gallery=gallery)
