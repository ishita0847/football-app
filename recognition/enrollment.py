"""Stage 3A — Player face enrollment pipeline using YuNet + conditional fallback + SFace.

Designed as a stateless, storage-agnostic component for backend integration:
- Validates image bytes/paths/arrays before detection.
- Preserves YuNet settings (0.90 / 0.30 / 5000) and conditional 50% fallback.
- Rejects zero-face and multi-face enrollment photos (never auto-selects in groups).
- Applies configurable provisional face quality checks.
- Aligns (112x112) and embeds (128-D normalized float32) via SFace without mutating inputs.
- Never writes raw images or embeddings to disk, logs, or public API payloads.
"""

from dataclasses import dataclass
from pathlib import Path
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from recognition.pipeline_common import (  # noqa: E402
    EMBEDDING_DIM,
    SFACE_MODEL_PATH,
    SUPPORTED_IMAGE_EXTENSIONS,
    YUNET_MODEL_PATH,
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

STATUS_ENROLLMENT_READY = "enrollment_ready"
STATUS_INVALID_IMAGE = "invalid_image"
STATUS_NO_FACE_DETECTED = "no_face_detected"
STATUS_MULTIPLE_FACES_DETECTED = "multiple_faces_detected"
STATUS_FACE_QUALITY_FAILED = "face_quality_failed"
STATUS_EMBEDDING_FAILED = "embedding_failed"


@dataclass(frozen=True)
class EnrollmentConfig:
    """Configuration for input validation and enrollment quality gating."""

    max_file_bytes: int = 20 * 1024 * 1024
    min_image_width: int = 64
    min_image_height: int = 64
    max_image_width: int = 4096
    max_image_height: int = 4096
    max_image_pixels: int = 16_777_216
    allow_alpha_channel: bool = True
    quality: QualityConfig = QualityConfig()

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
class EnrollmentResult:
    """Structured enrollment response for internal backend callers.

    `embedding` is populated ONLY when `status == 'enrollment_ready'`.
    `to_public_dict()` and `__repr__()` omit raw embedding vectors so frontend
    APIs and logs never expose biometric templates.
    """

    status: str
    reason_code: str
    face_count: int
    detection_confidence: float | None
    face_quality: FaceQualityResult | None
    used_fallback: bool
    embedding_dimension: int | None
    embedding: np.ndarray | None
    processing_time_ms: float

    def __repr__(self) -> str:
        emb_desc = f"<float32[{self.embedding_dimension}]>" if self.embedding is not None else "None"
        return (
            f"EnrollmentResult(status={self.status!r}, reason_code={self.reason_code!r}, "
            f"face_count={self.face_count}, detection_confidence={self.detection_confidence}, "
            f"used_fallback={self.used_fallback}, embedding={emb_desc}, "
            f"processing_time_ms={self.processing_time_ms:.2f})"
        )

    def to_public_dict(self) -> dict:
        """Return a frontend-safe dictionary containing NO biometric embedding values."""
        return {
            "status": self.status,
            "reason_code": self.reason_code,
            "face_count": self.face_count,
            "detection_confidence": self.detection_confidence,
            "face_quality": self.face_quality.to_dict() if self.face_quality is not None else None,
            "used_fallback": self.used_fallback,
            "embedding_dimension": self.embedding_dimension,
            "processing_time_ms": round(self.processing_time_ms, 3),
        }


class PlayerEnrollmentPipeline:
    """Stateless YuNet + conditional fallback + SFace enrollment pipeline."""

    def __init__(
        self,
        config: EnrollmentConfig | None = None,
        detector=None,
        fallback_detector=None,
        recognizer=None,
    ) -> None:
        self.config = config or EnrollmentConfig()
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

    def _failure(
        self,
        status: str,
        reason_code: str,
        t0: float,
        face_count: int = 0,
        detection_confidence: float | None = None,
        face_quality: FaceQualityResult | None = None,
        used_fallback: bool = False,
    ) -> EnrollmentResult:
        return EnrollmentResult(
            status=status,
            reason_code=reason_code,
            face_count=face_count,
            detection_confidence=detection_confidence,
            face_quality=face_quality,
            used_fallback=used_fallback,
            embedding_dimension=None,
            embedding=None,
            processing_time_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def enroll_from_path(self, image_path: str | Path) -> EnrollmentResult:
        """Read and enroll a registration photograph from disk without persisting copies."""
        t0 = time.perf_counter()
        image_bgr, err_code = read_image_path(image_path, self.config.to_validation_config())
        if err_code is not None or image_bgr is None:
            return self._failure(STATUS_INVALID_IMAGE, err_code or "invalid_image", t0)
        return self._enroll_prepared_bgr(image_bgr, t0)

    def enroll_from_bytes(
        self,
        image_bytes: bytes,
        filename: str | None = None,
    ) -> EnrollmentResult:
        """Decode uploaded registration bytes in memory and run enrollment."""
        t0 = time.perf_counter()
        image_bgr, err_code = decode_image_bytes(
            image_bytes, self.config.to_validation_config(), filename=filename
        )
        if err_code is not None or image_bgr is None:
            return self._failure(STATUS_INVALID_IMAGE, err_code or "invalid_image", t0)
        return self._enroll_prepared_bgr(image_bgr, t0)

    def enroll_image(self, image: np.ndarray | None) -> EnrollmentResult:
        """Run full validation, detection, quality assessment, alignment, and SFace embedding."""
        t0 = time.perf_counter()
        image_bgr, err_code = validate_and_prepare_image_array(
            image, self.config.to_validation_config()
        )
        if err_code is not None or image_bgr is None:
            return self._failure(STATUS_INVALID_IMAGE, err_code or "invalid_image", t0)
        return self._enroll_prepared_bgr(image_bgr, t0)

    def _enroll_prepared_bgr(self, image_bgr: np.ndarray, t0: float) -> EnrollmentResult:
        face_rows, used_fallback, _, _ = detect_faces_with_conditional_fallback(
            image_bgr,
            detector=self._get_detector(),
            fallback_detector=self._get_fallback_detector(),
        )
        if not face_rows:
            return self._failure(
                STATUS_NO_FACE_DETECTED,
                "no_face_detected",
                t0,
                face_count=0,
                used_fallback=True,
            )

        face_count = len(face_rows)
        if face_count > 1:
            top_conf = max(float(r[14]) for r in face_rows)
            return self._failure(
                STATUS_MULTIPLE_FACES_DETECTED,
                "multiple_faces_detected",
                t0,
                face_count=face_count,
                detection_confidence=top_conf,
                used_fallback=used_fallback,
            )

        face_row = face_rows[0]
        det_conf = float(face_row[14])

        quality = assess_face_quality(image_bgr, face_row, self.config.quality)
        if not quality.passed:
            return self._failure(
                STATUS_FACE_QUALITY_FAILED,
                quality.reason_code,
                t0,
                face_count=1,
                detection_confidence=det_conf,
                face_quality=quality,
                used_fallback=used_fallback,
            )

        ok, emb_reason, normalized_emb, _, _ = extract_aligned_sface_embedding(
            image_bgr, face_row, self._get_recognizer()
        )
        if not ok or normalized_emb is None:
            return self._failure(
                STATUS_EMBEDDING_FAILED,
                emb_reason,
                t0,
                face_count=1,
                detection_confidence=det_conf,
                face_quality=quality,
                used_fallback=used_fallback,
            )

        return EnrollmentResult(
            status=STATUS_ENROLLMENT_READY,
            reason_code="ok",
            face_count=1,
            detection_confidence=det_conf,
            face_quality=quality,
            used_fallback=used_fallback,
            embedding_dimension=EMBEDDING_DIM,
            embedding=normalized_emb,
            processing_time_ms=(time.perf_counter() - t0) * 1000.0,
        )


def enroll_player_face(
    image_source: str | Path | bytes | np.ndarray,
    config: EnrollmentConfig | None = None,
) -> EnrollmentResult:
    """Convenience entry point to enroll a single registration image from path, bytes, or array."""
    pipeline = PlayerEnrollmentPipeline(config=config)
    if isinstance(image_source, (str, Path)):
        return pipeline.enroll_from_path(image_source)
    if isinstance(image_source, (bytes, bytearray)):
        return pipeline.enroll_from_bytes(bytes(image_source))
    return pipeline.enroll_image(image_source)
