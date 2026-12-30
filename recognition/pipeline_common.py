"""Shared image validation, YuNet detection (+ conditional fallback), and SFace helpers.

Reused by both Stage 3A (single-player enrollment) and Stage 4A (group recognition)
to guarantee zero duplication of detection, alignment, normalization, or validation logic.
"""

from dataclasses import dataclass
from pathlib import Path
import sys
import time
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from recognition.runtime_utils import (  # noqa: E402
    CONDITIONAL_FALLBACK_SCALE as FALLBACK_SCALE,
    EMBEDDING_DIM,
    SFACE_MODEL_PATH,
    YUNET_MODEL_PATH,
    create_yunet_detector,
    normalize_embedding,
    scale_yunet_row_to_original,
)

SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


@dataclass(frozen=True)
class ImageValidationConfig:
    """Shared input bounds for registration and group photographs."""

    max_file_bytes: int = 20 * 1024 * 1024
    min_image_width: int = 64
    min_image_height: int = 64
    max_image_width: int = 4096
    max_image_height: int = 4096
    max_image_pixels: int = 16_777_216
    allow_alpha_channel: bool = True


def detect_magic_format(data: bytes) -> str | None:
    """Identify supported image container magic signatures without trusting extension alone."""
    if len(data) < 12:
        return None
    if data.startswith(b"\xff\xd8\xff"):
        return ".jpg"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return ".webp"
    if data.startswith(b"BM"):
        return ".bmp"
    return None


def validate_and_prepare_image_array(
    image: np.ndarray | None,
    config: ImageValidationConfig,
) -> tuple[np.ndarray | None, str | None]:
    """Validate decoded image dimensions, dtype, and channels; return BGR uint8 or reason_code."""
    if image is None:
        return None, "corrupted_or_unreadable_image"
    if not isinstance(image, np.ndarray) or image.size == 0:
        return None, "empty_image"
    if image.dtype != np.uint8:
        return None, "unsupported_image_dtype"
    if image.ndim == 2:
        return None, "unsupported_channel_count"
    if image.ndim != 3:
        return None, "invalid_image_dimensions"

    h, w, c = image.shape
    if w <= 0 or h <= 0:
        return None, "invalid_image_dimensions"
    if w < config.min_image_width or h < config.min_image_height:
        return None, "image_dimensions_too_small"
    if (
        w > config.max_image_width
        or h > config.max_image_height
        or (w * h) > config.max_image_pixels
    ):
        return None, "image_too_large"

    if c == 3:
        return np.ascontiguousarray(image), None
    if c == 4 and config.allow_alpha_channel:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR), None
    return None, "unsupported_channel_count"


def decode_image_bytes(
    image_bytes: bytes,
    config: ImageValidationConfig,
    filename: str | None = None,
) -> tuple[np.ndarray | None, str | None]:
    """Validate and decode raw image bytes strictly in memory."""
    if not isinstance(image_bytes, (bytes, bytearray)) or len(image_bytes) == 0:
        return None, "empty_image"
    if len(image_bytes) > config.max_file_bytes:
        return None, "image_too_large"

    if filename is not None:
        ext = Path(filename).suffix.lower()
        if ext and ext not in SUPPORTED_IMAGE_EXTENSIONS:
            return None, "unsupported_format"

    raw = bytes(image_bytes)
    if detect_magic_format(raw) is None:
        return None, "unsupported_or_corrupted_format"

    buf = np.frombuffer(raw, dtype=np.uint8)
    decoded = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
    if decoded is None:
        return None, "corrupted_or_unreadable_image"
    return validate_and_prepare_image_array(decoded, config)


def read_image_path(
    image_path: str | Path,
    config: ImageValidationConfig,
) -> tuple[np.ndarray | None, str | None]:
    """Validate path and decode image file strictly in memory."""
    path = Path(image_path)
    if not path.exists() or not path.is_file():
        return None, "file_not_found"
    if path.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
        return None, "unsupported_format"
    try:
        raw_bytes = path.read_bytes()
    except OSError:
        return None, "corrupted_or_unreadable_image"
    return decode_image_bytes(raw_bytes, config, filename=path.name)


def build_yunet_detector():
    if not YUNET_MODEL_PATH.exists():
        raise FileNotFoundError(f"YuNet model not found: {YUNET_MODEL_PATH}")
    return create_yunet_detector()


def build_sface_recognizer():
    if not SFACE_MODEL_PATH.exists():
        raise FileNotFoundError(f"SFace model not found: {SFACE_MODEL_PATH}")
    return cv2.FaceRecognizerSF.create(str(SFACE_MODEL_PATH), "")


def detect_faces_with_conditional_fallback(
    image_bgr: np.ndarray,
    detector,
    fallback_detector=None,
) -> tuple[list[np.ndarray], bool, float, float]:
    """Run unmodified YuNet primary detection + conditional 50% fallback.

    Returns (face_rows, used_fallback, detect_primary_ms, detect_fallback_ms).
    """
    orig_h, orig_w = image_bgr.shape[:2]

    t_p0 = time.perf_counter()
    detector.setInputSize((orig_w, orig_h))
    _, faces_a = detector.detect(image_bgr)
    detect_primary_ms = (time.perf_counter() - t_p0) * 1000.0

    if faces_a is not None and len(faces_a) > 0:
        return [row.astype(np.float32) for row in faces_a], False, detect_primary_ms, 0.0

    det_fb = fallback_detector if fallback_detector is not None else build_yunet_detector()
    t_fb0 = time.perf_counter()
    new_w = max(1, int(round(orig_w * FALLBACK_SCALE)))
    new_h = max(1, int(round(orig_h * FALLBACK_SCALE)))
    resized = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
    det_fb.setInputSize((new_w, new_h))
    _, faces_b = det_fb.detect(resized)
    detect_fallback_ms = (time.perf_counter() - t_fb0) * 1000.0

    if faces_b is None or len(faces_b) == 0:
        return [], True, detect_primary_ms, detect_fallback_ms

    face_rows = [
        scale_yunet_row_to_original(row, new_w / orig_w, new_h / orig_h)
        for row in faces_b
    ]
    return face_rows, True, detect_primary_ms, detect_fallback_ms


def extract_aligned_sface_embedding(
    image_bgr: np.ndarray,
    face_row: np.ndarray,
    recognizer,
) -> tuple[bool, str, np.ndarray | None, float, float]:
    """Align face with SFace alignCrop and generate normalized 128-D float32 embedding.

    Returns (ok, reason_code, normalized_embedding_or_None, align_ms, embed_ms).
    """
    t_al0 = time.perf_counter()
    try:
        aligned = recognizer.alignCrop(image_bgr, face_row)
    except Exception:
        return False, "alignment_failed", None, (time.perf_counter() - t_al0) * 1000.0, 0.0
    align_ms = (time.perf_counter() - t_al0) * 1000.0

    if (
        aligned is None
        or not isinstance(aligned, np.ndarray)
        or aligned.shape != (112, 112, 3)
        or aligned.dtype != np.uint8
    ):
        return False, "alignment_failed", None, align_ms, 0.0

    t_em0 = time.perf_counter()
    try:
        raw_feature = recognizer.feature(aligned)
        normalized_emb = normalize_embedding(raw_feature)
    except Exception:
        return False, "invalid_embedding", None, align_ms, (time.perf_counter() - t_em0) * 1000.0
    embed_ms = (time.perf_counter() - t_em0) * 1000.0

    if normalized_emb.shape != (EMBEDDING_DIM,) or normalized_emb.dtype != np.float32:
        return False, "invalid_embedding", None, align_ms, embed_ms

    return True, "ok", normalized_emb, align_ms, embed_ms
