"""Canonical YuNet detection, coordinate-scaling, and SFace embedding math utilities.

Owned by `recognition/` so the application recognition package has zero runtime
dependencies on benchmark/experiment modules in `scripts/`.
"""

from pathlib import Path
import math
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
YUNET_MODEL_PATH = ROOT / "models" / "face_detection_yunet_2023mar.onnx"
SFACE_MODEL_PATH = ROOT / "models" / "face_recognition_sface_2021dec.onnx"

# Finalized baseline YuNet + conditional fallback settings (Stages 1-2C)
YUNET_SCORE_THRESHOLD = 0.90
YUNET_NMS_THRESHOLD = 0.30
YUNET_TOP_K = 5000
CONDITIONAL_FALLBACK_SCALE = 0.50

EMBEDDING_DIM = 128
ZERO_NORM_EPS = 1e-12


def create_yunet_detector(model_path: Path | None = None):
    """Create a fresh YuNet detector with exact baseline settings (0.90 / 0.30 / 5000)."""
    path = model_path or YUNET_MODEL_PATH
    return cv2.FaceDetectorYN.create(
        str(path),
        "",
        (320, 320),
        YUNET_SCORE_THRESHOLD,
        YUNET_NMS_THRESHOLD,
        YUNET_TOP_K,
    )


def scale_yunet_row_to_original(
    face_row: np.ndarray,
    scale_x: float,
    scale_y: float,
) -> np.ndarray:
    """Scale YuNet 15-element [bbox(4), landmarks(10), score(1)] back to original coords."""
    mapped = face_row.astype(np.float32).copy()
    mapped[0] /= scale_x
    mapped[1] /= scale_y
    mapped[2] /= scale_x
    mapped[3] /= scale_y
    for i in range(5):
        mapped[4 + 2 * i] /= scale_x
        mapped[5 + 2 * i] /= scale_y
    return mapped


def normalize_embedding(embedding: np.ndarray) -> np.ndarray:
    """Validate a raw 128-D SFace embedding and return a fresh L2-normalized float32 copy.

    Rejects None, non-numeric/boolean arrays, wrong shapes, empty inputs,
    non-finite values, and zero/near-zero norm vectors without mutating the input.
    """
    if embedding is None:
        raise ValueError("Embedding cannot be None.")

    arr = np.asarray(embedding)
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.number):
        raise ValueError(f"Embedding must have a numeric dtype, got {arr.dtype}.")

    if arr.size == 0:
        raise ValueError("Embedding cannot be empty.")

    if arr.shape not in ((EMBEDDING_DIM,), (1, EMBEDDING_DIM)):
        raise ValueError(
            f"Expected embedding shape ({EMBEDDING_DIM},) or (1, {EMBEDDING_DIM}), got {arr.shape}."
        )

    vec = np.array(arr.reshape(EMBEDDING_DIM), dtype=np.float64, copy=True)
    if not np.isfinite(vec).all():
        raise ValueError("Embedding contains NaN or infinite values.")

    norm = float(np.linalg.norm(vec))
    if not math.isfinite(norm) or norm <= ZERO_NORM_EPS:
        raise ValueError(f"Embedding norm must be positive and finite, got {norm}.")

    normalized = (vec / norm).astype(np.float32)
    return np.array(normalized, dtype=np.float32, copy=True)


def _validate_raw_pair(emb_a: np.ndarray, emb_b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Validate two embeddings as independent float64 128-D vectors without normalizing."""
    results: list[np.ndarray] = []
    for label, emb in (("emb_a", emb_a), ("emb_b", emb_b)):
        if emb is None:
            raise ValueError(f"{label} cannot be None.")
        arr = np.asarray(emb)
        if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.number):
            raise ValueError(f"{label} must have a numeric dtype, got {arr.dtype}.")
        if arr.shape not in ((EMBEDDING_DIM,), (1, EMBEDDING_DIM)):
            raise ValueError(
                f"{label} expected shape ({EMBEDDING_DIM},) or (1, {EMBEDDING_DIM}), got {arr.shape}."
            )
        vec = np.array(arr.reshape(EMBEDDING_DIM), dtype=np.float64, copy=True)
        if not np.isfinite(vec).all():
            raise ValueError(f"{label} contains NaN or infinite values.")
        results.append(vec)
    return results[0], results[1]


def to_cv_feature(embedding: np.ndarray) -> np.ndarray:
    """Return a fresh (1, 128) float32 copy safe to pass to OpenCV FaceRecognizerSF.match()."""
    normed = normalize_embedding(embedding)
    return np.array(normed.reshape(1, EMBEDDING_DIM), dtype=np.float32, copy=True)


def cosine_similarity(emb_a: np.ndarray, emb_b: np.ndarray) -> float:
    """Compute cosine similarity safely without mutating either input embedding."""
    na = normalize_embedding(emb_a).astype(np.float64)
    nb = normalize_embedding(emb_b).astype(np.float64)
    return float(np.dot(na, nb))


def raw_l2_distance(emb_a: np.ndarray, emb_b: np.ndarray) -> float:
    """Compute raw Euclidean (L2) distance between unnormalized 128-D embeddings."""
    va, vb = _validate_raw_pair(emb_a, emb_b)
    return float(np.linalg.norm(va - vb))


def normalized_l2_distance(emb_a: np.ndarray, emb_b: np.ndarray) -> float:
    """Compute Euclidean (L2) distance between L2-normalized embeddings (matches FR_NORM_L2)."""
    na = normalize_embedding(emb_a).astype(np.float64)
    nb = normalize_embedding(emb_b).astype(np.float64)
    return float(np.linalg.norm(na - nb))
