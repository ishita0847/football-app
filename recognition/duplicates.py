"""Duplicate-enrollment preparation utilities for backend review.

Compares a candidate enrollment embedding against existing enrolled identity
embeddings using the verified cosine similarity utility. Does NOT enforce a
production duplicate threshold or perform automatic rejection; calibration
against consented operational player data is required first.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from recognition.runtime_utils import (  # noqa: E402
    cosine_similarity,
    normalize_embedding,
)

CALIBRATION_NOTICE = (
    "Duplicate detection scores are uncalibrated for target tournament data; "
    "return candidates for backend/manual review rather than auto-rejecting."
)


@dataclass(frozen=True)
class EnrolledIdentityRecord:
    """In-memory representation of an existing enrolled embedding supplied by the backend."""

    identity_id: str
    embedding: np.ndarray
    label: str | None = None

    def __repr__(self) -> str:
        return f"EnrolledIdentityRecord(identity_id={self.identity_id!r}, embedding=<redacted>)"


@dataclass(frozen=True)
class DuplicateCandidate:
    """Ranked similarity candidate returned for backend review."""

    identity_id: str
    cosine_similarity: float
    label: str | None = None


@dataclass(frozen=True)
class DuplicateCheckResult:
    """Structured result of comparing a new enrollment embedding against enrolled records."""

    compared_count: int
    candidates: tuple[DuplicateCandidate, ...]
    decision_mode: str = "review_only_uncalibrated"
    notice: str = CALIBRATION_NOTICE


def find_duplicate_candidates(
    new_embedding: np.ndarray,
    existing_records: Sequence[EnrolledIdentityRecord],
    top_k: int = 5,
    review_min_similarity: float | None = None,
) -> DuplicateCheckResult:
    """Rank existing enrolled records by cosine similarity without mutating input arrays.

    Does not make an automated duplicate rejection decision.
    """
    if top_k < 0:
        raise ValueError(f"top_k must be non-negative, got {top_k}.")

    # Validate candidate embedding once upfront (returns independent normalized copy)
    safe_new = normalize_embedding(new_embedding)

    scored: list[DuplicateCandidate] = []
    for rec in existing_records:
        # Validate and compare without mutating caller embeddings
        safe_existing = normalize_embedding(rec.embedding)
        sim = cosine_similarity(safe_new, safe_existing)
        if review_min_similarity is None or sim >= review_min_similarity:
            scored.append(
                DuplicateCandidate(
                    identity_id=rec.identity_id,
                    cosine_similarity=sim,
                    label=rec.label,
                )
            )

    scored.sort(key=lambda c: (-round(c.cosine_similarity, 9), c.identity_id))
    limited = tuple(scored[:top_k]) if top_k > 0 else ()
    return DuplicateCheckResult(
        compared_count=len(existing_records),
        candidates=limited,
    )
