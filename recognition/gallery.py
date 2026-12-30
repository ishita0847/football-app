"""Enrolled-player gallery interface for Stage 4A group photograph matching.

Gallery records are supplied in memory by the backend layer without database
persistence. Embeddings are validated and L2-normalized into independent copies
and are redacted from string representations and public serialization.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from recognition.runtime_utils import normalize_embedding  # noqa: E402


@dataclass(frozen=True)
class EnrolledPlayerRecord:
    """Backend-supplied enrolled player embedding record (in-memory only)."""

    player_id: str
    embedding: np.ndarray
    display_name: str | None = None
    metadata: dict | None = None

    def __repr__(self) -> str:
        return (
            f"EnrolledPlayerRecord(player_id={self.player_id!r}, "
            f"display_name={self.display_name!r}, embedding=<redacted>)"
        )


@dataclass(frozen=True)
class GalleryConfig:
    """Validation rules when preparing a supplied gallery."""

    allow_multiple_embeddings_per_player: bool = True


@dataclass(frozen=True)
class ValidatedPlayerEntry:
    """Validated gallery player entry holding one or more safe normalized templates."""

    player_id: str
    display_name: str | None
    embeddings: tuple[np.ndarray, ...]
    metadata: dict | None = None

    def __repr__(self) -> str:
        return (
            f"ValidatedPlayerEntry(player_id={self.player_id!r}, "
            f"templates={len(self.embeddings)}, embeddings=<redacted>)"
        )


@dataclass(frozen=True)
class ValidatedPlayerGallery:
    """Immutable validated gallery of enrolled player templates."""

    entries: tuple[ValidatedPlayerEntry, ...] = field(default_factory=tuple)

    @property
    def player_count(self) -> int:
        return len(self.entries)

    @property
    def template_count(self) -> int:
        return sum(len(e.embeddings) for e in self.entries)

    def to_public_summary(self) -> dict:
        """Frontend/log-safe metadata summary containing ZERO embeddings."""
        return {
            "player_count": self.player_count,
            "template_count": self.template_count,
            "player_ids": [e.player_id for e in self.entries],
        }


def build_validated_gallery(
    records: Sequence[EnrolledPlayerRecord],
    config: GalleryConfig | None = None,
) -> ValidatedPlayerGallery:
    """Validate and normalize supplied gallery records into a deterministic structure.

    Handles empty galleries cleanly, validates every embedding (128-D numeric finite
    non-zero), preserves caller arrays without mutation, and handles duplicate player_id
    entries according to `config.allow_multiple_embeddings_per_player`.
    """
    cfg = config or GalleryConfig()
    if not records:
        return ValidatedPlayerGallery(entries=())

    grouped: dict[str, dict] = {}
    for idx, rec in enumerate(records):
        pid = (rec.player_id or "").strip() if isinstance(rec.player_id, str) else ""
        if not pid:
            raise ValueError(f"Gallery record at index {idx} has empty player_id.")

        if pid in grouped and not cfg.allow_multiple_embeddings_per_player:
            raise ValueError(f"Duplicate player_id in gallery: {pid!r}")

        safe_emb = normalize_embedding(rec.embedding)
        if pid not in grouped:
            grouped[pid] = {
                "display_name": rec.display_name,
                "metadata": dict(rec.metadata) if rec.metadata is not None else None,
                "embeddings": [safe_emb],
            }
        else:
            grouped[pid]["embeddings"].append(safe_emb)

    entries = tuple(
        ValidatedPlayerEntry(
            player_id=pid,
            display_name=grouped[pid]["display_name"],
            embeddings=tuple(grouped[pid]["embeddings"]),
            metadata=grouped[pid]["metadata"],
        )
        for pid in sorted(grouped.keys())
    )
    return ValidatedPlayerGallery(entries=entries)
